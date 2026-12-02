"""Durable completion and retry ownership without application result readers."""
from tests._helpers import named_outputs

from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from ._helpers import input_versions
from tests._helpers import execution_configuration, configured_run

from kkrunner.files import OutputFiles
from threading import Event
from concurrent.futures import ThreadPoolExecutor

import asyncio
import pytest

from ._helpers import save_snapshot

from tests._helpers import capture_output_fixture
from kkrunner import ProcessingPending, RunFileState
from kkrunner.execution import ExecutionStatus
from kkrunner import RunState, RunStore
from kkrunner.runs import FailurePhase

from kkrunner import ExecutionSpec
from kkrunner.runs.manager import RunManager

@pytest.mark.parametrize("file_state, invalid_processor", [
    (RunFileState.READY, None), (RunFileState.POSTPROCESSING, None),
    (RunFileState.FAILED, None), (RunFileState.FAILED, 42),
])
def test_retry_preserves_original_failure_until_valid_processor_runs_without_async_runtime(
    tmp_path, file_state, invalid_processor, monkeypatch,
):
    from kkrunner.files import FileEntry, FileManifest

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "out"
    output.write_text("result")
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, processing_required=True,
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(output),), stdout_index=0)),
    ))
    failed = file_state == RunFileState.FAILED
    fields = dict(file_failure_phase=FailurePhase.POSTPROCESSING, file_message="original parser error",
                  execution=record.execution.submitted("native")) if failed else {}
    saved = save_snapshot(record, state=RunState.FINISHED, return_code=0, file_state=file_state,
                          files=capture_output_fixture(record.files), **fields)
    if failed:
        with pytest.raises(TypeError, match="callable result processor"):
            manager.retry_postprocessing(saved, invalid_processor)
        assert manager.store.get(saved.id) == saved
        assert not manager.store.runs(active=True)

    def unexpected_loop(*args, **kwargs):
        pytest.fail("Local postprocessing retry must not start an event loop")

    monkeypatch.setattr("kkrunner.support.client_loop._client_loop", unexpected_loop)
    assert manager.retry_postprocessing(saved, lambda outcome: output.read_text()) == "result"
    completed = manager.store.get(saved.id)
    assert completed.file_state == RunFileState.POSTPROCESSED
    assert completed.file_failure_phase is None and completed.file_message is None


@pytest.mark.parametrize("competing", ["forget", "refresh", "retry"])
def test_retry_preserves_processing_owner_and_native_outcome(tmp_path, competing):
    from kkrunner.files import FileEntry, FileManifest

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "run.out"
    output.write_text("saved data")
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(local_path=str(output)),), stdout_index=0)),
        processing_required=True,
    ))
    failed = save_snapshot(
        record, state=RunState.FINISHED, return_code=0, file_state=RunFileState.FAILED,
        execution=record.execution.submitted("existing-backend"),
        file_failure_phase=FailurePhase.POSTPROCESSING,
        files=capture_output_fixture(record.files),
    )

    def process(outcome):
        current = manager.store.get(failed.id)
        assert current.file_state == RunFileState.POSTPROCESSING
        if competing == "refresh":
            assert current.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)) == current
            current.update_native(ExecutionStatus(RunState.FAILED, return_code=7))
        elif competing == "forget":
            with pytest.raises(RuntimeError, match="live client"):
                manager.forget(current, force=True)
        else:
            with pytest.raises(RuntimeError, match="Another client owns postprocessing"):
                manager.retry_postprocessing(failed.id, lambda _: pytest.fail("Competing processor"))
            raise ValueError("parser error")
        return outcome

    if competing == "retry":
        with pytest.raises(ValueError, match="parser error"):
            manager.retry_postprocessing(failed.id, process)
    else:
        assert manager.retry_postprocessing(failed.id, process).return_code == 0
    latest = manager.store.get(failed.id)
    assert latest.state == RunState.FINISHED
    assert latest.return_code == 0
    assert latest.message is None
    if competing == "retry":
        assert latest.file_state == RunFileState.FAILED
        assert latest.file_failure_phase == FailurePhase.POSTPROCESSING
        assert latest.file_message == "parser error"
    else:
        assert latest.file_state == RunFileState.POSTPROCESSED
        assert latest.file_failure_phase is None
        assert latest.file_message is None


@pytest.mark.parametrize("input_change", ["overwritten", "missing"])
@pytest.mark.parametrize("when", ["before", "during"])
@pytest.mark.parametrize("route", ["live", "retry"])
def test_processing_preserves_the_original_input_snapshot(tmp_path, input_change, when, route):
    """A stale original input is omitted; an input offered to the parser must remain valid."""
    from kkrunner.files import FileEntry, FileManifest, FileVersion
    from kkrunner.runs.run import Run

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "result.out"
    source = tmp_path / "original.inp"
    output.write_bytes(b"captured result")
    source.write_bytes(b"original input")
    files = FileManifest(input_declarations=None,
        input_path=source,
        input_members=(FileEntry(source, version=FileVersion.capture(source)),),
        outputs=named_outputs(stdout=FileEntry(output)))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, files=files, processing_required=True,
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, return_code=0,
        file_state=RunFileState.READY, files=capture_output_fixture(files),
        execution=record.execution.submitted("existing-backend"),
    )
    if route == "retry":
        record = record.update_files(file_state=RunFileState.FAILED,
                                     file_failure_phase=FailurePhase.POSTPROCESSING,
                                     file_message="earlier failure")

    def change():
        if input_change == "missing":
            source.unlink()
        else:
            source.write_bytes(b"replacement input")

    seen = []

    def parse(outcome):
        seen.append(outcome)
        assert outcome.input_file == (str(source) if when == "during" else None)
        assert outcome.output_file == str(output)
        if when == "during":
            change()
        return output.read_bytes()

    if route == "live":
        run = Run(manager=manager, record=record, process_result=parse)

        attempt = run.wait
    else:
        def attempt():
            return manager.retry_postprocessing(record.id, parse)

    if when == "before":
        change()
        assert attempt() == b"captured result"
    else:
        with pytest.raises(RuntimeError, match="Original input changed during postprocessing"):
            attempt()
    assert len(seen) == 1
    current = manager.store.get(record.id)
    assert current.state == RunState.FINISHED
    assert current.files == record.files
    assert current.file_state == (RunFileState.POSTPROCESSED if when == "before" else RunFileState.FAILED)
    if when == "during":
        assert current.file_failure_phase == FailurePhase.POSTPROCESSING


def test_historical_retry_releases_global_locks_before_file_validation(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from kkrunner import MemoryRunStore
    from kkrunner.files import FileEntry, FileManifest, FileVersion
    from kkrunner.runs import DuplicateSubmissionError

    disk, memory = RunStore(tmp_path / "runs"), MemoryRunStore()
    manager = RunManager(disk, conflict_stores=(memory,))
    other = RunManager(memory, conflict_stores=(disk,))
    output = tmp_path / "result.out"
    output.write_text("saved result")
    manifest = FileManifest(outputs=OutputFiles(declarations=(FileEntry(str(output)),), stdout_index=0))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, files=manifest, processing_required=True))
    failed = save_snapshot(
        record,
        state=RunState.FINISHED,
        return_code=0,
        file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.POSTPROCESSING,
        execution=record.execution.submitted("original"),
        files=capture_output_fixture(record.files),
    )

    validating, release = Event(), Event()
    original_state = FileVersion.state

    def state(version, path):
        if str(path) == str(output) and not release.is_set():
            validating.set()
            assert release.wait(5)
        return original_state(version, path)

    monkeypatch.setattr(FileVersion, "state", state)

    def reserve_other():
        unrelated = RunRecord.new(store=other.store, directory=tmp_path, files=FileManifest(
            outputs=OutputFiles(declarations=(FileEntry(str(tmp_path / "unrelated.out")),), stdout_index=0)))
        assert reserve_submitting(other, unrelated).state == RunState.SUBMITTING
        competing = RunRecord.new(store=other.store, directory=tmp_path, files=manifest)
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(other, competing)

    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(manager.retry_postprocessing, failed, lambda outcome: "parsed")
        try:
            assert validating.wait(5)
            assert disk.get(record.id).file_state == RunFileState.POSTPROCESSING
            pool.submit(reserve_other).result(timeout=3)
        finally:
            release.set()
        assert future.result(timeout=5) == "parsed"
    assert disk.get(record.id).state == RunState.FINISHED

@pytest.mark.parametrize("shared", [False, True])
def test_processing_reservation_protects_reads_not_original_producer(tmp_path, shared):
    from dataclasses import replace
    from kkrunner import MemoryRunStore
    from kkrunner.files import FileEntry, FileManifest, FileMapping
    from kkrunner.runs import DuplicateSubmissionError
    from kkrunner.runs.conflicts import FileReference, referenced_paths
    from kkrunner.targets import SshTarget

    manager = RunManager(MemoryRunStore())
    peer = RunManager(manager.store)
    target = SshTarget("cluster")
    original_root = tmp_path / "old"
    original_root.mkdir()
    output = original_root / "part-one.dat"
    output.write_text("answer")
    manifest = FileManifest(
        outputs=OutputFiles(declarations=(
            FileEntry(output, "/work/part-one.dat", "available"),
        )),
        mapping=FileMapping(original_root, "/work", shared_filesystem=shared))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=original_root, remote_directory="/work", target=target,
        processing_required=True, files=manifest,
    ))
    failed = save_snapshot(
        record,
        state=RunState.FINISHED,
        return_code=0,
        file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.POSTPROCESSING,
        files=capture_output_fixture(record.files),
    )
    assert tuple(failed.files.outputs.versions_by_path().values())[0].path == output

    # A new producer using the original remote workspace but a different
    # local workspace can coexist unless that workspace is shared storage.
    other_root = tmp_path / "new"
    remote_writer = RunRecord.new(store=peer.store,
        directory=other_root, remote_directory="/work", target=target,
        files=FileManifest(
            outputs=OutputFiles(declarations=(FileEntry(other_root / output.name, "/work/part-one.dat"),)),
            mapping=FileMapping(other_root, "/work", shared_filesystem=shared)),
    )
    if not shared:
        reserve_submitting(peer, remote_writer)

    def process(outcome):
        current = manager.store.get(failed.id)
        assert current.file_state == RunFileState.POSTPROCESSING
        assert FileReference("/work/part-one.dat") in referenced_paths(current)
        reader = RunRecord.new(store=peer.store, directory=original_root, files=FileManifest(
            input_declarations=(FileEntry(output),)))
        reserve_submitting(peer, reader)
        writer = RunRecord.new(store=peer.store, directory=original_root, files=FileManifest(
            outputs=OutputFiles(declarations=(FileEntry(output),))))
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(peer, writer)
        if shared:
            with pytest.raises(DuplicateSubmissionError):
                reserve_submitting(peer, remote_writer)
        # A local wildcard declaration no longer reserves files that were
        # never collected for this run.
        reserve_submitting(peer, RunRecord.new(store=peer.store, directory=original_root, files=FileManifest(
            outputs=OutputFiles(declarations=(FileEntry(original_root / "part-later.dat"),)))))
        return output.read_text()

    assert manager.retry_postprocessing(failed, process) == "answer"
    assert manager.store.get(failed.id).file_state == RunFileState.POSTPROCESSED

def test_owned_processing_uses_collected_manifest_and_preserves_project_reassignment(tmp_path, monkeypatch):
    from kkrunner.files import FileEntry, FileManifest

    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    output = tmp_path / "out"
    output.write_text("result")
    record = store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, processing_required=True,
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(str(output)),), stdout_index=0)),
    ))
    ready = save_snapshot(
        record, state=RunState.FINISHED, return_code=0,
        file_state=RunFileState.READY, files=capture_output_fixture(record.files),
    )
    get = store.get
    reads = []

    def read(run_id):
        reads.append(run_id)
        return get(run_id)

    def process(outcome):
        store.reassign_project(ready.id, "new-project", expected_project_id=None)
        claimed = get(ready.id)
        assert claimed.file_state == RunFileState.POSTPROCESSING
        assert claimed.files == ready.files
        assert claimed.project_id == "new-project"
        assert outcome.files == claimed.files
        assert outcome.output_file == str(output)
        return output.read_text()

    monkeypatch.setattr(store, "get", read)
    assert manager.retry_postprocessing(ready, process) == "result"
    assert reads == [ready.id]
    completed = get(ready.id)
    assert completed.file_state == RunFileState.POSTPROCESSED
    assert completed.project_id == "new-project"


@pytest.mark.parametrize("tracking, error_type", [
    ("untracked", ValueError), ("memory", ValueError),
    *(("disk", error) for error in (ValueError, ProcessingPending, KeyboardInterrupt, SystemExit, asyncio.CancelledError)),
])
def test_claimed_processor_exception_has_same_completion_on_live_run_and_retry(tmp_path, tracking, error_type):
    from kkrunner.backends import DirectBackend

    from kkrunner import MemoryRunStore

    manager = (False if tracking == "untracked" else
               RunManager(MemoryRunStore() if tracking == "memory" else RunStore(tmp_path / "runs")))
    error = error_type("processor failed after claim")
    attempts = []

    def fail(outcome):
        assert outcome.state is RunState.FINISHED
        current = manager.store.get(run.id) if manager else run.record
        assert current.file_state == RunFileState.POSTPROCESSING
        assert current.files.outputs.captured_at is not None
        attempts.append(current.files)
        raise error

    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec.from_declarations(("true",),directory=tmp_path),
        tracked=manager, process_result=fail,
    )
    operations = [run.run]
    if manager:
        operations.append(lambda: manager.retry_postprocessing(run.id, fail))
    for attempt in operations:
        with pytest.raises(error_type) as caught:
            attempt()
        assert caught.value is error
        saved = manager.store.get(run.id) if manager else run.record
        if attempt == run.run:
            assert run.result is None
        assert saved.failure_phase is None
        assert saved.state == RunState.FINISHED
        assert saved.return_code == 0
        assert saved.files == attempts[-1]
        if isinstance(error, Exception):
            assert saved.file_state == RunFileState.FAILED
            assert saved.file_failure_phase == FailurePhase.POSTPROCESSING
            assert saved.file_message == str(error)
            assert saved.finished_at is not None
        else:
            assert saved.file_state == RunFileState.POSTPROCESSING
            assert saved.file_failure_phase is None
            assert saved.file_message is None
            assert saved.finished_at is None
        assert saved.is_active == (not isinstance(error, Exception))
    if manager:
        assert len(attempts) == 2 and attempts[0] == attempts[1]
        assert manager.retry_postprocessing(saved, lambda outcome: outcome.return_code) == 0
        completed = manager.store.get(run.id)
        assert manager.refresh((saved,)) == (completed,)
        assert run.refresh() is RunState.FINISHED
        assert run.record == completed
        assert completed.file_state == RunFileState.POSTPROCESSED
        assert completed.file_failure_phase is None and completed.file_message is None
        with pytest.raises(ValueError, match="Only ready, failed or interrupted postprocessing"):
            manager.retry_postprocessing(saved, lambda _: pytest.fail("Already processed"))
        assert manager.store.get(run.id) == completed
    else:
        assert len(attempts) == 1


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("error_type", [KeyboardInterrupt, OSError])
def test_uncertain_retry_claim_preserves_committed_processing_state(tmp_path, monkeypatch, committed, error_type):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.runs import records

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "out"
    output.write_text("result")
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, processing_required=True,
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(str(output)),), stdout_index=0)),
    ))
    failed = save_snapshot(
        record, state=RunState.FINISHED, return_code=0,
        file_state=RunFileState.FAILED, file_failure_phase=FailurePhase.POSTPROCESSING,
        file_message="original error", files=capture_output_fixture(record.files),
    )
    write = records.durable_write_json
    failure = error_type("claim publication uncertain")
    writes = []

    def interrupt(path, data, **kwargs):
        writes.append(data["file_state"])
        if committed:
            write(path, data, **kwargs)
        raise failure

    with monkeypatch.context() as patch:
        patch.setattr(records, "durable_write_json", interrupt)
        with pytest.raises(error_type) as caught:
            manager.retry_postprocessing(failed, lambda _: pytest.fail("processor started"))
        assert caught.value is failure
    assert writes == [RunFileState.POSTPROCESSING]

    # Reopen the store as an independent observer after ownership is released.
    manager = RunManager(RunStore(tmp_path / "runs"))
    current = manager.store.get(failed.id)
    if committed:
        assert current.file_state == RunFileState.POSTPROCESSING
        assert current.file_failure_phase is None
        assert current.file_message is None
        assert current.finished_at is None
        assert manager.store.runs(active=True) == (current,)
    else:
        assert current == failed
        assert manager.store.runs(active=True) == ()
    assert current.files == failed.files
    assert current.state == failed.state
    assert current.return_code == failed.return_code
    assert manager.retry_postprocessing(failed.id, lambda outcome: output.read_text()) == "result"
    assert manager.store.get(failed.id).file_state == RunFileState.POSTPROCESSED
    assert manager.store.runs(active=True) == ()


@pytest.mark.parametrize("change", ["none", "before", "during", "input", "restored_input"])
def test_inspect_captured_primary_without_publishing(tmp_path, change):
    from kkrunner.files import FileEntry, FileManifest, FileVersion
    from kkrunner.runs.processing import CapturedResultUnavailable, read_captured_result

    manager = RunManager(RunStore(tmp_path / "runs"))
    source, output, auxiliary, stderr = (tmp_path / name for name in ("run.inp", "run.out", "aux.dat", "run.err"))
    for path in (source, output, auxiliary, stderr):
        path.write_text("original")
    files = FileManifest(input_declarations=None,
        input_path=source,
        input_members=(FileEntry(source, version=FileVersion.capture(source)),),
        outputs=named_outputs((FileEntry(auxiliary),), stdout=FileEntry(output), stderr=FileEntry(stderr)))
    record = manager.store.save(manager.new_record(directory=tmp_path, files=files))
    record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE,
                           return_code=0, files=capture_output_fixture(files),
                           execution=record.execution.submitted("native"))
    auxiliary.unlink()
    if change == "restored_input":
        source.unlink()
    calls = []

    def parse(outcome):
        calls.append(outcome)
        assert outcome.files is record.files
        assert outcome.error_file is None
        assert outcome.input_file == (None if change == "restored_input" else str(source))
        if change == "during":
            output.write_text("replacement")
        elif change == "input":
            source.unlink()
        elif change == "restored_input":
            source.write_text("original")
        return "parsed"

    if change == "before":
        output.unlink()
    if change == "none":
        assert read_captured_result(record, parse, primary_only=True) == "parsed"
    else:
        with pytest.raises(CapturedResultUnavailable):
            read_captured_result(record, parse, primary_only=True)
    assert len(calls) == (0 if change == "before" else 1)
    assert manager.store.get(record.id) == record


def test_captured_file_read_does_not_require_a_run_record(tmp_path):
    from kkrunner.files import FileEntry, FileManifest, FileVersion, OutputFiles
    from kkrunner.runs.processing import CapturedResultUnavailable, read_captured_files

    stdout = tmp_path / "imported.out"
    stdout.write_text("external result")
    files = FileManifest(outputs=OutputFiles(declarations=None,
        members=(FileEntry(stdout, version=FileVersion.capture(stdout)),), stdout_index=0, captured_at="imported"))

    assert read_captured_files(files, lambda input_file: stdout.read_text(),
                               primary_only=True) == "external result"

    def read(input_file):
        assert input_file is None
        stdout.write_text("replacement")
        return "external result"

    with pytest.raises(CapturedResultUnavailable, match="changed during parsing"):
        read_captured_files(files, read, primary_only=True)


@pytest.mark.parametrize("route", ["live", "tracked", "retry"])
@pytest.mark.parametrize("during_callback", [False, True])
@pytest.mark.parametrize("change", ["overwrite", "remove"])
def test_processing_rejects_changed_captured_output(tmp_path, monkeypatch, route, during_callback, change):
    import sys
    tracked = route != "live"
    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else False
    output = tmp_path / "out"
    spec = ExecutionSpec.from_declarations(
        (sys.executable, "-c", "print('original')"),directory=tmp_path, output_file=output)

    def process(outcome):
        assert during_callback, "Processor must not receive changed captured output"
        assert outcome.output_file == str(output)
        assert output.read_text() == "original\n"
        if change == "remove":
            output.unlink()
        else:
            output.write_text("changed by processor")
        return outcome

    if route == "retry":
        output.write_text("original\n")
        record = manager.store.save(RunRecord.new(directory=tmp_path, files=spec.files, processing_required=True))
        record = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                               file_state=RunFileState.POSTPROCESSING,
                               files=capture_output_fixture(record.files))
        if not during_callback:
            if change == "remove":
                output.unlink()
            else:
                output.write_text("changed after capture")
        exception, message = ((RuntimeError, "changed during postprocessing") if during_callback else
                              (ValueError, "unchanged captured artifacts"))
        with pytest.raises(exception, match=message):
            manager.retry_postprocessing(record.id, process)
        saved = manager.store.get(record.id)
        assert saved.state == RunState.FINISHED
        assert saved.files == record.files
        assert saved.file_state == (RunFileState.FAILED if during_callback else RunFileState.POSTPROCESSING)
        return
    run = configured_run(execution_configuration(), spec, tracked=manager, process_result=process)
    if not during_callback:
        set_state = run._set_file_state

        def change_after_capture(file_state, **kwargs):
            record = set_state(file_state, **kwargs)
            if file_state == RunFileState.READY:
                if change == "remove":
                    output.unlink()
                else:
                    output.write_text("changed after capture")
            return record

        monkeypatch.setattr(run, "_set_file_state", change_after_capture)
    exception, message = ((RuntimeError, "changed during postprocessing") if during_callback
                          else (ValueError, "unchanged captured artifacts"))
    with pytest.raises(exception, match=message):
        run.run()
    assert run.file_state == RunFileState.FAILED
    assert run.record.file_failure_phase == FailurePhase.POSTPROCESSING
    assert run.record.state == RunState.FINISHED
    if tracked:
        assert manager.store.get(run.id) == run.record
