from kkrunner.runs import observation as run_observation
from kkrunner.files import FileManifest, FileMapping
from tests._helpers import reserve_submitting
from tests._helpers import named_outputs, ordinary_outputs
from ._helpers import input_version
from tests._helpers import execution_configuration, configured_run, cancel_execution

import kkrunner.client.file_session as file_session_module
from kkrunner.files import OutputFiles
"""The execution outcome and client file lifecycle are independent."""

from kkrunner import FilePlan
import asyncio
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import sys

import pytest

from ._helpers import save_snapshot

from kkrunner.execution import ExecutionStatus
from kkrunner.files.availability import capture_result_files
from kkrunner import ExecutionSpec, MemoryRunStore, RunFileState, RunManager, RunState, RunStore
from kkrunner.backends import DirectBackend

from kkrunner.runs import DuplicateSubmissionError
from kkrunner.execution import FailurePhase
from kkrunner.runs.records import RunRecord


@pytest.mark.parametrize("durable", [False, True])
def test_cancelled_execution_keeps_its_file_reservation(tmp_path, durable):
    store = RunStore(tmp_path / "records") if durable else MemoryRunStore()
    manager = RunManager(store)
    record = RunRecord.new(store=manager.store, directory=tmp_path)
    cancelled = replace(record, state=RunState.CANCELLED, file_state=RunFileState.DISCOVERING)
    store.save(cancelled)
    assert store.get(record.id).state is RunState.CANCELLED
    assert store.runs(active=True) == (cancelled,)
    completed = store.update(cancelled, lambda latest: replace(latest, file_state=RunFileState.POSTPROCESSED))
    assert completed.state is RunState.CANCELLED
    assert store.runs(active=True) == ()
    assert store.runs(active=False) == (completed,)


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("code", [0, 7])
def test_processor_receives_native_outcome(tmp_path, tracked, code):
    manager = RunManager(MemoryRunStore()) if tracked else False
    outcomes = []

    def process(outcome):
        assert (tmp_path / "out").read_text() == "result\n"
        outcomes.append(outcome)
        return outcome

    run = configured_run(execution_configuration(DirectBackend),
        ExecutionSpec(
            (sys.executable, "-c", f"print('result'); raise SystemExit({code})"),
            file_plan=FilePlan(directory=tmp_path, output_file="out"),
        ),
        tracked=manager, process_result=process,
    )
    result = run.run()
    expected = RunState.FINISHED if code == 0 else RunState.FAILED
    assert outcomes == [result]
    record = run.record
    assert (result.state, result.return_code) == (expected, code)
    assert (record.state, record.return_code) == (expected, code)
    assert record.failure_phase == (None if code == 0 else FailurePhase.EXECUTION)
    assert record.file_state is RunFileState.POSTPROCESSED
    assert record.processing_required and record.finished_at is not None
    assert record.files.outputs.captured_at is not None
    if tracked:
        assert manager.store.get(run.id) == record


@pytest.mark.parametrize("tracked", [False, True])
def test_processor_failure_does_not_change_successful_execution(tmp_path, tracked):
    manager = RunManager(MemoryRunStore()) if tracked else False

    def fail(outcome):
        assert outcome.state is RunState.FINISHED
        raise ValueError("Cannot parse output")

    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=tmp_path)),
        tracked=manager, process_result=fail,
    )
    with pytest.raises(ValueError, match="Cannot parse"):
        run.run()
    assert run.result is None
    assert run.state is RunState.FINISHED
    assert run.record.return_code == 0
    assert run.file_state is RunFileState.FAILED
    assert run.record.file_failure_phase is FailurePhase.POSTPROCESSING
    if tracked:
        record = manager.store.get(run.id)
        assert record.state is RunState.FINISHED
        assert record.failure_phase is None
        assert record.file_state is RunFileState.FAILED
        assert record.file_failure_phase is FailurePhase.POSTPROCESSING
        failed = record
        assert manager.retry_postprocessing(record, lambda outcome: outcome.return_code) == 0
        record = manager.store.get(run.id)
        assert record.state is RunState.FINISHED
        assert record.file_state is RunFileState.POSTPROCESSED
        # A previously opened Run and an old record must see the retry.
        assert manager.refresh((failed,)) == (record,)
        assert run.refresh() is RunState.FINISHED
        assert run.file_state is RunFileState.POSTPROCESSED
        assert run.record.file_failure_phase is None
        assert run.record.file_message is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Independent native cancellation needs Linux identity")
def test_second_client_cancellation_preserves_file_ownership_and_processing(tmp_path):
    root = tmp_path / "records"
    first, second = RunManager(RunStore(root)), RunManager(RunStore(root))
    entered, release = Event(), Event()
    processed = []
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec(
            (sys.executable, "-c", "import time; print('partial', flush=True); time.sleep(20)"),
            file_plan=FilePlan(directory=tmp_path, output_file="output"),
        ),
        tracked=first, detached=True,
        process_result=lambda outcome: processed.append(outcome.state),
    )

    def accepted(_):
        entered.set()
        assert release.wait(10)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run.run, on_submitted=accepted)
        try:
            assert entered.wait(5)
            cancelled = second.cancel(run.id)
            assert cancelled.state is RunState.CANCELLED
            assert cancelled.file_state in (RunFileState.WAITING, RunFileState.DISCOVERING)
            assert cancelled.is_active
            assert second.store.get(run.id).state is RunState.CANCELLED
            assert second.store.runs(active=True) == (cancelled,)
            conflict = RunRecord.new(store=second.store, directory=tmp_path, files=run.record.files)
            with pytest.raises(DuplicateSubmissionError):
                reserve_submitting(second, conflict)
        finally:
            release.set()
        future.result(timeout=10)
    final = second.store.get(run.id)
    assert final.state is RunState.CANCELLED
    assert final.file_state is RunFileState.DONE
    assert final.return_code is not None
    assert final.finished_at is not None
    assert final.files.outputs.captured_at is not None
    assert processed == []
    assert second.store.runs(active=True) == ()

def test_native_exit_waits_for_backend_output_publication(tmp_path, monkeypatch):
    from kkrunner.execution import ExecutionStatus

    manager = RunManager(MemoryRunStore())
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING)
    with monkeypatch.context() as patch:
        def unexpected_lock(*args):
            pytest.fail("Native-only observations must not acquire file ownership")

        patch.setattr(manager.store, "observation_lock", unexpected_lock)
        record = record.update_native(ExecutionStatus(RunState.RUNNING))
        record = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0, output_pending=True))
    assert record.state is RunState.FINISHED
    assert record.file_state is RunFileState.WAITING
    assert record.is_active
    record = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    assert record.file_state is RunFileState.DISCOVERING
    assert record.is_active


def test_output_publication_failure_does_not_change_native_exit(tmp_path):
    from kkrunner.execution import ExecutionStatus

    manager = RunManager(MemoryRunStore())
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING)
    record = run_observation.apply_file_observation(record.update_native(
        ExecutionStatus(RunState.FINISHED, return_code=0, file_error="disk full"),
    ))
    assert record.state is RunState.FINISHED
    assert record.return_code == 0
    assert record.failure_phase is None
    assert record.file_state is RunFileState.FAILED
    assert record.file_failure_phase is FailurePhase.OUTPUT
    assert record.file_message == "disk full"
    assert not record.is_active


@pytest.mark.parametrize("marker", [True, False])
def test_dead_supervisor_reports_failed_publication_without_losing_exit(tmp_path, monkeypatch, marker):
    from kkrunner.backends.implementations.supervised import backend
    from kkrunner.backends.support.messages import status_reply
    from kkrunner.execution import ExecutionStatus
    from kkrunner.remote.handles import encode_handle
    from kkrunner.support.process_identity import ProcessIdentity

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    key = "a" * 32
    if marker:
        backend.mailbox.publish_state(key, status_reply(RunState.FINISHED, 0, output_pending=True))
    handle = encode_handle({
        "kind": "kkrunner", "receipt_id": key, "socket_path": str(tmp_path / "socket"),
        "identity": ProcessIdentity(123, 456, "epoch").to_dict(),
    })
    monkeypatch.setattr(ProcessIdentity, "is_running", lambda self: False)
    facts = backend.SupervisedBackend.status([handle])[0]
    assert facts["state"] == ("finished" if marker else "unknown")
    assert not facts.get("output_pending")
    assert facts["file_error"]

    manager = RunManager(MemoryRunStore())
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    record = save_snapshot(record, state=RunState.FINISHED,
                                return_code=0, file_state=RunFileState.WAITING)
    record = run_observation.apply_file_observation(record.update_native(ExecutionStatus(
        RunState(facts["state"]), return_code=facts.get("return_code"), file_error=facts["file_error"],
    )))
    assert record.state == RunState.FINISHED
    assert record.return_code == 0
    assert record.file_state == RunFileState.FAILED
    assert not record.is_active


def test_confirmed_failed_exit_is_not_overwritten_by_late_cancellation(tmp_path):
    manager = RunManager(MemoryRunStore())
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    record = save_snapshot(record, state=RunState.FAILED, return_code=7,
                           file_state=RunFileState.DISCOVERING)
    assert record.update_native(ExecutionStatus(RunState.CANCELLED)) == record


def test_wait_raises_if_another_observer_failed_file_collection(tmp_path):
    manager = RunManager(MemoryRunStore())
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=tmp_path)),
        tracked=manager, detached=True,
    )
    run.submit()
    save_snapshot(
        run.record,
        state=RunState.FINISHED,
        return_code=0,
        file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.DOWNLOAD,
        file_message="test transfer failure",
    )
    with pytest.raises(RuntimeError, match="test transfer failure"):
        run.wait()


def test_refresh_status_uses_one_record_snapshot(tmp_path, monkeypatch):
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=tmp_path)),
    )
    job = run
    run._record_native(ExecutionStatus(RunState.RUNNING), backend_id="native-id")
    before = run.record

    def unexpected(_):
        pytest.fail("Native identity must come from the observed record")

    def status(execution):
        assert execution is before.execution
        run._record_native(ExecutionStatus(RunState.FINISHED, return_code=0))
        return (ExecutionStatus(RunState.RUNNING),)

    monkeypatch.setattr(type(run), "backend_id", property(unexpected))
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", status)
    assert run.refresh() is RunState.FINISHED
    assert run.record.return_code == 0


def test_lost_publisher_preserves_known_job_exit(tmp_path, monkeypatch):
    from kkrunner.execution import ExecutionStatus

    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=tmp_path)),
        tracked=False,
    )
    job = run

    def pending(execution):
        return (ExecutionStatus(RunState.FINISHED, return_code=0, output_pending=True),)

    def lost(execution):
        return (ExecutionStatus(RunState.UNKNOWN, file_error="publisher lost"),)

    run._record_native(ExecutionStatus(RunState.RUNNING), backend_id="native-id")
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", pending)
    assert run.refresh() is RunState.FINISHED
    assert run.file_state == RunFileState.WAITING
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", lost)
    assert run.refresh() is RunState.FINISHED
    record = run.record
    assert record.return_code == 0
    assert record.file_state == RunFileState.FAILED
    assert record.file_failure_phase == FailurePhase.OUTPUT
    assert record.file_message == "publisher lost"
    run.close()


def test_missing_output_is_not_ready_after_collection(tmp_path):
    from kkrunner.files import FileManifest, FileEntry
    from kkrunner.execution import ExecutionStatus

    manager = RunManager(MemoryRunStore())
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True,
        files=FileManifest(outputs=OutputFiles((FileEntry(local_path=str(tmp_path / "out")),), stdout_index=0))))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING)
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    pending = record.update_native(status)
    assert pending.file_state == RunFileState.DISCOVERING
    assert pending.files == record.files
    saved = manager.collect_files(pending)
    assert saved.state == RunState.FINISHED
    assert saved.file_state == RunFileState.FAILED
    assert saved.file_failure_phase == FailurePhase.DISCOVERY
    assert saved.files.outputs.captured_at is None


def test_late_publication_error_cannot_undo_confirmed_collection(tmp_path):
    from kkrunner.execution import ExecutionStatus

    manager = RunManager(MemoryRunStore())
    record = save_snapshot(manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path)),
                                state=RunState.FINISHED, return_code=0,
                                file_state=RunFileState.DISCOVERING)
    status = ExecutionStatus(RunState.UNKNOWN, file_error="receipt missing")
    assert record.update_native(status) == record


def test_capture_discovery_failure_does_not_freeze_partial_manifest(tmp_path):
    from kkrunner.files import FileManifest, FileEntry
    from kkrunner.files.availability import capture_result_files

    first, second = tmp_path / "present", tmp_path / "missing"
    first.write_text("available")
    files = FileManifest(outputs=OutputFiles((FileEntry(local_path=str(first)), FileEntry(local_path=str(second)))))
    captured = capture_result_files(files)
    assert captured.outputs.first_failed_file is not None
    assert captured.outputs.captured_at is None
    assert not captured.outputs.versions_by_path()


@pytest.mark.parametrize("cancelled", [False, True])
def test_processing_does_not_read_skipped_files_from_old_run(tmp_path, cancelled):
    from kkrunner.files import FileManifest, FileEntry

    output, error = tmp_path / "out", tmp_path / "err"
    output.write_text("unrelated old output")
    error.write_text("unrelated old error")
    manager = RunManager(MemoryRunStore())
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True,
        files=FileManifest(
            outputs=named_outputs(stdout=FileEntry(local_path=str(output), availability_state="skipped"), stderr=FileEntry(local_path=str(error), availability_state="skipped")),
        )))
    record = save_snapshot(
        record,
        state=RunState.CANCELLED if cancelled else RunState.FINISHED,
        file_state=RunFileState.READY,
        files=capture_result_files(record.files),
    )
    assert record.file_state == RunFileState.READY
    assert record.files.outputs.captured_at is not None
    assert not record.files.outputs.versions_by_path()
    if cancelled:
        with pytest.raises(ValueError, match="Cancelled calculations cannot be postprocessed"):
            manager.retry_postprocessing(record, lambda _: pytest.fail("Cancelled run was processed"))
        assert manager.store.get(record.id) == record
    else:
        assert manager.retry_postprocessing(record, lambda outcome: (
            outcome.state, outcome.output_file, outcome.error_file,
        )) == (RunState.FINISHED, None, None)


def test_confirmed_local_collection_does_not_require_backend_identity(tmp_path, monkeypatch):
    from kkrunner.backends import BackendConfig
    from kkrunner.files import FileManifest, FileEntry

    output = tmp_path / "out"
    output.write_text("finished output")
    manager = RunManager(MemoryRunStore())
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True,
        backend=BackendConfig("not-installed"),
        files=FileManifest(outputs=OutputFiles((FileEntry(local_path=str(output)),), stdout_index=0))))
    record = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                                file_state=RunFileState.DISCOVERING)
    assert not record.execution.available
    assert record.execution.backend_id is None
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", lambda *_: pytest.fail("No execution client needed"))
    monkeypatch.setattr(RunRecord, "update_native",
                        lambda *a, **k: pytest.fail("No new native observation"))
    # A stale collecting snapshot must not re-publish native facts, even
    # when another owner is currently collecting the results.
    latest = save_snapshot(record, message="newer native diagnostic")
    with manager.store.observation_lock(record):
        assert manager.refresh((record,)) == (latest,)
    saved, = manager.refresh((record,))
    assert saved.file_state == RunFileState.READY
    assert saved.message == latest.message
    assert saved.files.outputs.captured_at is not None
    assert manager.retry_postprocessing(saved, lambda outcome: outcome.output_file) == str(output)
    assert manager.refresh((record,))[0].file_state == RunFileState.POSTPROCESSED


def test_collect_files_uses_current_record_and_requires_ownership(tmp_path, monkeypatch):
    from kkrunner.backends import BackendConfig
    from kkrunner.files import FileManifest, FileEntry

    output = tmp_path / "out"
    output.write_text("finished output")
    manager = RunManager(MemoryRunStore())
    stale = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True,
        backend=BackendConfig("not-installed"),
        files=FileManifest(outputs=OutputFiles((FileEntry(local_path=str(output)),), stdout_index=0))))
    record = save_snapshot(stale, state=RunState.FINISHED, return_code=0,
                                file_state=RunFileState.DISCOVERING)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", lambda *_: pytest.fail("No execution client needed"))
    with manager.store.observation_lock(record):
        with pytest.raises(RuntimeError, match="live client"):
            manager.collect_files(stale)
    from kkrunner import ProcessingPending
    with pytest.raises(ProcessingPending, match="collect_files"):
        manager.attach(stale)
    monkeypatch.setattr(RunRecord, "update_native",
                        lambda *a, **k: pytest.fail("No new native observation"))
    saved = manager.collect_files(stale)
    assert saved.file_state == RunFileState.READY
    assert saved.files.outputs.captured_at is not None
    assert manager.collect_files(saved) == saved
    assert manager.retry_postprocessing(saved, lambda outcome: outcome.output_file) == str(output)


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("process", [False, True])
def test_fresh_run_only_exposes_captured_output(tmp_path, monkeypatch, tracked, process):
    from kkrunner import ExecutionSpec
    from kkrunner.backends import DirectBackend

    from kkrunner.files.availability import capture_result_files

    output = tmp_path / "out"
    output.write_text("unrelated old output")
    manager = RunManager(MemoryRunStore()) if tracked else False
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec(
            (sys.executable, "-c", "pass"),
            file_plan=FilePlan(directory=tmp_path, output_file=output),
        ),
        tracked=manager, process_result=(lambda outcome: outcome) if process else None,
    )


    def finalize(target, files, **kwargs):
        # A collection policy can skip an output even when a local path exists.
        assert not hasattr(run, "_file_session")
        return capture_result_files(
            files.with_outputs(files.outputs.publish_results({str(output): {"availability": ("skipped", None)}})), require_outputs=False,
        ), None

    monkeypatch.setattr(file_session_module, "collect_results", finalize)
    result = run.run()
    assert result.state == RunState.FINISHED
    assert result.return_code == 0
    assert result.output_file is None
    assert run.file_state == (RunFileState.POSTPROCESSED if process else RunFileState.DONE)
    if tracked:
        record = manager.store.get(run.id)
        assert record.files.outputs.stdout.version is None
        assert (record.state, record.return_code) == (result.state, result.return_code)


@pytest.mark.parametrize("tracked", [False, True])
def test_normal_completion_does_not_import_local_files(tmp_path, monkeypatch, tracked):
    from kkrunner.files import availability
    def unexpected(*args, **kwargs):
        pytest.fail("Normal file collection must not use the historical import path")

    monkeypatch.setattr(availability, "capture_result_files", unexpected)
    manager = RunManager(MemoryRunStore()) if tracked else False
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec(
            (sys.executable, "-c", "print('output')"),
            file_plan=FilePlan(directory=tmp_path, output_file="out"),
        ),
        tracked=manager,
    )
    result = run.run()
    assert result.return_code == 0
    assert run.file_state == RunFileState.DONE
    assert run.record.files.outputs.captured_at is not None
    assert len(run.record.files.outputs.versions_by_path()) == 1
    assert (tmp_path / "out").read_text() == "output\n"
    if tracked:
        assert manager.store.get(run.id).files == run.record.files


def test_recovered_collection_does_not_import_local_files(tmp_path, monkeypatch):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files import availability

    output = tmp_path / "out"
    output.write_text("finished")
    manager = RunManager(MemoryRunStore())
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path,
        files=FileManifest(outputs=OutputFiles((FileEntry(output),), stdout_index=0))))
    record = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                                file_state=RunFileState.DISCOVERING)
    monkeypatch.setattr(availability, "capture_result_files",
                        lambda *a, **k: pytest.fail("collection must not import"))
    completed = manager.collect_files(record)
    assert completed.file_state == RunFileState.DONE
    assert len(completed.files.outputs.versions_by_path()) == 1
    _path, _version = next(iter(completed.files.outputs.versions_by_path().items()))
    assert _version.is_current(_path)


@pytest.mark.parametrize("tracked", [False, True])
def test_detached_submission_releases_staging_session(tmp_path, tracked, monkeypatch):

    manager = RunManager(MemoryRunStore()) if tracked else False
    spec = ExecutionSpec(
        (sys.executable, "-c", "print('output')"),
        file_plan=FilePlan(directory=tmp_path, output_file="out"),
    )
    from kkrunner.backends import SupervisedBackend
    run = configured_run(execution_configuration(SupervisedBackend), spec, tracked=manager, detached=True)
    assert not hasattr(run, "_file_session")
    staged = []
    prepare = file_session_module.prepare_submission

    def initialize(*args, **kwargs):
        staged.append(True)
        return prepare(*args, **kwargs)

    monkeypatch.setattr(file_session_module, "prepare_submission", initialize)
    run.submit()
    assert not hasattr(run, "_file_session")
    assert staged == [True]
    assert run.spec is spec
    opened = []
    original = file_session_module.validate_collection

    def open_session(*args):
        assert run.state.is_terminal
        opened.append(run.record.files)
        return original(*args)

    monkeypatch.setattr(file_session_module, "validate_collection", open_session)
    assert run.wait().return_code == 0
    assert len(opened) == 1
    assert not hasattr(run, "_file_session")
    assert (tmp_path / "out").read_text() == "output\n"
    assert run.spec is spec
    assert (tuple(run.record.files.outputs.versions_by_path().values())[0].digest is not None) == tracked
    _path, _version = next(iter(run.record.files.outputs.versions_by_path().items()))
    assert _version.is_current(_path)


def test_wait_resumes_latest_collection_manifest(tmp_path, monkeypatch):
    from kkrunner.files import FileEntry, FileSpec

    first = RunManager(MemoryRunStore())
    pattern = str(tmp_path / "part-*.dat")
    original = str(tmp_path / "part-one.dat")
    unrelated = str(tmp_path / "part-later.dat")
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec(
            (sys.executable, "-c", "pass"),
            file_plan=FilePlan(directory=tmp_path, output_files=(FileSpec(pattern),)),
        ),
        tracked=first, detached=True,
    )
    run.submit()
    # A previous owner has finished discovery but has not yet captured the
    # manifest. The original submitter must not start discovery again.
    with open(original, "w") as stream:
        stream.write("original")
    manifest = run.record.files
    manifest = replace(manifest, outputs=replace(manifest.outputs, entries=(
        FileEntry(original, availability_state="available"),
    )))
    saved = save_snapshot(
        run.record, state=RunState.FINISHED, return_code=0,
        file_state=RunFileState.COLLECTING, files=manifest.with_outputs(manifest.outputs.freeze()),
    )
    assert not hasattr(run, "_file_session")
    opened = []
    original_open = file_session_module.validate_collection

    def open_session(target, files):
        assert files == saved.files
        assert target == saved.execution.target
        opened.append(files)
        return original_open(target, files)

    monkeypatch.setattr(file_session_module, "validate_collection", open_session)
    with open(unrelated, "w") as stream:
        stream.write("not part of this collection")
    run.wait()
    assert opened == [saved.files]
    assert not hasattr(run, "_file_session")
    completed = first.store.get(run.id)
    assert completed.file_state == RunFileState.DONE
    assert {_path for _path, version in completed.files.outputs.versions_by_path().items()} == {original}


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("publication", ["pending", "ready", "failed"])
@pytest.mark.parametrize("owner", ["history", "tracked", "untracked"])
def test_cancel_records_publication_without_collecting_files(tmp_path, monkeypatch, remote, publication, owner):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.files import FileEntry, FileManifest, FileMapping
    from kkrunner.execution import ExecutionStatus
    from kkrunner.targets import LocalTarget, SshTarget

    target = SshTarget("cluster") if remote else LocalTarget()
    from kkrunner.runs.run import Run

    manager = RunManager(MemoryRunStore()) if owner != "untracked" else None
    client = execution_configuration(SupervisedBackend, target=target)
    output = tmp_path / "out"
    record = RunRecord.new(
        directory=tmp_path, remote_directory="/work" if remote else None,
        target=target, backend=client.backend, processing_required=True,
        files=FileManifest(
            outputs=named_outputs(stdout=FileEntry(output, "/work/out" if remote else None)),
            mapping=FileMapping(tmp_path, "/work") if remote else None,
        ),
    )
    record = record.update_files(file_state=RunFileState.PREPROCESSING).begin_submission()
    record = record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="native-job")
    if manager is not None:
        record = manager.store.save(record)

    def cancel(target, operation, identity):
        assert operation.method == "cancel"
        assert identity == "native-job"
        return {"state": "cancelled", "return_code": -15,
                "output_pending": publication == "pending",
                "file_error": "publisher failed" if publication == "failed" else None}

    def unexpected(*args, **kwargs):
        pytest.fail("Cancellation must not collect files or acknowledge the result")

    monkeypatch.setattr(type(target), "call", cancel)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", lambda _: pytest.fail("No client is needed"))
    monkeypatch.setattr(file_session_module, "validate_collection", unexpected)
    monkeypatch.setattr("kkrunner.runs.files.acknowledge_receipts", unexpected)
    if owner == "history":
        cancelled = manager.cancel(record.id)
    else:
        run = Run(record=record)
        run.cancel()
        cancelled = run.record
    assert cancelled.state == RunState.CANCELLED
    assert cancelled.return_code == -15
    expected = {"pending": RunFileState.WAITING, "ready": RunFileState.DISCOVERING,
                "failed": RunFileState.FAILED}[publication]
    assert cancelled.file_state == expected
    assert cancelled.files.outputs.captured_at is None
    assert cancelled.is_active is (publication != "failed")
    if publication == "failed":
        assert cancelled.file_failure_phase == FailurePhase.OUTPUT
        assert cancelled.file_message == "publisher failed"
        assert cancelled.files.outputs.stdout.availability_state == "failed"
    if manager is not None:
        assert manager.store.get(record.id) == cancelled
        assert manager.cancel(record.id) == cancelled
    if owner != "history":
        assert run.cancel() is None
        assert run.record == cancelled


def test_file_completion_does_not_reinterpret_late_launch_failure(tmp_path):
    from kkrunner.files import FileEntry, FileManifest

    manager = RunManager(MemoryRunStore())
    output = tmp_path / "out"
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, files=FileManifest(
            outputs=OutputFiles((FileEntry(output, availability_state="pending"),), stdout_index=0),
        ),
    ))
    record = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                                file_state=RunFileState.DISCOVERING)
    # This delayed report contradicts the already confirmed native outcome.
    # It cannot establish that the collection should skip the output.
    current = record.update_native(ExecutionStatus(RunState.FAILED, failure_phase=FailurePhase.LAUNCH))
    assert current.state == RunState.FINISHED
    assert current.return_code == 0
    assert current.failure_phase is None
    assert current.files == record.files
    assert current.file_state == RunFileState.DISCOVERING

    output.write_text("confirmed output")
    completed = manager.collect_files(current)
    assert completed.file_state == RunFileState.DONE
    assert completed.files.outputs.stdout.availability_state == "available"
    _path, _version = next(iter(completed.files.outputs.versions_by_path().items()))
    assert _version.is_current(_path)


@pytest.mark.parametrize("tracked", [False, True])
def test_local_close_failure_after_acceptance_preserves_native_state(tmp_path, monkeypatch, tracked):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.execution import ExecutionStatus
    from types import SimpleNamespace

    def fail_close():
        raise OSError("local file session close failed")

    output = SimpleNamespace(name=str(tmp_path / "out"), flush=lambda: None, close=fail_close)
    manager = RunManager(MemoryRunStore()) if tracked else False
    run = configured_run(execution_configuration(SupervisedBackend), 
        ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path, output_file=output)), tracked=manager,
    )

    def accept(record, request, *, submit_only=False, follow_options=None):
        assert run.state == RunState.SUBMITTING
        return "accepted-job", ExecutionStatus(RunState.QUEUED), None

    monkeypatch.setattr(run, "_submit_native", accept)
    if tracked:
        def acknowledge(execution):
            assert execution.backend_id == "accepted-job"
            assert execution.submission_key is not None
            return True

        monkeypatch.setattr("kkrunner.client.backend_execution.acknowledge_native",
                            lambda execution, operation: acknowledge(execution))

    with pytest.raises(OSError, match="local file session close failed"):
        run.submit()
    assert run.backend_id == "accepted-job"
    assert run.state == RunState.QUEUED
    assert run.file_state == RunFileState.WAITING
    if tracked:
        record = manager.store.get(run.id)
        assert record.state == RunState.QUEUED
        assert record.file_state == RunFileState.WAITING


@pytest.mark.parametrize("tracked", [False, True])
def test_live_missing_required_artifact_preserves_execution_outcome(tmp_path, tracked):
    manager = RunManager(MemoryRunStore()) if tracked else False
    run = configured_run(execution_configuration(), 
        ExecutionSpec(
            (sys.executable, "-c", "pass"),
            file_plan=FilePlan(directory=tmp_path, output_files=("missing.dat",)),
        ),
        tracked=manager,
    )
    with pytest.raises(OSError, match="missing"):
        run.run()
    assert run.state == RunState.FINISHED
    assert run.record.return_code == 0
    assert run.file_state == RunFileState.FAILED
    assert run.record.file_failure_phase == FailurePhase.DISCOVERY
    if tracked:
        assert manager.store.get(run.id).file_failure_phase == FailurePhase.DISCOVERY


@pytest.mark.parametrize("processing_required", [False, True])
def test_explicit_refresh_recovers_local_collection_without_backend(tmp_path, monkeypatch, processing_required):
    from kkrunner.backends import BackendConfig
    from kkrunner.files import FileManifest, FileEntry

    output = tmp_path / "out"
    output.write_text("finished output")
    manager = RunManager(MemoryRunStore())
    manifest = FileManifest(outputs=OutputFiles((FileEntry(local_path=str(output)),), stdout_index=0))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, processing_required=processing_required,
        backend=BackendConfig("not-installed"), files=manifest,
    ))
    record = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                                file_state=RunFileState.DISCOVERING)
    assert not record.execution.available
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", lambda *_: pytest.fail("No execution client needed"))
    competing = RunRecord.new(store=manager.store, directory=tmp_path, files=manifest)

    with pytest.raises(DuplicateSubmissionError):
        reserve_submitting(manager, competing)
    assert manager.store.get(record.id) == record

    manager.refresh((record,))
    if processing_required:
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(manager, competing)
    else:
        reserved = reserve_submitting(manager, competing)
        assert reserved.state == RunState.SUBMITTING

    saved = manager.store.get(record.id)
    assert saved.file_state == (RunFileState.READY if processing_required else RunFileState.DONE)
    assert saved.files.outputs.captured_at is not None
    assert output.read_text() == "finished output"

def test_owned_completion_preserves_new_native_diagnostic_without_extra_read(tmp_path, monkeypatch):
    first = RunManager(RunStore(tmp_path / "records"))
    peer = RunManager(RunStore(tmp_path / "records"))

    def process(outcome):
        current = peer.store.get(run.id)
        observed = current.update_native(ExecutionStatus(
            RunState.FINISHED, return_code=0, message="late native diagnostic",
        ))
        assert observed.message == "late native diagnostic"
        assert observed.file_state == RunFileState.POSTPROCESSING

        def unexpected_read(*args):
            pytest.fail("Owned terminal completion should update the current record directly")

        monkeypatch.setattr(first.store, "get", unexpected_read)
        return outcome.return_code

    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=tmp_path)),
        tracked=first, process_result=process,
    )
    assert run.run() == 0
    completed = peer.store.get(run.id)
    assert completed.file_state == RunFileState.POSTPROCESSED
    assert completed.state == RunState.FINISHED
    assert completed.message == "late native diagnostic"
    assert run.record == completed


def test_group_refresh_batches_status_before_acknowledging_completed_receipts(tmp_path, monkeypatch):
    from kkrunner.backends import SupervisedBackend

    manager = RunManager(RunStore(tmp_path / "records"))
    client = execution_configuration(SupervisedBackend)
    records = []
    for identity in ("first", "second"):
        record = reserve_submitting(manager, RunRecord.new(store=manager.store,
            directory=tmp_path, target=client.target, backend=client.backend,
        ))
        records.append(save_snapshot(
            record, state=RunState.RUNNING,
            execution=record.execution.submitted(identity),
        ))

    acknowledgements = []

    calls = []

    def invoke(target, operation, identity):
        calls.append(operation.method)
        if operation.method == "status":
            assert identity == ["first", "second"]
            return [{"state": "finished", "return_code": 0} for _ in identity]
        assert operation.method == "acknowledge"
        record = next(r for r in records if r.execution.backend_id == identity)
        assert manager.store.get(record.id).file_state == RunFileState.DONE
        lock = manager.store.observation_lock(record)
        assert lock.acquire(blocking=False)
        lock.release()
        acknowledgements.append(identity)
        return True

    monkeypatch.setattr(type(client.target), "call", invoke)

    completed = manager.refresh(records)
    assert all(r.file_state == RunFileState.DONE for r in completed)
    assert acknowledgements == ["first", "second"]
    assert calls == ["status", "acknowledge", "acknowledge"]


@pytest.mark.parametrize("processing_required", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_live_and_recovered_collection_publish_same_file_progress(tmp_path, processing_required, missing):
    from kkrunner.files import FileManifest

    manager = RunManager(MemoryRunStore())
    live_dir = tmp_path / "live"
    saved_dir = tmp_path / "saved"
    live_dir.mkdir()
    saved_dir.mkdir()
    code = "pass" if missing else "open('result', 'w').write('result')"
    spec = ExecutionSpec(
        (sys.executable, "-c", code),
        file_plan=FilePlan(directory=live_dir, output_files=("result",)),
    )
    live = configured_run(execution_configuration(DirectBackend), 
        spec, tracked=manager, processing_required=processing_required,
    )
    if missing:
        with pytest.raises(OSError, match="result"):
            live.run()
    elif processing_required:
        from kkrunner.runs.processing import ProcessingPending
        with pytest.raises(ProcessingPending):
            live.run()
    else:
        live.run()

    saved_spec = replace(spec, file_plan=replace(spec.file_plan, directory=str(saved_dir)))
    if not missing:
        (saved_dir / "result").write_text("result")
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=saved_dir, files=FileManifest.from_plan(saved_spec.file_plan),
        processing_required=processing_required,
    ))
    record = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                           file_state=RunFileState.DISCOVERING)
    recovered = manager.collect_files(record)
    assert recovered.file_state == live.file_state
    assert recovered.file_failure_phase == live.record.file_failure_phase
    assert ordinary_outputs(recovered.files.outputs)[0].availability_state == ordinary_outputs(live.record.files.outputs)[0].availability_state
    assert recovered.state == live.state == RunState.FINISHED
    assert recovered.return_code == live.record.return_code == 0
    assert bool(recovered.files.outputs.captured_at) == bool(live.record.files.outputs.captured_at)


@pytest.mark.parametrize("state,pending,error,observed", [
    (RunState.RUNNING, False, None, False),
    (RunState.UNKNOWN, False, None, False),
    (RunState.UNKNOWN, False, "lost publisher", True),
    (RunState.FINISHED, False, None, True),
    (RunState.FINISHED, False, "", True),
    (RunState.FINISHED, True, None, False),
    (RunState.FINISHED, True, "publisher error", False),
])
def test_file_publication_decision_controls_ownership(tmp_path, monkeypatch, state, pending, error, observed):
    manager = RunManager(MemoryRunStore())
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    status = ExecutionStatus(state, output_pending=pending, file_error=error)
    assert status.publication_observed is observed
    record = record.update_native(status)
    acquire = manager.store.observation_lock
    calls = []

    def observation_lock(run):
        calls.append(run.id)
        return acquire(run)

    monkeypatch.setattr(manager.store, "observation_lock", observation_lock)
    run_observation.apply_file_observation(record)
    assert calls == ([record.id] if observed and state.is_terminal else [])
    lock = acquire(record)
    assert lock.acquire(blocking=False)
    lock.release()


def test_independent_cancel_without_identity_uses_shared_capability_error(tmp_path, monkeypatch):
    from kkrunner.backends.contracts import UnsupportedCapability
    from kkrunner.targets import LocalTarget

    manager = RunManager(MemoryRunStore())
    client = execution_configuration(DirectBackend)
    record = reserve_submitting(manager, RunRecord.new(store=manager.store,
        directory=tmp_path, target=client.target, backend=client.backend,
    ))

    def unexpected(*args, **kwargs):
        pytest.fail("No native cancellation without an identity")

    monkeypatch.setattr(LocalTarget, "call", unexpected)
    with pytest.raises(UnsupportedCapability, match="No independent cancellation"):
        cancel_execution(record.execution)
    with pytest.raises(UnsupportedCapability, match="No independent cancellation"):
        manager.cancel(record.id)
    assert manager.store.get(record.id) == record


@pytest.mark.parametrize("decision, available", [
    ("publication_error", True), ("launch_failure", True), ("captured", True),
    ("publication_error", False), ("launch_failure", False), ("captured", False),
    ("pending", False),
])
@pytest.mark.parametrize("route", ["direct", "refresh", "collect", "observe"])
def test_known_collection_decision_needs_no_filesystem_session(tmp_path, monkeypatch, decision, available, route):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.availability import snapshot_result_files
    from kkrunner.runs.processing import finish_files
    from kkrunner.runs.records import RunRecord
    from kkrunner.runs.manager import RunManager
    from kkrunner.targets import LocalTarget, target_from_dict
    from kkrunner import RunStore

    path = tmp_path / "out"
    files = FileManifest(outputs=OutputFiles((FileEntry(path, availability_state="pending"),), stdout_index=0))
    target = LocalTarget() if available else target_from_dict({"kind": "retired-transport", "host": "cluster"})
    manager = RunManager(RunStore(tmp_path / "runs")) if route != "direct" else None
    record = RunRecord.new(directory=tmp_path, files=files, target=target)
    if decision == "captured":
        files = snapshot_result_files(files.with_outputs(files.outputs.publish_results(pending=("skipped", None)).freeze()))
        record = replace(record, files=files)
    if manager is not None:
        record = manager.store.save(record)
    status = (
        ExecutionStatus(RunState.FAILED, failure_phase=FailurePhase.LAUNCH)
        if decision == "launch_failure" else
        ExecutionStatus(RunState.FINISHED, return_code=0,
                        file_error="publisher lost" if decision == "publication_error" else None)
    )
    record = record.update_native(status)

    def unexpected(*args, **kwargs):
        pytest.fail("The committed producer decision needs no filesystem collection")
    monkeypatch.setattr(file_session_module, "validate_collection", unexpected)
    if route == "direct":
        confirmed, error = finish_files(record)
        if decision == "publication_error":
            assert str(error) == "publisher lost"
        else:
            assert error is None
    elif route == "refresh":
        confirmed, = manager.refresh((record,))
    elif route == "observe":
        monkeypatch.setattr("kkrunner.runs.files.acknowledge_receipts", unexpected)
        confirmed = run_observation.apply_file_observation(record)
    elif decision == "pending":
        with pytest.raises(ValueError, match="available target"):
            manager.collect_files(record)
        confirmed = manager.store.get(record.id)
    else:
        confirmed = manager.collect_files(record)
    if decision == "pending":
        assert confirmed == record
        assert confirmed.file_state == RunFileState.DISCOVERING
        return
    if decision == "publication_error":
        assert confirmed.file_message == "publisher lost"
        assert confirmed.file_state == RunFileState.FAILED
        assert confirmed.file_failure_phase == FailurePhase.OUTPUT
        assert confirmed.files.outputs.stdout.availability_state == "failed"
    else:
        assert confirmed.file_state == RunFileState.DONE
        assert confirmed.files.outputs.stdout.availability_state == "skipped"


@pytest.mark.parametrize("producer_error, cleanup_fails", [
    ("publisher lost", False), ("", False),
    ("publisher lost", True), ("", True), (None, True),
])
@pytest.mark.parametrize("collect", [False, True])
def test_publication_error_precedes_stream_cleanup_error(tmp_path, monkeypatch, producer_error, cleanup_fails, collect):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.runs.processing import finish_files

    record = RunRecord.new(
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles((FileEntry(tmp_path / "out", availability_state="pending"),), stdout_index=0)),
    ).update_native(ExecutionStatus(RunState.FINISHED, return_code=0, file_error=producer_error))
    if producer_error is None:
        record = replace(record, file_failure_phase=FailurePhase.OUTPUT)

    def unexpected(*args, **kwargs):
        pytest.fail("A known publication or cleanup failure must not start filesystem collection")

    monkeypatch.setattr(file_session_module, "validate_collection", unexpected)
    close_error = OSError("close failed") if cleanup_fails else None
    confirmed, error = finish_files(record, close_error=close_error, collect=collect)
    assert str(error) == confirmed.file_message == ("close failed" if producer_error is None else producer_error)
    if producer_error is None:
        assert error is close_error
    assert confirmed.file_failure_phase == (FailurePhase.DISCOVERY if producer_error is None else FailurePhase.OUTPUT)
    assert confirmed.file_state == RunFileState.FAILED
    assert confirmed.files.outputs.stdout.availability_state == "failed"


def test_refresh_delegates_status_eligibility_to_client(tmp_path, monkeypatch):
    from kkrunner.backends.contracts import UnsupportedCapability

    client = execution_configuration(DirectBackend)
    manager = RunManager(MemoryRunStore())
    records = tuple(
        reserve_submitting(manager, RunRecord.new(store=manager.store,
            directory=tmp_path, target=client.target, backend=client.backend,
        )).update_native(ExecutionStatus(RunState.RUNNING), backend_id=identity)
        for identity in ("first", "second")
    )

    calls = []

    def observe(target, operation, identities):
        assert operation.method == "status"
        calls.append(identities)
        raise UnsupportedCapability("This backend has no independent status query")

    monkeypatch.setattr(type(client.target), "call", observe)
    refreshed = manager.refresh(records)
    assert calls == [["first", "second"]]
    for before, after in zip(records, refreshed):
        assert after.state == RunState.UNKNOWN
        assert after.message == "This backend has no independent status query"
        assert after.execution == before.execution
        assert after.files == before.files
        assert after.file_state == before.file_state
        assert after.is_active
        assert manager.store.get(before.id) == after


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("live", [False, True])
def test_deferred_remote_collection_needs_no_history_transaction(tmp_path, monkeypatch, durable, live):
    from kkrunner.targets import SshTarget
    from kkrunner.runs.run import Run
    from kkrunner.runs.processing import finish_files

    store = RunStore(tmp_path / "runs") if durable else MemoryRunStore()
    manager = RunManager(store)
    record = reserve_submitting(manager, RunRecord.new(store=manager.store,
        directory=tmp_path, target=SshTarget("cluster"), remote_directory="/work",
        files=FileManifest(mapping=FileMapping(tmp_path, "/work")),
    ))
    record = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    assert record.file_state == RunFileState.DISCOVERING

    def unexpected(*args, **kwargs):
        pytest.fail("Unchanged collection must not open a session or update history")

    monkeypatch.setattr(store, "update", unexpected)
    monkeypatch.setattr(file_session_module, "validate_collection", unexpected)
    if live:
        run = Run(record=record)
        with store.observation_lock(record):
            confirmed, error = finish_files(run.record, publish=run._set_file_state, retrieve_ended=False)
        assert error is None
        assert confirmed == run.record == record
    else:
        assert manager.refresh((record,), retrieve_ended=False) == (record,)
    assert store.get(record.id) == record


def test_live_collection_keeps_classified_failure_and_original_exception(tmp_path, monkeypatch):
    from kkrunner.runs import processing as processing_module

    manager = RunManager(MemoryRunStore())
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=tmp_path)),
        tracked=manager,
    )
    failure = OSError("raw transfer exception")

    classify = processing_module.collection_fields

    def collect(target, files, **kwargs):
        return files, failure

    def classify_failure(record, **kwargs):
        fields = classify(record, **kwargs)
        if kwargs.get("collection_error") is failure:
            fields["file_message"] = "classified collection diagnostic"
        return fields

    monkeypatch.setattr(file_session_module, "collect_results", collect)
    monkeypatch.setattr(processing_module, "collection_fields", classify_failure)
    with pytest.raises(OSError) as exc:
        run.run()
    assert exc.value is failure
    saved = manager.store.get(run.id)
    assert saved.file_state == RunFileState.FAILED
    assert saved.file_failure_phase == FailurePhase.FILES
    assert saved.file_message == "classified collection diagnostic"
    assert saved.state == RunState.FINISHED
    assert saved.return_code == 0


@pytest.mark.parametrize("tracking", ["none", "memory", "disk"])
def test_live_collection_uses_record_owner_durability(tmp_path, monkeypatch, tracking):

    store = None if tracking == "none" else (
        MemoryRunStore() if tracking == "memory" else RunStore(tmp_path / "runs")
    )
    finalize = file_session_module.collect_results
    calls = []

    def observe(target, files, *, sync=True, **kwargs):
        calls.append(sync)
        return finalize(target, files, sync=sync, **kwargs)

    monkeypatch.setattr(file_session_module, "collect_results", observe)
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=tmp_path)),
        tracked=False if store is None else RunManager(store),
    )
    assert run.run().return_code == 0
    assert calls == [tracking == "disk"]
    assert run.record.durable is (tracking == "disk")


@pytest.mark.parametrize("mode", ["raw", "tracked", "processor", "validator"])
def test_local_regular_file_digest_capture_depends_on_consumer(tmp_path, monkeypatch, mode):
    from pathlib import Path
    from kkrunner.files import versions

    source, output = tmp_path / "input.dat", tmp_path / "out"
    source.write_text("input")
    original = versions.file_digest
    hashed = []

    def observe(path, **kwargs):
        hashed.append(Path(path).name)
        return original(path, **kwargs)

    monkeypatch.setattr(versions, "file_digest", observe)
    manager = RunManager(MemoryRunStore()) if mode == "tracked" else False
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec(
            (sys.executable, "-c", "print('output')"),
            file_plan=FilePlan(directory=tmp_path, input_file=source, output_file=output),
        ),
        tracked=manager, process_result=(lambda outcome: outcome) if mode == "processor" else None,
    )

    def validate(files):
        assert input_version(files, source).digest is not None

    result = run.run(validate_inputs=validate if mode == "validator" else None)
    assert result.return_code == 0
    assert result.input_file == str(source)
    assert result.output_file == str(output)
    assert run.record.files.outputs.captured_at is not None
    assert input_version(run.record.files, source).is_current(source)
    _path, _version = next(iter(run.record.files.outputs.versions_by_path().items()))
    assert _version.is_current(_path)
    expected = {"raw": [], "tracked": ["input.dat", "out"],
                "processor": [], "validator": ["input.dat"]}[mode]
    assert hashed == expected
    assert (input_version(run.record.files, source).digest is not None) == (mode in ("tracked", "validator"))
    assert (tuple(run.record.files.outputs.versions_by_path().values())[0].digest is not None) == (mode == "tracked")


@pytest.mark.parametrize("validate", [False, True])
def test_local_auxiliary_input_tree_does_not_need_provenance_without_consumer(tmp_path, monkeypatch, validate):
    from kkrunner import FileSpec
    from kkrunner.files import versions

    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "data").write_text("payload")
    original = versions.file_digest
    calls = []

    def observe(path, **kwargs):
        calls.append(path)
        return original(path, **kwargs)

    monkeypatch.setattr(versions, "file_digest", observe)
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec(
            (sys.executable, "-c", "from pathlib import Path; assert Path('tree/data').is_file()"),
            file_plan=FilePlan(directory=tmp_path, input_files=(FileSpec("tree", kind="directory"),)),
        ),
        tracked=False,
    )

    def validator(files):
        assert input_version(files, tree / "data").digest == original(tree / "data")

    assert run.run(validate_inputs=validator if validate else None).return_code == 0
    assert len(calls) == int(validate)
    assert input_version(run.record.files, tree) is None
    version = input_version(run.record.files, tree / "data")
    assert version.is_current(tree / "data")
    assert version.digest == (original(tree / "data") if validate else None)


def test_interrupted_lazy_collection_preserves_concrete_file_progress(tmp_path, monkeypatch):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.runs.processing import finish_files

    path = tmp_path / "out"
    files = FileManifest(outputs=OutputFiles((FileEntry(path, availability_state="pending"),), stdout_index=0))
    record = RunRecord.new(directory=tmp_path, files=files).update_native(
        ExecutionStatus(RunState.FINISHED, return_code=0),
    ).update_files(file_state=RunFileState.COLLECTING)
    progress = files.with_outputs(files.outputs.publish_results({str(path): {"availability": ("available", None)}}))
    saved = []

    def interrupted(target, files, **kwargs):
        return progress, asyncio.CancelledError("collection interrupted")

    monkeypatch.setattr(file_session_module, "collect_results", interrupted)
    def publish(**fields):
        saved.append(fields)
        return record.update_files(**fields)

    with pytest.raises(asyncio.CancelledError, match="collection interrupted"):
        finish_files(record, publish=publish)
    assert saved == [dict(files=progress, file_state=RunFileState.COLLECTING)]


@pytest.mark.parametrize("detached", [False, True])
@pytest.mark.parametrize("tracked", [False, True])
def test_interrupted_collection_keeps_confirmed_partial_progress(tmp_path, monkeypatch, detached, tracked):

    manager = RunManager(MemoryRunStore()) if tracked else False
    output = tmp_path / "out"
    from kkrunner.backends import SupervisedBackend
    run = configured_run(execution_configuration(SupervisedBackend if detached else DirectBackend), 
        ExecutionSpec(
            (sys.executable, "-c", "print('output')"),
            file_plan=FilePlan(directory=tmp_path, output_file=output),
        ),
        tracked=manager, detached=detached,
    )
    if detached:
        run.submit()
        assert not hasattr(run, "_file_session")

    def interrupted(target, files, **kwargs):
        assert not hasattr(run, "_file_session")
        assert run.state is RunState.FINISHED
        return files.with_outputs(files.outputs.publish_results({str(output): {"availability": ("available", None)}})), asyncio.CancelledError("collection interrupted")

    monkeypatch.setattr(file_session_module, "collect_results", interrupted)
    original = run._set_file_state

    def persist(file_state, **fields):
        assert file_state != RunFileState.FAILED
        return original(file_state, **fields)

    monkeypatch.setattr(run, "_set_file_state", persist)
    with pytest.raises(asyncio.CancelledError, match="collection interrupted"):
        (run.wait if detached else run.run)()
    assert run.state is RunState.FINISHED
    assert run.record.return_code == 0
    assert run.file_state is RunFileState.COLLECTING
    assert run.record.file_failure_phase is None
    assert run.record.files.outputs.stdout.availability_state == "available"
    assert not hasattr(run, "_file_session")
    if tracked:
        assert manager.store.get(run.id).files == run.record.files


def test_collection_rejects_nonterminal_record(tmp_path):
    from kkrunner.runs.processing import finish_files

    record = RunRecord.new(directory=tmp_path)
    with pytest.raises(ValueError, match="confirmed terminal execution state"):
        finish_files(record)


@pytest.mark.parametrize("mode", ["local", "shared", "remote"])
def test_collection_transfer_policy_comes_from_committed_manifest(tmp_path, monkeypatch, mode):
    from kkrunner.files.manifest import FileManifest, FileMapping
    from kkrunner.runs.processing import finish_files
    from kkrunner.targets import LocalTarget, SshTarget

    target = LocalTarget() if mode == "local" else SshTarget("cluster")
    mapping = None if mode == "local" else FileMapping(
        str(tmp_path), "/remote", shared_filesystem=mode == "shared",
    )
    files = FileManifest(mapping=mapping)
    record = RunRecord.new(
        directory=tmp_path, target=target, files=files,
    ).update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    events = []

    def discover(target, files, *, require_outputs, local_stream_decision):
        assert require_outputs and local_stream_decision is None
        events.append("discover")
        return files, OSError("discovery started")

    def restore(target, files):
        events.append("restore")
        return files

    monkeypatch.setattr(file_session_module, "validate_collection", restore)
    monkeypatch.setattr(file_session_module, "discover_results", discover)
    confirmed, error = finish_files(record, retrieve_ended=False)
    expected = []
    if mode == "remote":
        assert error is None
        assert confirmed is record
        assert confirmed.file_state is RunFileState.DISCOVERING
    else:
        expected.extend(("restore", "discover"))
        assert isinstance(error, OSError)
        assert confirmed.file_failure_phase is FailurePhase.DISCOVERY
    assert events == expected


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("target_kind", ["local", "remote", "shared"])
def test_skipped_collection_classifies_only_existing_file_failures(tmp_path, monkeypatch, failed, target_kind):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.manifest import FileMapping
    from kkrunner.runs import processing
    from kkrunner.targets import LocalTarget, SshTarget

    target = LocalTarget() if target_kind == "local" else SshTarget("cluster")
    mapping = None if target_kind == "local" else FileMapping(
        str(tmp_path), "/remote", shared_filesystem=target_kind == "shared",
    )
    files = FileManifest(mapping=mapping, outputs=named_outputs(
        stdout=FileEntry(str(tmp_path / "out"), availability_state="failed" if failed else "pending",
                         availability_message="existing error" if failed else None),
    ))
    calls = []
    requires_transfer = processing.requires_file_transfer

    def observe(target, **kwargs):
        calls.append(target)
        return requires_transfer(target, **kwargs)

    monkeypatch.setattr(processing, "requires_file_transfer", observe)
    fields = processing.skipped_collection_fields(target, files)
    assert calls == ([target] if failed else [])
    assert fields["file_state"] == (RunFileState.FAILED if failed else RunFileState.DONE)
    assert fields["file_failure_phase"] == (
        (FailurePhase.DOWNLOAD if target_kind == "remote" else FailurePhase.FILES) if failed else None
    )
    assert fields["files"].outputs.stdout.availability_state == ("failed" if failed else "skipped")


@pytest.mark.parametrize("publication", [None, False, True])
def test_refresh_respects_publication_evidence_and_file_ownership(tmp_path, monkeypatch, publication):
    from kkrunner.backends.config import BackendConfig

    manager = RunManager(MemoryRunStore())
    record = RunRecord.new(directory=tmp_path, backend=BackendConfig("direct"))
    record = record.update_files(file_state=RunFileState.PREPROCESSING).begin_submission()
    record = manager.store.save(record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="job"))
    status = ExecutionStatus(RunState.FINISHED, output_pending=publication)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", lambda *_: (status,))
    lock = manager.store.observation_lock(record)
    assert lock.acquire(blocking=False)
    try:
        observed, = manager.refresh((record,))
        assert observed.state == RunState.FINISHED
        assert observed.file_state == (RunFileState.DISCOVERING if publication is False else RunFileState.WAITING)
    finally:
        lock.release()
    recovered, = manager.refresh((observed,))
    assert recovered.file_state == (RunFileState.WAITING if publication is True else RunFileState.DONE)
    assert recovered.return_code is None
