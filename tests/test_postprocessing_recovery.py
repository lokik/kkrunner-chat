"""Durable completion and retry ownership without application result readers."""
from kkrunner.files import FileEntry, FileManifest, FileVersion
from kkrunner import MemoryRunStore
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

@pytest.mark.parametrize("role, route, when", [
    ("input", "retry", "before"), ("input", "attached", "during"), ("input", "retry", "during"),
    ("file", "live", "during"), ("file", "retry", "before"),
    ("directory", "retry", "before"), ("directory", "retry", "during"),
    ("file", "attached", "native"), ("file", "retry", "native"),
])
def test_processing_respects_captured_input_and_output_identity(tmp_path, role, route, when):
    from kkrunner.files import FileState
    from kkrunner.runs.run import Run

    manager = RunManager(RunStore(tmp_path / "runs"))
    source, output = tmp_path / "original.inp", tmp_path / "result.out"
    input_change = role == "input"
    path = source if input_change else output
    seen, delivered = [], []
    native = when == "native"
    late_state = RunState.FAILED if route == "retry" else RunState.CANCELLED

    def change():
        if role == "directory":
            path.rmdir()
            if when == "during":
                path.write_text("not a directory")
        elif when == "before":
            path.unlink()
        else:
            path.write_text("changed by processor")

    def parse(outcome):
        seen.append(outcome)
        if native:
            claimed = manager.store.get(run_id)
            assert claimed.file_state == RunFileState.POSTPROCESSING
            assert (outcome.state, outcome.return_code) == (RunState.FINISHED, None)
            claimed.update_native(ExecutionStatus(late_state, return_code=7, message="late native diagnostic"))
            return outcome
        if input_change:
            assert outcome.input_file == (str(source) if when == "during" else None)
            assert outcome.output_file == str(output)
        else:
            assert when == "during", "Changed capture reached processor"
        if when == "during":
            change()
        return output.read_bytes() if input_change else outcome

    if route == "live":
        spec = ExecutionSpec.from_declarations(("sh", "-c", "echo original"), directory=tmp_path, output_file=output)
        run = configured_run(execution_configuration(), spec, tracked=manager, process_result=parse)
        attempt, run_id = run.run, run.id
    else:
        if role == "directory":
            output.mkdir()
            outputs = OutputFiles(declarations=(FileEntry(output, kind="tree"),))
        else:
            output.write_bytes(b"captured result")
            outputs = named_outputs(stdout=FileEntry(output))
        if input_change:
            source.write_bytes(b"original input")
        files = capture_output_fixture(FileManifest(outputs=outputs, **(
            dict(input_declarations=None, input_path=str(source),
                 input_members=(FileEntry(source, version=FileVersion.capture(source)),)) if input_change else {})))
        assert files.outputs.state is FileState.CURRENT
        record = manager.store.save(RunRecord.new(directory=tmp_path, files=files, processing_required=True))
        record = save_snapshot(record, state=RunState.FINISHED, return_code=None if native else 0, file_state=RunFileState.READY,
                               **(dict(execution=record.execution.submitted("existing-backend")) if input_change else {}))
        run_id = record.id
        if route == "retry":
            if input_change:
                record = record.update_files(file_state=RunFileState.FAILED,
                    file_failure_phase=FailurePhase.POSTPROCESSING, file_message="earlier failure")
            def attempt():
                completed, result = manager.retry_postprocessing(record.id, parse)
                assert completed == manager.store.get(run_id)
                return result
        else:
            run = Run(manager=manager, record=record, process_result=parse, callback=lambda *args: delivered.append(args))
            attempt = run.wait

    if when == "before":
        change()
    successful = native or input_change and when == "before"
    if native:
        result = attempt()
        assert seen == [result] and (result.state, result.return_code) == (RunState.FINISHED, None)
        if route == "attached":
            assert delivered == [(manager.store.get(run_id), result)] and delivered[0][1] is result and run.exception is None
    elif successful:
        assert attempt() == b"captured result"
    else:
        with pytest.raises(RuntimeError if when == "during" else ValueError,
            match=("Original input changed during postprocessing" if input_change else
                   "changed during postprocessing" if when == "during" else "unchanged captured files")):
            attempt()
    assert len(seen) == int(input_change or when in ("during", "native"))
    saved = manager.store.get(run_id)
    assert (saved.state, saved.return_code) == ((late_state, 7) if native else (RunState.FINISHED, 0))
    if native:
        assert saved.message == "late native diagnostic"
    assert saved.file_state == (RunFileState.POSTPROCESSED if successful else RunFileState.FAILED)
    assert saved.files.outputs.captured_at is not None
    if not successful:
        assert saved.file_failure_phase == FailurePhase.POSTPROCESSING
    if route == "live":
        assert run.record == saved
    else:
        assert saved.files == files


def test_historical_retry_owns_only_selected_files_and_preserves_native_outcome(tmp_path, monkeypatch):
    from kkrunner.runs import DuplicateSubmissionError
    from kkrunner.projects import ProjectRepository

    projects = ProjectRepository(tmp_path / "projects")
    root = projects.create("Root")
    first, second, third = (projects.create(name, parent_id=root.id) for name in ("First", "Second", "Third"))
    disk, memory = projects.run_store, MemoryRunStore()
    manager = RunManager(project_repository=projects, conflict_stores=(memory,))
    other = RunManager(memory, conflict_stores=(disk,))
    output = tmp_path / "result.out"
    output.write_text("saved result")
    manifest = FileManifest(outputs=OutputFiles(declarations=(FileEntry(str(output)),), stdout_index=0))
    record = disk.save(RunRecord.new(store=disk, directory=tmp_path, files=manifest,
        project_id=first.id, processing_required=True))
    failed = save_snapshot(
        record,
        state=RunState.FINISHED,
        return_code=0,
        file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.POSTPROCESSING, file_message="original parser error",
        execution=record.execution.submitted("original"),
        files=capture_output_fixture(record.files),
    )
    with pytest.raises(TypeError, match="callable result processor"):
        manager.retry_postprocessing(failed, 42)
    assert disk.get(record.id) == failed and not disk.runs(active=True)
    monkeypatch.setattr("kkrunner.support.client_loop._client_loop",
                        lambda *a, **k: pytest.fail("Local retry needs no event loop"))

    active = other.reserve(RunRecord.new(store=memory, directory=tmp_path, files=manifest))
    monkeypatch.setattr(manager, "refresh", lambda *_: pytest.fail("Retry must not refresh conflicts"))
    with memory.observation_lock(active):
        with pytest.raises(DuplicateSubmissionError) as error:
            manager.retry_postprocessing(failed, lambda _: pytest.fail("Conflicting retry started"))
        assert error.value.conflicts == (active,)
        assert disk.get(failed.id) == failed and memory.get(active.id) == active
    other.forget(active, force=True)
    claim = manager._claim_file_phase

    def move_before_claim(record, phase):
        if record.project_id == first.id:
            projects.reassign_runs((record.id,), second.id)
            projects.delete(first.id, expected_generation=first.generation)
        return claim(record, phase)

    monkeypatch.setattr(manager, "_claim_file_phase", move_before_claim)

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

    def process(outcome):
        current = disk.get(record.id)
        assert current.file_state == RunFileState.POSTPROCESSING and current.project_id == second.id
        with pytest.raises(KeyError):
            projects.project(first.id)
        with pytest.raises(RuntimeError, match="live client"):
            manager.forget(current, force=True)
        with pytest.raises(RuntimeError, match="Another client owns postprocessing"):
            manager.retry_postprocessing(failed.id, lambda _: pytest.fail("Competing processor"))
        assert current.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)) == current
        projects.reassign_runs((current.id,), third.id)
        current.update_native(ExecutionStatus(RunState.FAILED, return_code=7))
        raise ValueError("parser error")

    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(manager.retry_postprocessing, failed.id, process)
        try:
            assert validating.wait(5)
            assert disk.get(record.id).file_state == RunFileState.POSTPROCESSING
            pool.submit(reserve_other).result(timeout=3)
        finally:
            release.set()
        with pytest.raises(ValueError, match="parser error"):
            future.result(timeout=5)
    latest = disk.get(record.id)
    assert (latest.state, latest.return_code, latest.message) == (RunState.FINISHED, 0, None)
    assert latest.file_state == RunFileState.FAILED and latest.project_id == third.id
    assert latest.file_failure_phase == FailurePhase.POSTPROCESSING and latest.file_message == "parser error"

    def recover(outcome):
        projects.reassign_runs((latest.id,), second.id)
        return output.read_text()

    completed, result = manager.retry_postprocessing(latest, recover)
    assert completed.project_id == second.id
    assert result == "saved result" and completed == disk.get(record.id)
    assert completed.file_state == RunFileState.POSTPROCESSED
    assert completed.file_failure_phase is None and completed.file_message is None


@pytest.mark.parametrize("reading", [False, True])
def test_interrupted_claim_preserves_captured_result_on_live_run_and_retry(tmp_path, monkeypatch, reading):
    from kkrunner.backends import DirectBackend
    from kkrunner.runs import processing as processing_module
    from kkrunner.projects import ProjectRepository

    projects = ProjectRepository(tmp_path / "projects")
    first, second = projects.create("First"), projects.create("Second")
    manager = RunManager(project_repository=projects)
    error = KeyboardInterrupt("processor interrupted after claim")
    attempts = []

    def fail(*args):
        current = manager.store.get(run.id)
        assert current.file_state == RunFileState.POSTPROCESSING
        assert current.files.outputs.captured_at is not None
        attempts.append(current.files)
        raise error

    run = configured_run(execution_configuration(DirectBackend),
        ExecutionSpec.from_declarations(("true",), directory=tmp_path),
        tracked=manager, project_id=first.id, process_result=fail)
    for operation in (run.run, lambda: manager.retry_postprocessing(run.id, fail)):
        with monkeypatch.context() as patch:
            if reading:
                patch.setattr(processing_module, "read_captured_result", fail)
            with pytest.raises(KeyboardInterrupt) as caught:
                operation()
        assert caught.value is error
        saved = manager.store.get(run.id)
        assert (saved.state, saved.return_code, saved.file_state) == (
            RunState.FINISHED, 0, RunFileState.POSTPROCESSING)
        assert saved.file_failure_phase is None and saved.finished_at is None
        assert saved.files == attempts[-1]
        assert saved.is_active
        assert manager.collect_files(saved) == saved
    assert attempts[0] == attempts[1]
    def recover(outcome):
        projects.reassign_runs((saved.id,), second.id)
        return outcome.return_code

    completed, result = manager.retry_postprocessing(saved, recover)
    assert result == 0 and completed.file_state == RunFileState.POSTPROCESSED
    assert completed.project_id == second.id


@pytest.mark.parametrize("change", ["none", "before", "input", "restored_input", "imported"])
def test_inspect_captured_primary_without_publishing(tmp_path, change):
    from kkrunner.runs.processing import CapturedResultUnavailable, read_captured_result, read_captured_files

    manager = RunManager(RunStore(tmp_path / "runs"))
    source, output, auxiliary, stderr = (tmp_path / name for name in ("run.inp", "run.out", "aux.dat", "run.err"))
    for path in (source, output, auxiliary, stderr):
        path.write_text("original")
    if change == "imported":
        files = FileManifest(outputs=named_outputs(stdout=FileEntry(output, version=FileVersion.capture(output)),
            concrete=True, captured_at="imported"))
        assert read_captured_files(files, lambda _: output.read_text(), primary_only=True) == "original"
        def read(input_file):
            assert input_file is None
            output.write_text("replacement")
            return "original"
        with pytest.raises(CapturedResultUnavailable, match="changed during parsing"):
            read_captured_files(files, read, primary_only=True)
        return
    files = FileManifest(input_declarations=None,
        input_path=str(source),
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
        if change == "input":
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
