"""Durable completion and retry ownership without application result readers."""

from tests._helpers import execution_configuration, configured_run

from kkrunner.files import InputFiles, OutputDeclarations
from kkrunner import FilePlan
from threading import Event
from concurrent.futures import ThreadPoolExecutor

import pytest

from ._helpers import save_snapshot, inject_native_operations

from kkrunner.files.availability import capture_result_files
from kkrunner import ProcessingPending, RunFileState
from kkrunner.execution import ExecutionStatus
from kkrunner import ExecutionOutcome, RunState, RunStore
from kkrunner.runs import FailurePhase

from kkrunner.backends import SupervisedBackend
from kkrunner.execution import ExecutionStatus
from kkrunner import ExecutionSpec
from kkrunner.runs.manager import RunManager

class _RawRunner:
    can_stop_observation = True

    def __init__(self):
        self.state = RunState.NEW
        self.result = ExecutionOutcome(return_code=0)
        self.exception = None
        self.failure_phase = None
        self.failure_message = None


    @property
    def return_code(self):
        return self.result.return_code

    def configure_detached(self, detached):
        pass

    def configure_observation(self, **observation):
        pass

    def status(self, backend_id):
        return ExecutionStatus(self.state, return_code=self.return_code)

    def submit(self, request, on_output, **options):
        self.state = RunState.FINISHED
        return "job-1", self.status("job-1"), None

    async def _observe(self, backend_id, on_output, **options):
        return self.status(backend_id), None

    async def cancel(self, backend_id):
        self.state = RunState.CANCELLED
        return self.status(backend_id)

    def close(self):
        return None, None

class _Executor:
    def __init__(self):
        self.__dict__.update(vars(execution_configuration(SupervisedBackend)))

    def acknowledge_submission(self, record):
        pass

    def acknowledge(self, record):
        pass

    def create_run(self, spec, **kwargs):
        run = configured_run(self, spec, **kwargs)
        self.runner = _RawRunner()
        self.runner.spec = spec
        inject_native_operations(run, self.runner)
        return run

def test_finished_run_is_persisted_before_callback(tmp_path):
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    finished = Event()
    run = _Executor().create_run(
        ExecutionSpec(argv=("unused",), file_plan=FilePlan(directory=str(tmp_path))), tracked=manager,
        process_result=lambda outcome: outcome,
        callback=lambda result: finished.set(),
        metadata={"example": {"task": "DOS".upper()}},
    )
    run.run()
    assert finished.is_set()
    record = store.get(run.id)
    assert record.state == RunState.FINISHED
    assert record.finished_at is not None

def test_result_processor_failure_is_postprocessing_failure(tmp_path):
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    executor = _Executor()

    def fail(_outcome):
        raise ValueError("result parsing failed")

    run = executor.create_run(
        ExecutionSpec(argv=("unused",), file_plan=FilePlan(directory=str(tmp_path))), tracked=manager,
        process_result=fail,
        metadata={"example": {"task": "DOS".upper()}},
    )
    with pytest.raises(ValueError, match="result parsing failed"):
        run.run()
    record = store.get(run.id)
    assert record.state == RunState.FINISHED
    assert record.file_state == RunFileState.FAILED
    assert record.file_failure_phase == FailurePhase.POSTPROCESSING
    assert record.file_message == "result parsing failed"
    assert record.finished_at is not None

@pytest.mark.parametrize("processor", [None, 42])
def test_retry_without_processor_preserves_failed_result(tmp_path, processor, monkeypatch):
    from kkrunner.files import FileEntry, FileManifest

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "out"
    output.write_text("result")
    record = manager.store.save(manager.new_record(
        directory=tmp_path, processing_required=True,
        files=FileManifest(outputs=OutputDeclarations(stdout=FileEntry(str(output)))),
    ))
    failed = save_snapshot(
        record,
        state=RunState.FINISHED,
        return_code=0,
        file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.POSTPROCESSING,
        file_message="original parser error",
        execution=record.execution.submitted("native"),
        files=capture_result_files(record.files),
    )
    with pytest.raises(TypeError, match="callable result processor"):
        manager.retry_postprocessing(failed, processor)
    assert manager.store.get(failed.id) == failed
    assert not manager.store.runs(active=True)
    def unexpected_loop(*args, **kwargs):
        pytest.fail("Local postprocessing retry must not start an event loop")

    monkeypatch.setattr("kkrunner.support.client_loop._client_loop", unexpected_loop)
    assert manager.retry_postprocessing(failed, lambda outcome: "parsed") == "parsed"
    completed = manager.store.get(failed.id)
    assert completed.file_state == RunFileState.POSTPROCESSED
    assert completed.file_failure_phase is None
    assert completed.file_message is None

@pytest.mark.parametrize("during_retry", ["failed", "refreshed"])
def test_retry_does_not_overwrite_concurrent_record_update(tmp_path, during_retry):
    from kkrunner.files import FileEntry, FileManifest

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "run.out"
    output.write_text("saved data")
    record = manager.store.save(manager.new_record(
        directory=tmp_path,
        files=FileManifest(outputs=OutputDeclarations(stdout=FileEntry(local_path=str(output)))),
        metadata={"example": {"task": "DOS".upper()}},
        processing_required=True,
    ))
    record = save_snapshot(
        record, state=RunState.RUNNING, execution=record.execution.submitted("existing-backend")
    )
    failed = save_snapshot(
        record,
        state=RunState.FINISHED,
        return_code=0,
        file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.POSTPROCESSING,
        files=capture_result_files(record.files),
    )

    def concurrent_change(outcome):
        current = manager.store.get(failed.id)
        if during_retry == "refreshed":
            current.update_native(ExecutionStatus(RunState.FAILED, return_code=7))
        else:
            with pytest.raises(RuntimeError, match="live client"):
                manager.mark_failed(current)
        return outcome

    # A competing observer cannot replace the processing owner's state,
    # even if it attempts to publish a terminal result mid-callback.
    manager.retry_postprocessing(failed.id, concurrent_change)
    latest = manager.store.get(failed.id)
    assert latest.state == RunState.FINISHED
    assert latest.message is None

def test_retry_exception_does_not_overwrite_concurrent_completion(tmp_path):
    from kkrunner.files import FileEntry, FileManifest

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "run.out"
    output.write_text("saved data")
    record = manager.store.save(manager.new_record(
        directory=tmp_path,
        files=FileManifest(outputs=OutputDeclarations(stdout=FileEntry(local_path=str(output)))),
        metadata={"example": {"task": "DOS".upper()}},
        processing_required=True,
    ))
    record = save_snapshot(
        record, state=RunState.RUNNING, execution=record.execution.submitted("existing-backend")
    )
    failed = save_snapshot(
        record,
        state=RunState.FINISHED,
        return_code=0,
        file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.POSTPROCESSING,
        files=capture_result_files(record.files),
    )

    def interrupted(outcome):
        with pytest.raises(RuntimeError, match="Another client owns postprocessing"):
            manager.retry_postprocessing(failed.id, lambda _: "competing result")
        raise ValueError("parser error")

    with pytest.raises(ValueError, match="parser error"):
        manager.retry_postprocessing(failed.id, interrupted)
    current = manager.store.get(failed.id)
    assert current.state == RunState.FINISHED
    assert current.file_state == RunFileState.FAILED
    assert current.file_failure_phase == FailurePhase.POSTPROCESSING
    assert current.file_message == "parser error"

@pytest.mark.parametrize("input_change", ("overwritten", "missing"))
def test_postprocessing_retry_accepts_unchanged_output_with_stale_input(tmp_path, input_change):
    """Captured output remains retryable when the original input is stale."""
    from kkrunner.files import FileEntry, FileManifest, FileState, FileVersion

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "result.out"
    source = tmp_path / "original.inp"
    output.write_bytes(b"captured result")
    source.write_bytes(b"original input")
    record = manager.store.save(manager.new_record(
        directory=tmp_path,
        files=FileManifest(
            inputs=InputFiles((FileEntry(local_path=str(source), version=FileVersion.capture(source)),)),
            outputs=OutputDeclarations(stdout=FileEntry(local_path=str(output))),
        ),
        metadata={"example": {"task": "DOS".upper()}},
        processing_required=True,
    ))
    prepared = save_snapshot(
        record, state=RunState.RUNNING, execution=record.execution.submitted("existing-backend")
    )
    if input_change == "missing":
        source.unlink()
    else:
        source.write_bytes(b"changed input")
    failed = save_snapshot(
        prepared,
        state=RunState.FINISHED,
        return_code=0,
        file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.POSTPROCESSING,
        files=capture_result_files(prepared.files),
    )
    assert failed.files.outputs.versions_by_path()
    assert failed.files.inputs.versions == record.files.inputs.versions
    assert all(item.state() is FileState.CURRENT for item in failed.files.outputs.versions_by_path().values())
    assert any(item.state() is not FileState.CURRENT for item in failed.files.inputs.versions)
    seen = []

    def parse(outcome):
        seen.append(outcome)
        return output.read_bytes()

    assert manager.retry_postprocessing(failed.id, parse) == b"captured result"
    assert len(seen) == 1
    assert seen[0].input_file is None
    assert seen[0].output_file == str(output)
    current = manager.store.get(failed.id)
    assert current.state is RunState.FINISHED
    assert current.files == failed.files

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
    manifest = FileManifest(outputs=OutputDeclarations(stdout=FileEntry(str(output))))
    record = manager.store.save(manager.new_record(directory=tmp_path, files=manifest, processing_required=True))
    failed = save_snapshot(
        record,
        state=RunState.FINISHED,
        return_code=0,
        file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.POSTPROCESSING,
        execution=record.execution.submitted("original"),
        files=capture_result_files(record.files),
    )

    validating, release = Event(), Event()
    original_state = FileVersion.state

    def state(version):
        if str(version.path) == str(output) and not release.is_set():
            validating.set()
            assert release.wait(5)
        return original_state(version)

    monkeypatch.setattr(FileVersion, "state", state)

    def reserve_other():
        unrelated = other.new_record(directory=tmp_path, files=FileManifest(
            outputs=OutputDeclarations(stdout=FileEntry(str(tmp_path / "unrelated.out"))),
        ))
        assert other.reserve(unrelated).state == RunState.SUBMITTING
        competing = other.new_record(directory=tmp_path, files=manifest)
        with pytest.raises(DuplicateSubmissionError):
            other.reserve(competing)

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
        outputs=OutputDeclarations((
            FileEntry(output, "/work/part-one.dat", "available"),
        )),
        mapping=FileMapping(original_root, "/work", shared_filesystem=shared),

    )
    record = manager.store.save(manager.new_record(
        directory=original_root, remote_directory="/work", target=target,
        processing_required=True, files=manifest,
    ))
    failed = save_snapshot(
        record,
        state=RunState.FINISHED,
        return_code=0,
        file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.POSTPROCESSING,
        files=capture_result_files(record.files),
    )
    assert tuple(failed.files.outputs.versions_by_path().values())[0].path == output

    # A new producer using the original remote workspace but a different
    # local workspace can coexist unless that workspace is shared storage.
    other_root = tmp_path / "new"
    remote_writer = peer.new_record(
        directory=other_root, remote_directory="/work", target=target,
        files=FileManifest(
            outputs=OutputDeclarations((FileEntry(other_root / output.name, "/work/part-one.dat"),)),
            mapping=FileMapping(other_root, "/work", shared_filesystem=shared),
        ),
    )
    if not shared:
        peer.reserve(remote_writer)

    def process(outcome):
        current = manager.store.get(failed.id)
        assert current.file_state == RunFileState.POSTPROCESSING
        assert FileReference("/work/part-one.dat") in referenced_paths(current)
        reader = peer.new_record(directory=original_root, files=FileManifest(
            inputs=(FileEntry(output),),
        ))
        peer.reserve(reader)
        writer = peer.new_record(directory=original_root, files=FileManifest(
            outputs=OutputDeclarations((FileEntry(output),)),
        ))
        with pytest.raises(DuplicateSubmissionError):
            peer.reserve(writer)
        if shared:
            with pytest.raises(DuplicateSubmissionError):
                peer.reserve(remote_writer)
        # A local wildcard declaration no longer reserves files that were
        # never collected for this run.
        peer.reserve(peer.new_record(directory=original_root, files=FileManifest(
            outputs=OutputDeclarations((FileEntry(original_root / "part-later.dat"),)),
        )))
        return output.read_text()

    assert manager.retry_postprocessing(failed, process) == "answer"
    assert manager.store.get(failed.id).file_state == RunFileState.POSTPROCESSED

def test_owned_processing_uses_collected_manifest_and_preserves_project_reassignment(tmp_path, monkeypatch):
    from kkrunner.files import FileEntry, FileManifest

    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    output = tmp_path / "out"
    output.write_text("result")
    record = store.save(manager.new_record(
        directory=tmp_path, processing_required=True,
        files=FileManifest(outputs=OutputDeclarations(stdout=FileEntry(str(output)))),
    ))
    ready = save_snapshot(
        record, state=RunState.FINISHED, return_code=0,
        file_state=RunFileState.READY, files=capture_result_files(record.files),
    )
    from kkrunner.runs import manager as manager_module
    verify = manager_module.verify_processing_files
    get = store.get
    reads = []

    def read(run_id):
        reads.append(run_id)
        return get(run_id)

    def verify_and_reassign(current):
        assert current.files == ready.files
        # Project assignment can change independently of file ownership.
        store.reassign_project(current.id, "new-project", expected_project_id=None)
        verify(current)

    def process(outcome):
        claimed = get(ready.id)
        assert claimed.file_state == RunFileState.POSTPROCESSING
        assert claimed.files == ready.files
        assert claimed.project_id == "new-project"
        assert outcome.files == claimed.files
        assert outcome.output_file == str(output)
        return output.read_text()

    monkeypatch.setattr(manager_module, "verify_processing_files", verify_and_reassign)
    monkeypatch.setattr(store, "get", read)
    assert manager.retry_postprocessing(ready, process) == "result"
    assert reads == [ready.id]
    completed = get(ready.id)
    assert completed.file_state == RunFileState.POSTPROCESSED
    assert completed.project_id == "new-project"


@pytest.mark.parametrize("error_type", [ValueError, ProcessingPending])
def test_claimed_processor_exception_has_same_completion_on_live_run_and_retry(tmp_path, error_type):
    from kkrunner.backends import DirectBackend

    manager = RunManager(RunStore(tmp_path / "runs"))
    error = error_type("processor failed after claim")
    attempts = []

    def fail(outcome):
        current = manager.store.get(run.id)
        assert current.file_state == RunFileState.POSTPROCESSING
        assert current.files.outputs.captured_at is not None
        attempts.append(current.files)
        raise error

    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path)),
        tracked=manager, process_result=fail,
    )
    for attempt in (run.run, lambda: manager.retry_postprocessing(run.id, fail)):
        with pytest.raises(error_type) as caught:
            attempt()
        assert caught.value is error
        saved = manager.store.get(run.id)
        assert saved.state == RunState.FINISHED
        assert saved.file_state == RunFileState.FAILED
        assert saved.file_failure_phase == FailurePhase.POSTPROCESSING
        assert saved.file_message == str(error)
        assert saved.finished_at is not None
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert manager.retry_postprocessing(run.id, lambda outcome: None) is None
    assert manager.store.get(run.id).file_state == RunFileState.POSTPROCESSED


@pytest.mark.parametrize("file_state", [RunFileState.READY, RunFileState.POSTPROCESSING])
def test_owned_processing_retry_needs_no_async_runtime(tmp_path, monkeypatch, file_state):
    from kkrunner.files import FileEntry, FileManifest

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "out"
    output.write_text("result")
    record = manager.store.save(manager.new_record(
        directory=tmp_path, processing_required=True,
        files=FileManifest(outputs=OutputDeclarations(stdout=FileEntry(str(output)))),
    ))
    ready = save_snapshot(
        record, state=RunState.FINISHED, return_code=0, file_state=file_state,
        files=capture_result_files(record.files),
    )

    def forbid(*args, **kwargs):
        pytest.fail("A locally reserved processing retry requires no event loop")

    monkeypatch.setattr("kkrunner.support.client_loop._client_loop", forbid)
    assert manager.retry_postprocessing(ready, lambda outcome: output.read_text()) == "result"
    assert manager.store.get(ready.id).file_state == RunFileState.POSTPROCESSED


@pytest.mark.parametrize("committed", [False, True])
def test_interrupted_retry_claim_restores_failed_processing(tmp_path, monkeypatch, committed):
    from kkrunner.files import FileEntry, FileManifest

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "out"
    output.write_text("result")
    record = manager.store.save(manager.new_record(
        directory=tmp_path, processing_required=True,
        files=FileManifest(outputs=OutputDeclarations(stdout=FileEntry(str(output)))),
    ))
    failed = save_snapshot(
        record, state=RunState.FINISHED, return_code=0,
        file_state=RunFileState.FAILED, file_failure_phase=FailurePhase.POSTPROCESSING,
        file_message="original error", files=capture_result_files(record.files),
    )
    dispatch = manager._reactivate_file_reservation
    decode = manager.store._decode
    rollback_reads = []

    def counted(path):
        rollback_reads.append(path)
        return decode(path)

    def interrupt(*args, **kwargs):
        if committed:
            claimed = dispatch(*args, **kwargs)
            assert claimed.file_state == RunFileState.POSTPROCESSING
        # Count only reads after the interrupted claim, not initial acquisition.
        monkeypatch.setattr(manager.store, "_decode", counted)
        raise KeyboardInterrupt

    monkeypatch.setattr(manager, "_reactivate_file_reservation", interrupt)
    with pytest.raises(KeyboardInterrupt):
        manager.retry_postprocessing(failed, lambda _: pytest.fail("processor started"))
    assert len(rollback_reads) == 1
    restored = manager.store.get(failed.id)
    if not committed:
        assert restored == failed
    assert restored.file_state == failed.file_state
    assert restored.file_failure_phase == failed.file_failure_phase
    assert restored.file_message == failed.file_message
    assert restored.finished_at == failed.finished_at
    assert not restored.is_active
