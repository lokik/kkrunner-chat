from kkrunner.files import FileManifest
from kkrunner.files import FileMapping
from kkrunner.runs.records import RunRecord
from tests._helpers import execution_configuration, configured_run

from kkrunner import FilePlan
from ._helpers import use_test_native

from subprocess import CalledProcessError
from threading import Event
from tests._helpers import live_cancel, inject_native_operations

import pytest

from ._helpers import save_snapshot

from kkrunner.files.availability import capture_result_files
from kkrunner import RunFileState
from kkrunner.runs import DuplicateSubmissionError, FailurePhase
from kkrunner.execution import ExecutionStatus
from kkrunner import RunState, RunStore
from kkrunner.backends import SupervisedBackend

from kkrunner import ExecutionSpec
from kkrunner.runs.manager import RunManager

class _RawRunner:

    def __init__(self, on_submit=None):
        self.on_submit = on_submit
        self.state = RunState.NEW
        self.return_code = None
        self.exception = None

        self.failure_phase = None
        self.failure_message = None
        self._done = Event()

    def status(self, backend_id):
        return ExecutionStatus(self.state, return_code=self.return_code,
                         failure_phase=self.failure_phase, message=self.failure_message)

    def submit(self, record, request, **options):
        if self.on_submit:
            self.on_submit()
        self.state = RunState.QUEUED
        return "native-1", self.status("native-1"), None

    async def _observe(self, record, **options):
        assert self._done.is_set(), "The test must complete the native job before waiting"
        return self.status(record.execution.backend_id), None, None

    def close(self):
        return None, None

    def finish(self, return_code=0):
        self.return_code = return_code
        if return_code == 0:
            self.state = RunState.FINISHED
            self.failure_phase = None
            self.failure_message = None
        else:
            self.state = RunState.FAILED
            self.failure_phase = FailurePhase.EXECUTION
            self.failure_message = f"process exited with {return_code}"
        self._done.set()

    @live_cancel
    async def cancel(self, record):
        self.state = RunState.CANCELLED
        self._done.set()
        return self.status(record.execution.backend_id)

class _Executor:
    def __init__(self):
        self.__dict__.update(vars(execution_configuration(SupervisedBackend)))
        self.runners = []
        self.status_calls = []
        self.on_submit = None

    def create_run(self, spec, **kwargs):
        run = configured_run(self, spec, **kwargs)
        runner = _RawRunner(on_submit=self.on_submit)
        runner.spec = spec
        self.runners.append(runner)
        inject_native_operations(run, runner)
        return run

    def acknowledge_submission(self, execution):
        pass

    def acknowledge(self, record):
        pass

    def status(self, *runs):
        self.status_calls.append(runs)
        return tuple(ExecutionStatus(RunState.RUNNING) for run in runs)

def _spec(tmp_path, *, dataset="case"):
    return ExecutionSpec(
        argv=("test-executable",),
        file_plan=FilePlan(directory=str(tmp_path), input_file=None, output_file=str(tmp_path / f"{dataset}.out")),
    )

def _manager(tmp_path):
    return RunManager(RunStore(tmp_path / "runs"))

def test_submit_persists_submitting_before_backend_call(tmp_path):
    manager = _manager(tmp_path)
    executor = _Executor()
    run = executor.create_run(
        _spec(tmp_path), tracked=manager,
        process_result=lambda outcome: outcome,
        metadata={"test": {"task": "ARPES", "dataset": "case"}},
    )
    seen = []
    executor.on_submit = lambda: seen.append(manager.store.get(run.id).state)
    executor.runners[0].on_submit = executor.on_submit
    run.submit()
    assert seen == [RunState.SUBMITTING]
    stored = manager.store.get(run.id)
    assert stored.state == RunState.QUEUED
    assert stored.finished_at is None
    assert stored.execution.backend_id == run.backend_id == "native-1"
    assert stored.metadata["test"]["task"] == "ARPES"
    assert stored.metadata["test"]["dataset"] == "case"

@pytest.mark.parametrize("return_code, expected_state, expected_phase", [
    pytest.param(0, RunState.FINISHED, None, id="postprocess-success"),
    pytest.param(7, RunState.FAILED, FailurePhase.EXECUTION, id="postprocess-failure"),
    pytest.param(None, RunState.CANCELLED, None, id="skip-postprocess-cancelled"),
])
def test_completion_collects_native_outcomes_and_processes_only_non_cancelled(
    tmp_path, return_code, expected_state, expected_phase,
):
    manager = _manager(tmp_path)
    executor = _Executor()
    processed = []
    run = executor.create_run(
        _spec(tmp_path), tracked=manager,
        process_result=lambda outcome: processed.append(outcome) or outcome,
        metadata={"test": {"task": "DOS"}},
    )
    run.submit()
    (tmp_path / "case.out").write_text("result")
    if expected_state == RunState.CANCELLED:
        run.cancel()
    else:
        executor.runners[0].finish(return_code)
    result = run.wait()
    assert result.return_code == return_code
    assert result.state == expected_state
    stored = manager.store.get(run.id)
    assert stored.state == expected_state
    assert stored.failure_phase == expected_phase
    assert stored.return_code == return_code
    assert stored.processing_required
    assert stored.finished_at is not None
    assert stored.files.outputs.captured_at is not None
    if expected_state == RunState.CANCELLED:
        assert processed == []
        assert stored.file_state == RunFileState.DONE
    else:
        assert processed == [result]
        assert stored.file_state == RunFileState.POSTPROCESSED


@pytest.mark.parametrize("file_state", [
    RunFileState.READY, RunFileState.POSTPROCESSING, RunFileState.FAILED,
])
def test_cancelled_history_rejects_processing_retry(tmp_path, file_state):
    from dataclasses import replace
    from kkrunner.runs.processing import collection_fields

    manager = _manager(tmp_path)
    record = RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True)
    record = manager.store.save(replace(
        record, state=RunState.CANCELLED, file_state=file_state,
        files=capture_result_files(record.files),
        file_failure_phase=(FailurePhase.POSTPROCESSING
                            if file_state == RunFileState.FAILED else None),
    ))
    if file_state == RunFileState.READY:
        assert collection_fields(record)["file_state"] == RunFileState.DONE
    processed = []
    with pytest.raises(ValueError, match="Cancelled calculations"):
        manager.retry_postprocessing(record, processed.append)
    assert processed == []
    assert manager.store.get(record.id) == record


@pytest.mark.parametrize("valid", [True, False])
def test_refresh_batches_status_queries(tmp_path, monkeypatch, valid):
    from kkrunner.targets import LocalTarget

    manager = _manager(tmp_path)
    records = []
    for identity in ("first", "second", "first"):
        record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path))
        records.append(save_snapshot(
            record, state=RunState.QUEUED, execution=record.execution.submitted(identity),
        ))
    calls = []

    def invoke(target, operation, identities):
        assert operation.method == "status"
        calls.append(tuple(identities))
        return [{"state": "running"}] * (2 if valid else 1)

    monkeypatch.setattr(LocalTarget, "call", invoke)
    requested = (*records, records[0])
    if valid:
        refreshed = manager.refresh(requested)
        assert [record.state for record in refreshed] == [RunState.RUNNING] * 4
        assert [record.key for record in refreshed] == [record.key for record in requested]
        assert refreshed[0] is refreshed[3]
    else:
        with pytest.raises(ValueError, match="cardinality mismatch"):
            manager.refresh(requested)
        assert tuple(manager.store.get(record.id) for record in records) == tuple(records)
    assert calls == [("first", "second")]


def test_duplicate_submission_is_blocked_by_persisted_namespace(tmp_path):
    manager = _manager(tmp_path)
    executor = _Executor()
    first = executor.create_run(
        _spec(tmp_path), tracked=manager,
        process_result=lambda outcome: outcome,
        metadata={"test": {"task": "DOS", "dataset": "case"}},
    )
    first.submit()
    second = executor.create_run(
        _spec(tmp_path), tracked=manager,
        process_result=lambda outcome: outcome,
        metadata={"test": {"task": "DOS", "dataset": "case"}},
    )
    with pytest.raises(DuplicateSubmissionError):
        second.submit()

@pytest.mark.parametrize("error", [OSError("unreachable"), CalledProcessError(255, ["ssh"])])
def test_refresh_preserves_successful_statuses_when_one_query_fails(tmp_path, monkeypatch, error):
    manager = _manager(tmp_path)
    from kkrunner.backends.config import BackendConfig

    client = execution_configuration("psij")
    records, queries = [], []
    call = type(client.target).call

    def counted_call(target, operation, *args, **kwargs):
        if operation.method == "status":
            queries.append(args[0])
        return call(target, operation, *args, **kwargs)

    monkeypatch.setattr(type(client.target), "call", counted_call)
    for identity, executor in (("first", "pbs"), ("unreachable", "slurm"), ("last", "pbs")):
        record = manager.store.save(RunRecord.new(store=manager.store,
            directory=tmp_path / identity, target=client.target,
            backend=BackendConfig("psij", {"executor_name": executor}),
        ))
        records.append(save_snapshot(
            record, state=RunState.QUEUED, execution=record.execution.submitted(identity),
        ))

    def observe(identity):
        if identity == "unreachable":
            raise error
        return {"state": "running" if identity == "first" else "finished",
                "return_code": None if identity == "first" else 0}

    from kkrunner.backends.implementations.psij import backend as operations
    monkeypatch.setattr(operations, "_status_for_identity", observe)
    refreshed = manager.refresh(records)
    assert [record.state for record in refreshed] == [
        RunState.RUNNING, RunState.UNKNOWN, RunState.FINISHED,
    ]
    assert "Cannot query execution status" in refreshed[1].message
    assert refreshed[2].return_code == 0
    assert queries == [["first", "unreachable", "last"]]

@pytest.mark.parametrize("unsupported", [False, True])
@pytest.mark.parametrize("newer", [None, RunState.RUNNING, RunState.FINISHED])
def test_failed_status_query_preserves_newer_facts_and_settles_confirmed_files(
    tmp_path, monkeypatch, unsupported, newer,
):
    from kkrunner.backends.contracts import UnsupportedCapability

    manager = _manager(tmp_path)
    client = execution_configuration(SupervisedBackend)
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, target=client.target, backend=client.backend,
    ))
    record = record.update_native(ExecutionStatus(RunState.QUEUED), backend_id="native")
    calls = []

    def invoke(self, operation, identity):
        calls.append(operation.method)
        if operation.method == "acknowledge":
            assert newer == RunState.FINISHED
            assert identity == "native"
            saved = manager.store.get(record.id)
            assert saved.file_state == RunFileState.DONE
            owner = manager.store.observation_lock(saved)
            assert owner.acquire(blocking=False)
            owner.release()
            return True
        assert operation.method == "status"
        assert identity == ["native"]
        if newer is not None:
            record.update_native(ExecutionStatus(
                newer, return_code=0 if newer == RunState.FINISHED else None,
            ))
        if unsupported:
            raise UnsupportedCapability("No independent status query")
        raise OSError("connection lost")

    monkeypatch.setattr(type(client.target), "call", invoke)
    (refreshed,) = manager.refresh((record,))
    assert refreshed == manager.store.get(record.id)
    assert refreshed.state == (newer or RunState.UNKNOWN)
    if newer is None:
        assert ("No independent status query" if unsupported else "connection lost") in refreshed.message
    else:
        assert refreshed.message is None
    if newer == RunState.FINISHED:
        assert refreshed.return_code == 0
        assert refreshed.file_state == RunFileState.DONE
        assert refreshed.files.outputs.captured_at is not None
        assert calls == ["status", "acknowledge"]
    else:
        assert calls == ["status"]


def test_refresh_reclassifies_saved_new_snapshot(tmp_path, monkeypatch):
    manager = _manager(tmp_path)
    executor = _Executor()
    use_test_native(monkeypatch, executor)
    stale = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, target=executor.target, backend=executor.backend,
    ))
    current = stale.update_native(ExecutionStatus(RunState.QUEUED), backend_id="native")
    refreshed, = manager.refresh((stale,))
    assert refreshed.state == RunState.RUNNING
    assert executor.status_calls == [(current.execution,)]


def test_refresh_observes_job_submitted_after_preprocessing_snapshot(tmp_path, monkeypatch):
    manager = _manager(tmp_path)
    executor = _Executor()
    use_test_native(monkeypatch, executor)
    record = RunRecord.new(store=manager.store,
        directory=tmp_path, target=executor.target, backend=executor.backend,
    )
    stale = manager.reserve(record)
    with manager.store.observation_lock(stale):
        submitting = stale.begin_submission()
    queued = submitting.update_native(ExecutionStatus(RunState.QUEUED), backend_id="native")

    refreshed, = manager.refresh((stale,))
    assert refreshed.state == RunState.RUNNING
    assert executor.status_calls == [(queued.execution,)]

@pytest.mark.parametrize("busy", [False, True])
def test_refresh_uses_backend_identity_assigned_after_snapshot(tmp_path, monkeypatch, busy):
    manager = _manager(tmp_path)
    executor = _Executor()
    use_test_native(monkeypatch, executor)
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, target=executor.target, backend=executor.backend,
    ))
    stale = save_snapshot(record, state=RunState.SUBMITTING)
    current = save_snapshot(stale, state=RunState.QUEUED,
                                 execution=stale.execution.submitted("native"))
    other = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path / "other", target=executor.target, backend=executor.backend,
    ))
    other = save_snapshot(other, state=RunState.QUEUED, execution=other.execution.submitted("other"))
    reads = []
    get = manager.store.get

    def read(run_id):
        reads.append(run_id)
        return get(run_id)

    monkeypatch.setattr(manager.store, "get", read)
    owner = manager.store.observation_lock(stale)
    if busy:
        assert owner.acquire(blocking=False)
    try:
        refreshed = manager.refresh((stale, other))
        assert [item.state for item in refreshed] == [RunState.RUNNING, RunState.RUNNING]
        assert executor.status_calls == [(current.execution, other.execution)]
        assert reads == [stale.id]
    finally:
        if busy:
            owner.release()
    assert owner.acquire(blocking=False)
    owner.release()

@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("source", ["history", "processing", "completed"])
def test_refresh_reads_processing_records_only_once(tmp_path, monkeypatch, memory, source):
    from dataclasses import replace
    from kkrunner import MemoryRunStore

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True)
    ready = store.save(replace(
        record, state=RunState.FINISHED, return_code=0,
        file_state=RunFileState.READY,
        files=capture_result_files(record.files),
    ))
    completed = ready.update_files(file_state=RunFileState.FAILED,
                                   file_failure_phase=FailurePhase.POSTPROCESSING)
    current = completed.update_files(file_state=RunFileState.POSTPROCESSING)
    get = store.get
    reads = []

    def read(run_id):
        reads.append(run_id)
        return get(run_id)

    monkeypatch.setattr(store, "get", read)
    if source == "history":
        assert manager.refresh() == (current,)
        assert reads == []
    else:
        snapshot = ready if source == "processing" else completed
        refreshed = manager.refresh((snapshot, snapshot))
        assert refreshed == (current, current)
        assert refreshed[0] is refreshed[1]
        assert reads == [record.id]


def test_refresh_uses_assigned_identity_without_preliminary_store_read(tmp_path, monkeypatch):
    manager = _manager(tmp_path)
    executor = _Executor()
    use_test_native(monkeypatch, executor)
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, target=executor.target, backend=executor.backend,
        processing_required=True,
    ))
    stale = save_snapshot(record, state=RunState.RUNNING,
                               execution=record.execution.submitted("native"))
    current = save_snapshot(
        stale,
        state=RunState.FINISHED,
        file_state=RunFileState.POSTPROCESSING,
        return_code=0,
        files=capture_result_files(stale.files),
    )
    status = executor.status
    get = manager.store.get
    reads = []

    def read(run_id):
        reads.append(run_id)
        return get(run_id)

    def query(*attachments):
        assert not reads
        return status(*attachments)

    monkeypatch.setattr(manager.store, "get", read)
    monkeypatch.setattr(executor, "status", query)
    assert manager.refresh((stale,)) == (current,)
    assert executor.status_calls == [(stale.execution,)]


@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("busy", [False, True])
def test_refresh_without_native_identity_resolves_collection_history_once(tmp_path, monkeypatch, memory, busy):
    from kkrunner import MemoryRunStore
    from kkrunner.execution import FailurePhase

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    stale = record.update_native(ExecutionStatus(RunState.FAILED, failure_phase=FailurePhase.LAUNCH))
    assert stale.execution.backend_id is None
    assert stale.file_state == RunFileState.DISCOVERING
    current = stale if busy else stale.update_files(file_state=RunFileState.DONE)
    get = store.get
    reads = []

    def read(run_id):
        reads.append(run_id)
        return get(run_id)

    monkeypatch.setattr(store, "get", read)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", lambda *_: pytest.fail("No native status query"))
    owner = store.observation_lock(stale)
    if busy:
        assert owner.acquire(blocking=False)
    try:
        assert manager.refresh((stale,)) == (current,)
        assert reads == [stale.id]
    finally:
        if busy:
            owner.release()
    assert owner.acquire(blocking=False)
    owner.release()


@pytest.mark.parametrize("memory", [False, True])
def test_refresh_does_not_merge_distinct_incarnations_of_same_id(tmp_path, monkeypatch, memory):
    from dataclasses import replace
    from kkrunner import MemoryRunStore

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    stale = replace(record, created_at=record.created_at[:10] + "T00:00:00+00:00")
    with monkeypatch.context() as patch:
        patch.setattr(store, "get", lambda *_: pytest.fail("Validate identities before reading"))
        patch.setattr("kkrunner.client.backend_execution.status_executions", lambda *_: pytest.fail("No backend query"))
        with pytest.raises(ValueError, match="different persistent identity"):
            manager.refresh((stale, record))
    assert store.get(record.id) == record


@pytest.mark.parametrize("memory", [False, True])
def test_sync_refresh_without_pending_work_never_enters_client_loop(tmp_path, monkeypatch, memory):
    from threading import get_ident
    from kkrunner import MemoryRunStore

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    caller = get_ident()
    scans = []
    runs = store.runs

    def scan(**kwargs):
        assert get_ident() == caller
        scans.append(kwargs)
        return runs(**kwargs)

    monkeypatch.setattr(store, "runs", scan)
    monkeypatch.setattr("kkrunner.support.client_loop._client_loop",
                        lambda *a, **k: pytest.fail("No pending work needs the client loop"))
    assert manager.refresh() == ()
    record = store.save(RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True))
    current = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                            file_state=RunFileState.READY, files=capture_result_files(record.files))
    assert manager.refresh() == (current,)
    assert scans == [{"active": True}, {"active": True}]
    get = store.get
    reads = []

    def read(run_id):
        assert get_ident() == caller
        reads.append(run_id)
        return get(run_id)

    monkeypatch.setattr(store, "get", read)
    assert manager.refresh((current, current)) == (current, current)
    assert reads == [record.id]


@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("owned", [False, True])
def test_refresh_preprocessing_only_needs_no_client_loop(tmp_path, monkeypatch, memory, owned):
    from threading import get_ident
    from kkrunner import MemoryRunStore
    from kkrunner.execution import FailurePhase

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = manager.reserve(RunRecord.new(store=manager.store, directory=tmp_path))
    caller = get_ident()
    get = store.get
    reads = []

    def read(run_id):
        assert get_ident() == caller
        reads.append(run_id)
        return get(run_id)

    monkeypatch.setattr(store, "get", read)
    monkeypatch.setattr("kkrunner.support.client_loop._client_loop",
                        lambda *a, **k: pytest.fail("Local preprocessing needs no client loop"))
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", lambda *_: pytest.fail("No native operation"))
    owner = store.observation_lock(record)
    if owned:
        assert owner.acquire(blocking=False)
    try:
        first, second = manager.refresh((record, record))
        assert first is second
        assert first == get(record.id)
        assert reads == [record.id]
        if owned:
            assert first == record
        else:
            assert first.file_state == RunFileState.FAILED
            assert first.file_failure_phase == FailurePhase.PREPROCESSING
    finally:
        if owned:
            owner.release()
    assert owner.acquire(blocking=False)
    owner.release()


@pytest.mark.parametrize("remote", [False, True])
def test_running_refresh_queries_and_commits_on_caller_thread(tmp_path, monkeypatch, remote):
    from threading import get_ident
    from kkrunner import MemoryRunStore
    from kkrunner.targets import SshTarget, LocalTarget

    target = SshTarget("cluster") if remote else LocalTarget()
    manager = RunManager(MemoryRunStore())
    client = execution_configuration(SupervisedBackend, target=target)
    use_test_native(monkeypatch, client)
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, target=target, backend=client.backend,
        remote_directory="/work" if remote else None,
        files=FileManifest(mapping=FileMapping(tmp_path, "/work") if remote else None),
    ))
    record = save_snapshot(record, state=RunState.QUEUED,
                           execution=record.execution.submitted("native"))
    caller = get_ident()
    queries = []
    writes = []
    update = manager.store.update

    def query(self, operation, identities):
        assert get_ident() == caller
        assert operation.method == "status"
        queries.append(identities)
        return [{"state": "running"}]

    def publish(*args, **kwargs):
        assert get_ident() == caller
        writes.append(True)
        return update(*args, **kwargs)

    monkeypatch.setattr(type(target), "call", query)
    monkeypatch.setattr(manager.store, "update", publish)
    monkeypatch.setattr("kkrunner.support.client_loop._client_loop",
                        lambda *a, **k: pytest.fail("Running refresh needs no collection loop"))
    first, second = manager.refresh((record, record))
    assert first is second
    assert first.state == RunState.RUNNING
    assert queries == [["native"]]
    assert writes


@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("unavailable", ["backend", "target"])
@pytest.mark.parametrize("terminal", [False, True])
def test_refresh_resolves_unavailable_native_configuration(
    tmp_path, monkeypatch, memory, unavailable, terminal,
):
    from kkrunner import MemoryRunStore
    from kkrunner.backends import BackendConfig
    from kkrunner.targets import LocalTarget, target_from_dict

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    backend = BackendConfig("retired-backend" if unavailable == "backend" else "direct")
    target = (target_from_dict({"kind": "retired-transport", "host": "cluster"})
              if unavailable == "target" else LocalTarget())
    record = store.save(RunRecord.new(store=manager.store, directory=tmp_path, target=target, backend=backend))
    stale = record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="native")
    stale = stale.update_files(file_state=RunFileState.WAITING)
    status = (ExecutionStatus(RunState.FINISHED, return_code=0, output_pending=True)
              if terminal else ExecutionStatus(RunState.UNKNOWN, message="last saved observation"))
    current = stale.update_native(status)
    assert not stale.execution.available
    assert stale.execution.backend_id == "native"
    assert current != stale
    get = store.get
    reads = []

    def read(run_id):
        reads.append(run_id)
        return get(run_id)

    monkeypatch.setattr(store, "get", read)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", lambda *_: pytest.fail("No native client is available"))
    assert manager.refresh((stale, stale)) == (current, current)
    assert reads == [stale.id]


@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("phase", [RunFileState.READY, RunFileState.POSTPROCESSING])
@pytest.mark.parametrize("operation", ["refresh", "refresh_confirmed", "collect"])
def test_settles_cancelled_processing_only_after_owner_releases(
    tmp_path, monkeypatch, memory, phase, operation,
):
    from kkrunner import MemoryRunStore

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = store.save(RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True))
    ready = save_snapshot(
        record, state=RunState.FINISHED, file_state=phase,
        files=capture_result_files(record.files),
    )
    cancelled = ready.update_native(ExecutionStatus(RunState.CANCELLED))
    assert cancelled.file_state == phase
    assert cancelled.is_active

    def unexpected(*args, **kwargs):
        pytest.fail("Settling captured cancelled files requires no backend, collection or processor")

    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", unexpected)
    monkeypatch.setattr("kkrunner.client.file_session.validate_collection", unexpected)
    monkeypatch.setattr("kkrunner.runs.processing.verify_processing_files", unexpected)
    monkeypatch.setattr("kkrunner.runs.files.acknowledge_receipts", unexpected)

    def settle():
        if operation == "collect":
            return manager.collect_files(cancelled)
        if operation == "refresh":
            return manager.refresh((ready,))[0]
        # An already confirmed pending completion is resolved in the
        # ownership scope, not also by the preliminary refresh pass.
        reads = []
        get = store.get

        def read(run_id):
            reads.append(run_id)
            return get(run_id)

        with monkeypatch.context() as patch:
            patch.setattr(store, "get", read)
            settled, duplicate = manager.refresh((cancelled, cancelled))
        assert settled is duplicate
        assert reads == [record.id]
        return settled

    owner = store.observation_lock(cancelled)
    assert owner.acquire(blocking=False)
    try:
        if operation.startswith("refresh"):
            assert settle() == cancelled
        else:
            with pytest.raises(RuntimeError, match="live client"):
                settle()
        assert store.get(record.id) == cancelled
    finally:
        owner.release()

    settled = settle()
    assert settled.state == RunState.CANCELLED
    assert settled.file_state == RunFileState.DONE
    assert settled.files == ready.files
    assert settled.finished_at is not None
    assert not settled.is_active
    assert store.get(record.id) == settled
    assert manager.refresh((cancelled,)) == (settled,)
    assert manager.refresh() == ()


@pytest.mark.parametrize("phase", [RunFileState.READY, RunFileState.POSTPROCESSING])
def test_refresh_settles_cancellation_observed_after_concurrent_capture(tmp_path, monkeypatch, phase):
    manager = _manager(tmp_path)
    client = _Executor()
    use_test_native(monkeypatch, client)
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, target=client.target, backend=client.backend,
        processing_required=True,
    ))
    stale = record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="native")
    stale = stale.update_files(file_state=RunFileState.WAITING)
    captured = capture_result_files(stale.files)
    calls = []

    def status(*executions):
        assert executions == (stale.execution,)
        calls.append(executions)
        # Another owner can complete capture while the native status query
        # is in flight. Its liveness-only exit can subsequently be refined.
        with manager.store.observation_lock(stale):
            ended = stale.update_native(ExecutionStatus(RunState.FINISHED))
            ended.update_files(files=captured, file_state=phase)
        return (ExecutionStatus(RunState.CANCELLED),)

    def unexpected(*args, **kwargs):
        pytest.fail("Captured cancellation needs no collection, processing or receipt retry")

    monkeypatch.setattr(client, "status", status, raising=False)
    monkeypatch.setattr(client, "acknowledge", unexpected, raising=False)
    monkeypatch.setattr("kkrunner.client.file_session.validate_collection", unexpected)
    monkeypatch.setattr("kkrunner.runs.processing.verify_processing_files", unexpected)
    settled, = manager.refresh((stale,))
    assert len(calls) == 1
    assert settled.state == RunState.CANCELLED
    assert settled.file_state == RunFileState.DONE
    assert settled.files == captured
    assert not settled.is_active
    assert manager.store.get(stale.id) == settled



@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("backend", ["direct", "kkrunner"])
@pytest.mark.parametrize("phase", [RunFileState.WAITING, RunFileState.DISCOVERING, RunFileState.DONE])
def test_refresh_needs_native_publication_not_return_code(tmp_path, monkeypatch, tracked, phase, backend):
    from kkrunner.runs.records import RunRecord
    from kkrunner.runs.run import Run

    client = execution_configuration(backend)
    manager = _manager(tmp_path) if tracked else None
    record = RunRecord.new(
        directory=tmp_path, target=client.target, backend=client.backend,
        store=manager.store if tracked else None,
    )
    if tracked:
        record = manager.store.save(record)
    record = record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="native")
    record = record.update_files(file_state=RunFileState.WAITING)
    record = record.update_native(ExecutionStatus(
        RunState.FINISHED, output_pending=phase == RunFileState.WAITING,
    ))
    if phase == RunFileState.DONE:
        record = record.update_files(files=capture_result_files(record.files), file_state=phase)
    assert record.file_state == phase
    assert record.return_code is None

    queries = []
    acknowledged = []
    run = Run(record=record)

    def query(self, operation, identities):
        if operation.method == "acknowledge":
            assert identities == "native"
            confirmed = manager.store.get(record.id) if tracked else run.record
            assert confirmed.file_state == RunFileState.DONE
            assert confirmed.files.outputs.captured_at is not None
            if tracked:
                owner = manager.store.observation_lock(record)
                assert owner.acquire(blocking=False)
                owner.release()
            acknowledged.append(identities)
            return True
        assert operation.method == "status"
        queries.append(identities)
        return [{"state": "finished", "return_code": 0}]

    monkeypatch.setattr(type(client.target), "call", query)
    assert run.refresh() == RunState.FINISHED
    pending = phase == RunFileState.WAITING
    assert queries == ([["native"]] if pending else [])
    assert run.record.return_code == (0 if pending else None)
    assert run.file_state == RunFileState.DONE
    assert run.record.files.outputs.captured_at is not None
    assert run.refresh() == RunState.FINISHED
    assert queries == ([["native"]] if pending else [])
    assert acknowledged == (["native"] if backend == "kkrunner" and phase != RunFileState.DONE else [])
