from ._helpers import use_test_client

from subprocess import CalledProcessError
from threading import Event
import pytest

from ._helpers import save_snapshot

from kkrunner.files.availability import capture_result_files
from kkrunner import RunFileState
from kkrunner.runs import DuplicateSubmissionError, FailurePhase
from kkrunner.execution import ExecutionStatus
from kkrunner import ExecutionOutcome, RunState, RunStore
from kkrunner.backends import SupervisedBackend
from kkrunner.execution import ExecutionStatus
from kkrunner.client import ExecutionClient
from kkrunner import ExecutionSpec
from kkrunner.runs.manager import RunManager


class _RawRunner:
    def __init__(self, on_submit=None):
        self.on_submit = on_submit
        self.state = RunState.NEW
        self.backend_id = None
        self.result = ExecutionOutcome(return_code=None)
        self.exception = None
        self.output_error = None
        self.failure_phase = None
        self.failure_message = None
        self._done = Event()

    @property
    def return_code(self):
        return self.result.return_code

    def configure_detached(self, detached):
        pass

    def configure_submission(self, request, **observation):
        pass

    def status(self):
        return ExecutionStatus(self.state, return_code=self.return_code,
                         failure_phase=self.failure_phase, message=self.failure_message)

    async def submit_async(self, *, on_submitted=None):
        if self.on_submit:
            self.on_submit()
        self.backend_id = "native-1"
        self.state = RunState.QUEUED
        if on_submitted is not None:
            await on_submitted()
        return self.status()

    def configure_observation(self, **observation):
        pass

    async def wait_async(self):
        assert self._done.is_set(), "The test must complete the native job before waiting"
        return self.status()

    def finish(self, return_code=0):
        self.result.return_code = return_code
        if return_code == 0:
            self.state = RunState.FINISHED
            self.failure_phase = None
            self.failure_message = None
        else:
            self.state = RunState.FAILED
            self.failure_phase = FailurePhase.EXECUTION
            self.failure_message = f"process exited with {return_code}"
        self._done.set()

    def cancel(self):
        self.state = RunState.CANCELLED
        self._done.set()

    def add_output_listener(self, callback):
        pass

    def add_output_error_listener(self, callback):
        pass


class _Executor(ExecutionClient):
    def __init__(self):
        super().__init__(SupervisedBackend)
        self.runners = []
        self.status_calls = []
        self.on_submit = None

    def create_run_parts(self, spec, *, submission_key=None):
        runner = _RawRunner(on_submit=self.on_submit)
        runner.spec = spec
        self.runners.append(runner)
        return runner, self.file_session(spec)

    async def acknowledge_submission_async(self, key, execution):
        pass

    async def acknowledge_async(self, record):
        pass

    async def status_async(self, *runs):
        self.status_calls.append(runs)
        return tuple((ExecutionStatus(RunState.RUNNING) for run in runs))


def _spec(tmp_path, *, dataset="case"):
    return ExecutionSpec(
        argv=("test-executable",),
        directory=str(tmp_path),
        input_file=None,
        output_file=str(tmp_path / f"{dataset}.out"),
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
    assert stored.execution.backend_id == executor.runners[0].backend_id
    assert stored.metadata["test"]["task"] == "ARPES"
    assert stored.metadata["test"]["dataset"] == "case"


@pytest.mark.parametrize(
    "return_code, expected_state, expected_phase",
    [
        pytest.param(0, RunState.FINISHED, None, id="postprocess-success"),
        pytest.param(7, RunState.FAILED, FailurePhase.EXECUTION, id="postprocess-failure"),
    ],
)
def test_completion_postprocesses_native_outcomes(tmp_path, return_code, expected_state, expected_phase):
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
    executor.runners[0].finish(return_code)
    result = run.wait()
    assert result.return_code == return_code
    assert processed == [result]
    assert result.state == expected_state
    stored = manager.store.get(run.id)
    assert stored.state == expected_state
    assert stored.failure_phase == expected_phase
    assert stored.file_state == RunFileState.POSTPROCESSED
    if return_code == 0:
        assert stored.finished_at is not None
    else:
        assert stored.return_code == return_code


def test_refresh_batches_status_queries(tmp_path, monkeypatch):
    manager = _manager(tmp_path)
    executor = _Executor()
    clients = []

    def fresh_client(record):
        client = _Executor()
        clients.append(client)
        return client

    monkeypatch.setattr(manager, "client_for", fresh_client)
    records = []
    for index in range(2):
        record = manager.store.save(manager.new_record(
            directory=tmp_path / str(index),
            target=executor.target, backend=executor.backend,
            metadata={"test": {"task": "DOS"}},
            processing_required=True,
        ))
        record = save_snapshot(record, state=RunState.QUEUED, execution=record.execution.submitted(str(index)))
        records.append(record)
    # Duplicate input occurrences retain their positions in the result, but
    # must not trigger repeated queries or completion of the same execution.
    refreshed = manager.refresh((*records, records[0]))
    assert [record.state for record in refreshed] == [RunState.RUNNING] * 3
    assert [record.key for record in refreshed] == [records[0].key, records[1].key, records[0].key]
    assert refreshed[0] is refreshed[2]
    assert refreshed[0] == refreshed[2]
    assert len(clients) == 1
    assert clients[0].status_calls == [tuple(record.execution for record in records)]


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
    client = ExecutionClient("psij")
    use_test_client(manager, client)
    records = []
    for identity in ("first", "unreachable", "last"):
        record = manager.store.save(manager.new_record(
            directory=tmp_path / identity, target=client.target, backend=client.backend,
        ))
        records.append(save_snapshot(
            record, state=RunState.QUEUED, execution=record.execution.submitted(identity),
        ))

    async def invoke(operation, identity):
        assert operation == "status"
        if identity == "unreachable":
            raise error
        return {"state": "running" if identity == "first" else "finished",
                "return_code": None if identity == "first" else 0}

    monkeypatch.setattr(client, "_invoke", invoke)
    refreshed = manager.refresh(records)
    assert [record.state for record in refreshed] == [
        RunState.RUNNING, RunState.UNKNOWN, RunState.FINISHED,
    ]
    assert "Cannot query execution status" in refreshed[1].message
    assert refreshed[2].return_code == 0


def test_failed_status_query_does_not_replace_a_newer_observation(tmp_path, monkeypatch):
    manager = _manager(tmp_path)
    client = ExecutionClient(SupervisedBackend)
    use_test_client(manager, client)
    record = manager.store.save(manager.new_record(
        directory=tmp_path, target=client.target, backend=client.backend,
    ))
    record = save_snapshot(record, state=RunState.QUEUED,
                                execution=record.execution.submitted("native"))

    async def invoke(operation, identity):
        assert operation == "status"
        manager.update(record, ExecutionStatus(RunState.RUNNING))
        raise OSError("connection lost")

    monkeypatch.setattr(client, "_invoke", invoke)
    (refreshed,) = manager.refresh((record,))
    assert refreshed.state == RunState.RUNNING
    assert refreshed.message is None



def test_refresh_observes_job_submitted_after_preprocessing_snapshot(tmp_path):
    manager = _manager(tmp_path)
    executor = _Executor()
    use_test_client(manager, executor)
    record = manager.new_record(
        directory=tmp_path, target=executor.target, backend=executor.backend,
    )
    stale = manager.reserve(record, preprocessing=True)
    with manager.store.observation_lock(stale):
        submitting = manager._begin_submission_owned(stale)
    queued = manager._record_execution(submitting, ExecutionStatus(RunState.QUEUED), backend_id="native")

    refreshed, = manager.refresh((stale,))
    assert refreshed.state == RunState.RUNNING
    assert executor.status_calls == [(queued.execution,)]


def test_refresh_uses_backend_identity_assigned_after_snapshot(tmp_path):
    manager = _manager(tmp_path)
    executor = _Executor()
    use_test_client(manager, executor)
    record = manager.store.save(manager.new_record(
        directory=tmp_path, target=executor.target, backend=executor.backend,
    ))
    stale = save_snapshot(record, state=RunState.SUBMITTING)
    current = save_snapshot(stale, state=RunState.QUEUED,
                                 execution=stale.execution.submitted("native"))
    refreshed, = manager.refresh((stale,))
    assert refreshed.state == RunState.RUNNING
    assert executor.status_calls == [(current.execution,)]


def test_refresh_uses_assigned_identity_without_preliminary_store_read(tmp_path, monkeypatch):
    manager = _manager(tmp_path)
    executor = _Executor()
    use_test_client(manager, executor)
    record = manager.store.save(manager.new_record(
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
    status = executor.status_async
    get = manager.store.get
    reads = []

    def read(run_id):
        reads.append(run_id)
        return get(run_id)

    async def query(*attachments):
        assert not reads
        return await status(*attachments)

    monkeypatch.setattr(manager.store, "get", read)
    monkeypatch.setattr(executor, "status_async", query)
    assert manager.refresh((stale,)) == (current,)
    assert executor.status_calls == [(stale.execution,)]
