from tests._helpers import native_run, native_observation
from kkrunner.backends.config import BackendConfig
from kkrunner import RunState
from kkrunner.execution import ExecutionStatus
from kkrunner.client import ExecutionClient
from kkrunner.targets import LocalTarget


def test_psij_observer_failure_is_uncertain_not_a_proven_backend_failure(monkeypatch):
    job = native_run(client=ExecutionClient("psij", target=LocalTarget()), backend_id="native-job", initial_status=ExecutionStatus(RunState.RUNNING), detached=True)

    async def fail(*args, **kwargs):
        raise ValueError("result parsing failed")

    def status(backend_id):
        raise ValueError("result parsing failed")

    job._observe_native = fail
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", status)
    job._execute_native(follow_options=native_observation(job))
    assert job.state == RunState.UNKNOWN
    assert job.record.observed_status().failure_phase is None
    assert job.record.observed_status().message == "result parsing failed"
