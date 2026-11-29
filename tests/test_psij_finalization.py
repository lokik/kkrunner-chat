from kkrunner.backends.config import BackendConfig
from kkrunner import RunState
from kkrunner.backends import PsijBackend
from kkrunner.execution import ExecutionStatus
from kkrunner.client.backend_execution import ManagedExecution
from kkrunner.client.job import Job
from kkrunner.targets import LocalTarget


def test_psij_observer_failure_is_uncertain_not_a_proven_backend_failure():
    execution = ManagedExecution(BackendConfig("psij"), LocalTarget(), backend_id="native-job")
    job = Job(execution, initial_status=ExecutionStatus(RunState.RUNNING))

    import asyncio
    import pytest

    async def fail(*args, **kwargs):
        raise ValueError("result parsing failed")

    job._monitor = fail
    with pytest.raises(ValueError, match="result parsing failed"):
        asyncio.run(job.wait_async())
    assert isinstance(job.exception, ValueError)
    assert job.state == RunState.UNKNOWN
    assert job.status().failure_phase is None
    assert job.status().message == "result parsing failed"
