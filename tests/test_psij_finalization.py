from tests._helpers import native_job
from kkrunner.backends.config import BackendConfig
from kkrunner import RunState
from kkrunner.backends import PsijBackend
from kkrunner.execution import ExecutionStatus
from kkrunner.client.backend_execution import ManagedExecution
from kkrunner.targets import LocalTarget


def test_psij_observer_failure_is_uncertain_not_a_proven_backend_failure():
    execution = ManagedExecution(BackendConfig("psij"), LocalTarget(), backend_id="native-job")
    job = native_job(execution, initial_status=ExecutionStatus(RunState.RUNNING))

    import asyncio

    async def fail(*args, **kwargs):
        raise ValueError("result parsing failed")

    execution.observe = fail
    execution.status = fail
    asyncio.run(job.wait_async())
    assert isinstance(job.output_error, ValueError)
    assert job.state == RunState.UNKNOWN
    assert job.status().failure_phase is None
    assert job.status().message == "result parsing failed"
