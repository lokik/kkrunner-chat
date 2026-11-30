from tests._helpers import native_job, native_observation
from kkrunner.backends.config import BackendConfig
from kkrunner import RunState
from kkrunner.execution import ExecutionStatus
from kkrunner.client.backend_execution import ManagedExecution
from kkrunner.targets import LocalTarget


def test_psij_observer_failure_is_uncertain_not_a_proven_backend_failure():
    execution = ManagedExecution(BackendConfig("psij"), LocalTarget(), attachment=True)
    job = native_job(execution, backend_id="native-job", initial_status=ExecutionStatus(RunState.RUNNING))

    import asyncio

    async def fail(*args, **kwargs):
        raise ValueError("result parsing failed")

    execution.observe = fail
    execution.status = fail
    asyncio.run(job.execute(follow_options=native_observation(job)))
    assert isinstance(job.output_error, ValueError)
    assert job._run.state == RunState.UNKNOWN
    assert job._run.record.observed_status().failure_phase is None
    assert job._run.record.observed_status().message == "result parsing failed"
