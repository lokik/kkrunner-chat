from tests._helpers import native_run, native_observation
from kkrunner.backends.config import BackendConfig
from kkrunner import RunState
from kkrunner.execution import ExecutionStatus
from kkrunner.client.backend_execution import ExecutionBinding
from kkrunner.targets import LocalTarget


def test_psij_observer_failure_is_uncertain_not_a_proven_backend_failure():
    execution = ExecutionBinding(BackendConfig("psij"), LocalTarget())
    job = native_run(execution, backend_id="native-job", initial_status=ExecutionStatus(RunState.RUNNING), detached=True)

    import asyncio

    async def fail(*args, **kwargs):
        raise ValueError("result parsing failed")

    execution.observe = fail
    job.client.status_async = fail
    asyncio.run(job._execute_native(follow_options=native_observation(job)))
    assert isinstance(job._output_error, ValueError)
    assert job.state == RunState.UNKNOWN
    assert job.record.observed_status().failure_phase is None
    assert job.record.observed_status().message == "result parsing failed"
