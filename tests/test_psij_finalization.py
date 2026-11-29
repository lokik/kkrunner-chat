from kkrunner import RunState
from kkrunner.backends import PsijBackend
from kkrunner.backends.contracts import JobRef
from kkrunner.client.backend_execution import ManagedExecution
from kkrunner.client.job import Job
from kkrunner.runs.base import ExecutionSpec
from kkrunner.targets import LocalTarget


def test_psij_observer_failure_is_uncertain_not_a_proven_backend_failure():
    execution = ManagedExecution(PsijBackend(), LocalTarget(), ref=JobRef("psij", "native-job"),
                                 status={"state": "running"})
    job = Job(execution, ExecutionSpec(("true",)))

    import asyncio
    import pytest

    async def fail(*args, **kwargs):
        raise ValueError("result parsing failed")

    job._monitor = fail
    with pytest.raises(ValueError, match="result parsing failed"):
        asyncio.run(job.wait_async())
    assert isinstance(job.exception, ValueError)
    assert job.state == RunState.UNKNOWN
    assert job.failure_phase is None
    assert job.failure_message == "result parsing failed"
