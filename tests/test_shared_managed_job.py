"""Managed process and PSI/J client handles share the same lifecycle class."""

from tests._helpers import create_job_parts

from kkrunner import ExecutionSpec, RunState
from kkrunner.backends import PsijBackend
from kkrunner.client.job import Job
from kkrunner.client import ExecutionClient


def test_psij_local_client_does_not_construct_target_runtime(tmp_path):
    client = ExecutionClient(PsijBackend, backend_options={"executor_name": "slurm"})
    job = create_job_parts(client, 
        ExecutionSpec(("true",), directory=str(tmp_path)),
        submission_key="request",
    )[0]
    assert type(job) is Job
    assert job.execution.target == client.target
    assert job.execution.backend.implementation is PsijBackend
    assert dict(job.execution.backend.options)["executor_name"] == "slurm"
    assert job._run.backend_id is None  # No target identity until submission is accepted.
    assert job._run.state is RunState.NEW
