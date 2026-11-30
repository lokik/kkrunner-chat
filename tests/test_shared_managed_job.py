"""Managed process and PSI/J client handles share the same lifecycle class."""

from kkrunner import FilePlan
from tests._helpers import create_native_run_parts

from kkrunner import ExecutionSpec, RunState
from kkrunner.backends import PsijBackend
from kkrunner.runs.run import Run
from kkrunner.client import ExecutionClient


def test_psij_local_client_does_not_construct_target_runtime(tmp_path):
    client = ExecutionClient(PsijBackend, backend_options={"executor_name": "slurm"})
    job = create_native_run_parts(client, 
        ExecutionSpec(("true",), file_plan=FilePlan(directory=str(tmp_path))),
        submission_key="request",
    )[0]
    assert type(job) is Run
    assert job._binding.target == client.target
    assert job._binding.backend.implementation is PsijBackend
    assert dict(job._binding.backend.options)["executor_name"] == "slurm"
    assert job.backend_id is None  # No target identity until submission is accepted.
    assert job.state is RunState.NEW
