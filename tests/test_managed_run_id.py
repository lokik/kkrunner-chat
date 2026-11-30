"""Submission identity belongs to the owning RunRecord, not its binding."""

from kkrunner import ExecutionSpec, RunState
from kkrunner.client import ExecutionClient, StagingSpec, SshTarget
from kkrunner.backends import SupervisedBackend
from tests._helpers import create_job_parts, prepare_native_submission, drive_native


def test_remote_project_submission_uses_record_key(tmp_path, monkeypatch):
    client = ExecutionClient(SupervisedBackend, target=SshTarget("cluster"))
    spec = ExecutionSpec(
        argv=("true",), directory=str(tmp_path),
        staging=StagingSpec(local_root=tmp_path, remote_root="/scratch/work"),
    )
    job, files = create_job_parts(client, spec, submission_key="kkrunner-run-id")
    requests = []

    async def call(target, operation, request):
        requests.append(request)
        return {"remote_id": "native", "state": "running"}

    monkeypatch.setattr(SshTarget, "call", call)
    request = prepare_native_submission(
        job, {"directory": "/scratch/work", "submission_key": "stale"},
        stream_offsets={}, stream_paths=(None, None),
    )
    assert drive_native(job, request=request, submit_only=True).state == RunState.RUNNING
    assert requests[0]["submission_key"] == job._run.record.execution.submission_key == "kkrunner-run-id"
    assert not hasattr(job.execution, "_submission_key")
