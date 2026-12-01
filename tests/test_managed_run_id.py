"""Submission identity belongs to the owning RunRecord, not its binding."""

from kkrunner import FilePlan
from kkrunner import ExecutionSpec, RunState
from kkrunner.client import ExecutionClient, SshTarget
from kkrunner.files import FileMapping
from kkrunner.backends import SupervisedBackend
from tests._helpers import create_native_run_parts, prepare_native_submission, drive_native


def test_remote_project_submission_uses_record_key(tmp_path, monkeypatch):
    client = ExecutionClient(SupervisedBackend, target=SshTarget("cluster"))
    spec = ExecutionSpec(
        argv=("true",),
        file_plan=FilePlan(
        directory=str(tmp_path),
        mapping=FileMapping(local_root=tmp_path, remote_root="/scratch/work"),
    ),
    )
    job, files = create_native_run_parts(client, spec, submission_key="kkrunner-run-id")
    requests = []

    def call(target, operation, request):
        assert operation.method == "submit"
        assert target == client.target
        requests.append(request)
        return {"remote_id": "native", "state": "running"}

    monkeypatch.setattr(SshTarget, "call", call)
    request = prepare_native_submission(
        job, {"directory": "/scratch/work", "submission_key": "stale"},
    )
    assert drive_native(job, request=request, submit_only=True).state == RunState.RUNNING
    assert requests[0]["submission_key"] == job.record.execution.submission_key == "kkrunner-run-id"
    assert not hasattr(job._binding, "_submission_key")
