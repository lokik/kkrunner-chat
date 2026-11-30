"""Shared Run lifecycle across local and remote targets."""

import kkrunner.client.file_session as file_session_module
from kkrunner import FilePlan
from tests._helpers import create_native_run_parts, prepare_native_submission, drive_native

import sys

import pytest

from kkrunner import ExecutionSpec, RunState
from kkrunner.backends import DirectBackend
from kkrunner.client import ExecutionClient, SshTarget
from kkrunner.runs.run import Run


def test_direct_local_and_direct_remote_share_job_class(tmp_path):
    spec = ExecutionSpec(
        (sys.executable, "-c", "print('ready')"),
        file_plan=FilePlan(directory=str(tmp_path)),
    )
    local = create_native_run_parts(ExecutionClient(DirectBackend), spec)[0]
    remote = create_native_run_parts(ExecutionClient(DirectBackend, target=SshTarget("cluster")), spec)[0]
    assert type(local) is type(remote) is Run
    assert local.state is remote.state is RunState.NEW
    assert local.execution.target.is_local
    assert not remote.execution.target.is_local


def test_direct_cancel_before_submit_is_final(tmp_path):
    spec = ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=str(tmp_path)))
    job = create_native_run_parts(ExecutionClient(DirectBackend), spec)[0]
    job.cancel()
    assert job.state is RunState.CANCELLED
    assert job.record.observed_status().return_code is None
    with pytest.raises(RuntimeError, match="cancelled"):
        drive_native(job)


def test_direct_failed_launch_retains_launch_failure(tmp_path):
    from kkrunner.runs.base import SubmissionNotStarted, FailurePhase
    spec = ExecutionSpec(
        ("this-command-does-not-exist-kkrunner",),
        file_plan=FilePlan(directory=str(tmp_path)),
    )
    part_job, part_files = create_native_run_parts(ExecutionClient(DirectBackend), spec)
    request, _ = file_session_module.prepare_submission(part_files.target, part_files.files, part_job.execution.directory, spec=spec)
    prepare_native_submission(part_job, request)
    job = part_job
    with pytest.raises(SubmissionNotStarted):
        drive_native(job, request=request)
    assert job.state is RunState.FAILED
    assert job.record.observed_status().failure_phase is FailurePhase.LAUNCH
