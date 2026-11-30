"""Shared Job lifecycle across local and remote targets."""

from tests._helpers import create_job_parts, prepare_native_submission, drive_native

import asyncio
import sys

import pytest

from kkrunner import ExecutionSpec, RunState
from kkrunner.backends import DirectBackend
from kkrunner.client import ExecutionClient, SshTarget
from kkrunner.client.job import Job


def test_direct_local_and_direct_remote_share_job_class(tmp_path):
    spec = ExecutionSpec((sys.executable, "-c", "print('ready')"), directory=str(tmp_path))
    local = create_job_parts(ExecutionClient(DirectBackend), spec)[0]
    remote = create_job_parts(ExecutionClient(DirectBackend, target=SshTarget("cluster")), spec)[0]
    assert type(local) is type(remote) is Job
    assert local.state is remote.state is RunState.NEW
    assert local.execution.target.is_local
    assert not remote.execution.target.is_local


def test_direct_cancel_before_submit_is_final(tmp_path):
    spec = ExecutionSpec((sys.executable, "-c", "pass"), directory=str(tmp_path))
    job = create_job_parts(ExecutionClient(DirectBackend), spec)[0]
    job.cancel()
    assert job.state is RunState.CANCELLED
    assert job._run.record.observed_status().return_code is None
    with pytest.raises(RuntimeError, match="cancelled"):
        drive_native(job)


def test_direct_failed_launch_retains_launch_failure(tmp_path):
    from kkrunner.runs.base import SubmissionNotStarted, FailurePhase
    spec = ExecutionSpec(("this-command-does-not-exist-kkrunner",), directory=str(tmp_path))
    part_job, part_files = create_job_parts(ExecutionClient(DirectBackend), spec)
    request = asyncio.run(part_files.prepare_submission_async())
    prepare_native_submission(part_job, request, **part_files.observation())
    job = part_job
    with pytest.raises(SubmissionNotStarted):
        drive_native(job, request=request)
    assert job.state is RunState.FAILED
    assert job._run.record.observed_status().failure_phase is FailurePhase.LAUNCH
