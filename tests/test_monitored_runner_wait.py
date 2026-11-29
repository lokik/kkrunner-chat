"""Explicit caller-owned Job waiting and completion contracts."""

from tests._helpers import create_job_parts, prepare_native_submission

import asyncio
import sys

import pytest

from kkrunner import ExecutionSpec, RunState
from kkrunner.client import ExecutionClient


def test_wait_without_native_identity_fails_immediately(tmp_path):
    spec = ExecutionSpec((sys.executable, "-c", "pass"), directory=tmp_path)
    job = create_job_parts(ExecutionClient(), spec)[0]
    with pytest.raises(RuntimeError, match="Job has not been submitted"):
        job.wait()
    assert job.state == RunState.NEW


def test_wait_and_run_async_reuse_completed_result(tmp_path):
    spec = ExecutionSpec((sys.executable, "-c", "pass"), directory=tmp_path)
    job, part_files = create_job_parts(ExecutionClient(), spec)
    try:
        request = asyncio.run(part_files.prepare_submission_async())
        prepare_native_submission(job, request, **part_files.observation())
        result = job.run()
        assert result.state == RunState.FINISHED
        assert result.return_code == 0
        assert job.wait() == result
        assert asyncio.run(job.run_async()) == result
    finally:
        part_files.close()
