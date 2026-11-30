"""Explicit caller-owned Job waiting and completion contracts."""

import asyncio
import sys

import pytest

from kkrunner import ExecutionSpec, RunState
from kkrunner.client import ExecutionClient


def test_wait_without_native_identity_fails_immediately(tmp_path):
    spec = ExecutionSpec((sys.executable, "-c", "pass"), directory=tmp_path)
    run = ExecutionClient().create_run(spec)
    with pytest.raises(RuntimeError, match="Run has not been submitted"):
        run.wait()
    assert run.state == RunState.NEW


def test_wait_and_run_async_reuse_completed_result(tmp_path):
    spec = ExecutionSpec((sys.executable, "-c", "pass"), directory=tmp_path)
    run = ExecutionClient().create_run(spec)
    try:
        result = run.run()
        assert result.state == RunState.FINISHED
        assert result.return_code == 0
        assert run.wait() is result
        assert asyncio.run(run.run_async()) is result
    finally:
        run.close()
