"""Explicit caller-owned Job waiting and completion contracts."""

from kkrunner import FilePlan
import sys

import pytest

from kkrunner import ExecutionSpec, RunState
from kkrunner.client import ExecutionClient


def test_wait_without_native_identity_fails_immediately(tmp_path):
    spec = ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=tmp_path))
    run = ExecutionClient().create_run(spec)
    with pytest.raises(RuntimeError, match="Run has not been submitted"):
        run.wait()
    assert run.state == RunState.NEW


def test_run_returns_completed_result(tmp_path):
    spec = ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=tmp_path))
    run = ExecutionClient().create_run(spec)
    try:
        result = run.run()
        assert result.state == RunState.FINISHED
        assert result.return_code == 0
        assert run.result is result
    finally:
        run.close()
