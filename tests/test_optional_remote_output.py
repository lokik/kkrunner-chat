"""Focused tests for optional remote artifact availability."""

import asyncio

import pytest

from kkrunner.files.manifest import FileEntry, FileManifest, FileSyncPolicy
from kkrunner.client.file_session import FileSession
from kkrunner.client.file_context import FileContext
from kkrunner.client import StagingSpec
from .test_remote import _OperationLoopbackTransport
from kkrunner.runs.model import WorkingDirectory
from kkrunner.execution import ExecutionStatus, RunState


def _runner(tmp_path):
    local = str(tmp_path / "local-optional.out")
    remote = str(tmp_path / "remote-optional.out")
    manifest = FileManifest(outputs=(FileEntry(local_path=local, remote_path=remote, availability_state="pending"),))
    staging = StagingSpec(local_root=tmp_path, remote_root=tmp_path)
    context = FileContext(_OperationLoopbackTransport(), staging)
    runner = FileSession(
        context,
        manifest, WorkingDirectory(tmp_path, tmp_path),
    )
    return (runner, local)


def test_optional_missing_remote_output_is_skipped(tmp_path):
    runner, local = _runner(tmp_path)
    asyncio.run(runner.finalize_async(ExecutionStatus(RunState.FAILED, return_code=1)))
    assert runner.files.outputs[0].availability_state == "skipped"
    assert not (tmp_path / "local-optional.out").exists()


def test_required_missing_remote_output_is_failed(tmp_path):
    runner, local = _runner(tmp_path)
    with pytest.raises(FileNotFoundError, match="was not created"):
        asyncio.run(runner.finalize_async(ExecutionStatus(RunState.FINISHED, return_code=0)))
    assert runner.files.outputs[0].availability_state == "failed"
