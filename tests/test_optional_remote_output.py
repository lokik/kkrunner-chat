"""Focused tests for optional remote file availability."""

from ._helpers import collect_fixture, file_fixture
from kkrunner.files import OutputDeclarations

import asyncio

import pytest

from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping, FileSyncPolicy
from .test_remote import _OperationLoopbackTransport
from kkrunner.runs.model import WorkingDirectory
from kkrunner.execution import ExecutionStatus, RunState


def _runner(tmp_path):
    local = str(tmp_path / "local-optional.out")
    remote = str(tmp_path / "remote-optional.out")
    manifest = FileManifest(
        outputs=OutputDeclarations((FileEntry(local_path=local, remote_path=remote, availability_state="pending"),)),
        mapping=FileMapping(tmp_path, tmp_path),
    )
    runner = file_fixture(
        _OperationLoopbackTransport(), manifest.with_outputs(manifest.outputs.freeze()))
    return (runner, local)


def test_optional_missing_remote_output_is_skipped(tmp_path):
    runner, local = _runner(tmp_path)
    collect_fixture(runner, ExecutionStatus(RunState.FAILED, return_code=1))
    assert runner.files.outputs.entries[0].availability_state == "skipped"
    assert not (tmp_path / "local-optional.out").exists()


def test_required_missing_remote_output_is_failed(tmp_path):
    runner, local = _runner(tmp_path)
    with pytest.raises(FileNotFoundError, match="was not created"):
        collect_fixture(runner, ExecutionStatus(RunState.FINISHED, return_code=0))
    assert runner.files.outputs.entries[0].availability_state == "failed"
