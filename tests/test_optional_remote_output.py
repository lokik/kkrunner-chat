"""Focused tests for optional remote file availability."""

from ._helpers import collect_fixture, discover_fixture, file_fixture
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
    runner = file_fixture(_OperationLoopbackTransport(), manifest)
    return (runner, local)


@pytest.mark.parametrize("initial, final", [
    (ExecutionStatus(RunState.FAILED, return_code=1), ExecutionStatus(RunState.FAILED, return_code=1)),
    (ExecutionStatus(RunState.FINISHED), ExecutionStatus(RunState.FINISHED, return_code=0)),
])
def test_optional_missing_remote_output_is_skipped(tmp_path, initial, final):
    runner, local = _runner(tmp_path)
    discover_fixture(runner, initial)
    # Even a successful exit code confirmed after discovery does not reopen
    # the materialized output contract.
    collect_fixture(runner, final)
    assert runner.files.outputs.entries[0].availability_state == "skipped"
    assert not (tmp_path / "local-optional.out").exists()


def test_required_missing_remote_output_is_failed(tmp_path):
    runner, local = _runner(tmp_path)
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    discover_fixture(runner, status)
    with pytest.raises(FileNotFoundError, match="was not created"):
        collect_fixture(runner, status)
    assert runner.files.outputs.entries[0].availability_state == "failed"
