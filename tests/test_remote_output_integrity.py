from tests._helpers import selected_outputs
"""Primary output files use ordinary terminal synchronization policies."""

from tests._helpers import named_outputs
import pytest
from ._helpers import collect_fixture, file_fixture
from kkrunner.files import OutputFiles

from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping
from kkrunner.runs.model import WorkingDirectory
from kkrunner.execution import ExecutionStatus, RunState

from .transfer_helpers import LoopbackFileTransfer


def _session(tmp_path, *, stdout=b"same", stderr=b"error"):
    local_out = tmp_path / "local.out"
    local_err = tmp_path / "local.err"
    remote_out = tmp_path / "remote.out"
    remote_err = tmp_path / "remote.err"
    local_out.write_bytes(stdout)
    local_err.write_bytes(stderr)
    remote_out.write_bytes(b"same")
    remote_err.write_bytes(b"error")
    manifest = FileManifest(
        outputs=named_outputs(stdout=FileEntry(str(local_out), str(remote_out), availability_state="pending"), stderr=FileEntry(str(local_err), str(remote_err), availability_state="pending")),
        mapping=FileMapping(tmp_path, tmp_path))
    session = file_fixture(
        LoopbackFileTransfer(),
        manifest.with_outputs(selected_outputs(manifest.outputs)),
    )
    return session, local_out, local_err, remote_out, remote_err


@pytest.mark.parametrize("channel", ("stdout", "stderr"))
def test_equal_size_stale_output_is_replaced(tmp_path, channel):
    session, local_out, local_err, _, _ = _session(
        tmp_path,
        stdout=b"bad!" if channel == "stdout" else b"same",
        stderr=b"wrong" if channel == "stderr" else b"error",
    )
    collect_fixture(session, ExecutionStatus(RunState.FINISHED, return_code=0))
    assert getattr(session.files.outputs, channel).availability_state == "available"
    assert local_out.read_bytes() == b"same"
    assert local_err.read_bytes() == b"error"


@pytest.mark.parametrize("channel", ("stdout", "stderr"))
def test_missing_authoritative_stream_is_not_accepted(tmp_path, channel):
    session, _, _, remote_out, remote_err = _session(tmp_path)
    (remote_out if channel == "stdout" else remote_err).unlink()
    with pytest.raises(FileNotFoundError, match="was not created"):
        collect_fixture(session, ExecutionStatus(RunState.FINISHED, return_code=0))
    assert getattr(session.files.outputs, channel).availability_state == "failed"


def test_matching_output_is_not_rewritten(tmp_path, monkeypatch):
    from kkrunner.files import transport as file_transport

    def unexpected(*args, **kwargs):
        pytest.fail("Matching remote output requires no asynchronous transfer")

    monkeypatch.setattr(LoopbackFileTransfer, "call_async", unexpected)
    session, local_out, local_err, _, _ = _session(tmp_path)
    before = (local_out.stat(), local_err.stat())
    collect_fixture(session, ExecutionStatus(RunState.FINISHED, return_code=0))
    assert local_out.stat().st_mtime_ns == before[0].st_mtime_ns
    assert local_err.stat().st_mtime_ns == before[1].st_mtime_ns
    assert session.files.outputs.first_failed_file is None
