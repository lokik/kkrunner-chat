"""Direct attachments follow saved output without re-submitting a computation."""

from kkrunner import Run, RunFileState, RunState
from kkrunner.runs.records import RunRecord
from kkrunner.execution import ExecutionStatus
from kkrunner.files import OutputFiles

import asyncio
import subprocess
import sys

import pytest

from kkrunner.backends.implementations.direct.process import direct_identity

from kkrunner.backends import DirectBackend
from kkrunner.backends.config import BackendConfig
from kkrunner.targets import LocalTarget, SshTarget
from .transfer_helpers import LoopbackSshTransport
from kkrunner.targets.contracts import Operation
from kkrunner.files import FileEntry, FileManifest
from kkrunner.runs import ExecutionMetadata, WorkingDirectory


def test_direct_output_attachment_does_not_submit(tmp_path, monkeypatch):
    from dataclasses import replace

    output = tmp_path / "output.txt"
    output.write_text("existing")
    files = FileManifest(outputs=OutputFiles(declarations=(FileEntry(local_path=str(output)),), stdout_index=0))
    record = RunRecord.new(directory=tmp_path, backend=BackendConfig(DirectBackend.name), files=files, detached=True)
    record = replace(record, file_state=RunFileState.WAITING)
    record = record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="legacy-opaque-id")

    def unexpected(*args, **kwargs):
        pytest.fail("An existing execution must not submit a new process")

    monkeypatch.setattr(DirectBackend, "stream", staticmethod(unexpected))
    run = Run(record=record)
    result = run.wait()
    assert result.state == RunState.UNKNOWN
    assert run.backend_id == record.execution.backend_id
    assert "identity" in run.record.message
    assert run.record.files == files
    assert output.read_text() == "existing"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux process identity")
@pytest.mark.parametrize("remote, offset, scenario", [
    (False, 0, "normal"), (True, 6, "normal"), (False, 0, "descendant"), (True, 0, "stop"),
])
def test_direct_follow_local_and_portable_ssh(tmp_path, remote, offset, scenario):
    output = tmp_path / "stdout.txt"
    script = (
        "import time; from pathlib import Path; "
        f"out=Path({str(output)!r}).open('wb'); "
        "out.write(b'first\\n'); out.flush(); "
        "time.sleep(0.3); out.write(b'second\\n'); out.close()"
    )
    if scenario == "descendant":
        script = f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {script!r}])"
    elif scenario == "stop":
        script = "import time; time.sleep(30)"
    child = subprocess.Popen((sys.executable, "-c", script), start_new_session=True)
    try:
        token = direct_identity(child.pid)
        transport = LoopbackSshTransport() if remote else LocalTarget()
        received = []

        async def observe():
            task = asyncio.create_task(transport.follow(
                Operation.for_backend(DirectBackend, "follow"), token,
                lambda data, kind, offset: received.append((kind, data)),
                stdout_path=str(output), stderr_path=None,
                stdout_offset=offset, stderr_offset=None, poll_interval=0.05,
            ))
            if scenario == "stop":
                await asyncio.sleep(.2)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert child.poll() is None
            else:
                status, _ = await asyncio.wait_for(task, 5)
                assert status.state == RunState.FINISHED and status.return_code is None
                assert {kind for kind, _ in received} == {"out"}
                assert b"".join(chunk for _, chunk in received) == b"first\nsecond\n"[offset:]

        asyncio.run(observe())
    finally:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=5)


@pytest.mark.parametrize("remote", [False, True])
def test_unverifiable_direct_identity_ends_observation(tmp_path, remote):
    transport = LoopbackSshTransport() if remote else LocalTarget()
    result = asyncio.run(asyncio.wait_for(transport.follow(
        Operation.for_backend(DirectBackend, "follow"), "legacy-opaque-id",
        lambda *_: None, stdout_path=str(tmp_path / "out"), poll_interval=0.05,
    ), timeout=3))
    status, = transport.call(
        Operation.for_backend(DirectBackend, "status"), ["legacy-opaque-id"],
    )
    from kkrunner.backends.contracts import decode_reply
    assert result == decode_reply(dict(status, output_drained=True))
    observed, _ = result
    assert observed.state is RunState.UNKNOWN and observed.return_code is None
    assert "identity" in observed.message
