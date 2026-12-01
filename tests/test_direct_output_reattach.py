"""Direct attachments follow saved output without re-submitting a computation."""

from kkrunner import Run, RunFileState, RunState
from kkrunner.runs.records import RunRecord
from kkrunner.execution import ExecutionStatus
from kkrunner.files import OutputFiles

import asyncio
import subprocess
import sys

import pytest

from kkrunner.backends import DirectBackend
from kkrunner.backends.config import BackendConfig
from kkrunner.targets import LocalTarget, SshTarget
from kkrunner.targets.contracts import Operation
from kkrunner.files import FileEntry, FileManifest
from kkrunner.runs import ExecutionMetadata, WorkingDirectory


class LoopbackSshTransport(SshTarget):
    def __init__(self):
        super().__init__("loopback", python_command=(sys.executable,))

    def _command(self, argv, cwd=None):
        assert cwd is None
        return tuple(argv)


def linux_identity(pid):
    with open(f"/proc/{pid}/stat", encoding="ascii") as source:
        ticks = int(source.read().rsplit(")", 1)[1].split()[19])
    with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as source:
        boot = source.read().strip()
    return f"direct:{pid}:{ticks}:{boot}"


def test_direct_output_attachment_does_not_submit(tmp_path, monkeypatch):
    from dataclasses import replace

    output = tmp_path / "output.txt"
    output.write_text("existing")
    files = FileManifest(outputs=OutputFiles((FileEntry(local_path=str(output)),), stdout_index=0))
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
@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("offset", [0, 6])
def test_direct_follow_local_and_portable_ssh(tmp_path, remote, offset):
    output = tmp_path / "stdout.txt"
    script = (
        "import time; from pathlib import Path; "
        f"out=Path({str(output)!r}).open('wb'); "
        "out.write(b'first\\n'); out.flush(); "
        "time.sleep(0.3); out.write(b'second\\n'); out.close()"
    )
    child = subprocess.Popen((sys.executable, "-c", script), start_new_session=True)
    try:
        token = linux_identity(child.pid)
        transport = LoopbackSshTransport() if remote else LocalTarget()
        received = []

        async def observe():
            return await asyncio.wait_for(transport.follow(
                Operation.for_backend(DirectBackend, "follow"), token,
                lambda data, kind: received.append((kind, data)),
                stdout_path=str(output), stderr_path=None,
                stdout_offset=offset, stderr_offset=None, poll_interval=0.05,
            ), timeout=5)

        facts = asyncio.run(observe())
        assert facts["state"] == "finished"
        assert facts["return_code"] is None
        assert {kind for kind, _ in received} == {"out"}
        expected = b"first\nsecond\n"[offset:]
        assert b"".join(chunk for _, chunk in received) == expected
    finally:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=5)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux process identity")
@pytest.mark.parametrize("remote", [False, True])
def test_stopping_direct_follow_does_not_cancel_calculation(tmp_path, remote):
    output = tmp_path / "stdout.txt"
    child = subprocess.Popen(
        (sys.executable, "-c", "import time; time.sleep(30)"),
        start_new_session=True,
    )
    try:
        token = linux_identity(child.pid)
        transport = LoopbackSshTransport() if remote else LocalTarget()

        async def observe():
            task = asyncio.create_task(transport.follow(
                Operation.for_backend(DirectBackend, "follow"), token,
                lambda data, kind: None, stdout_path=str(output),
                stderr_path=None, stderr_offset=None, poll_interval=0.05,
            ))
            await asyncio.sleep(0.2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(observe())
        assert child.poll() is None
    finally:
        child.terminate()
        child.wait(timeout=5)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux process identity")
@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("action", ["follow", "finish", "cancel", "detach"])
def test_direct_waits_for_process_group(tmp_path, remote, action):
    import os
    import signal

    output, release = tmp_path / "out", tmp_path / "release"
    child_code = (
        "import time; from pathlib import Path\n"
        "print('ready', flush=True)\n"
        f"while not Path({str(release)!r}).exists(): time.sleep(.02)\n"
        "print('late output', flush=True)"
    )
    argv = [sys.executable, "-c",
            f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child_code!r}]); sys.exit(7)"]

    async def check():
        transport = LoopbackSshTransport() if remote else LocalTarget()
        received = bytearray()
        ready = asyncio.Event()
        leader = identity = call = waiting = None

        def receive(data, kind):
            received.extend(data)
            if b"ready\n" in received:
                ready.set()

        try:
            if action == "follow":
                with output.open("wb") as spool:
                    leader = subprocess.Popen(argv, stdout=spool, start_new_session=True)
                identity = linux_identity(leader.pid)
                assert await asyncio.to_thread(leader.wait) == 7
                call = await transport.open_call(
                    Operation.for_backend(DirectBackend, "follow"), identity, receive,
                    submitting=False, observe_only=True, stdout_path=str(output),
                )
            else:
                call = await transport.open_call(
                    Operation.for_backend(DirectBackend, "stream"),
                    {"directory": str(tmp_path), "argv": argv, "output_file": str(output), "detached": True},
                    receive,
                )
                identity = (await asyncio.wait_for(call.wait(acceptance=True), 5))["remote_id"]
            waiting = asyncio.create_task(call.wait())
            await asyncio.wait_for(ready.wait(), 5)
            pid = int(identity.split(":")[1])

            async def leader_exited():
                from kkrunner.support.procfs import read_proc_stat
                while True:
                    try:
                        if read_proc_stat(f"/proc/{pid}/stat")[0] in ("Z", "X", "x"):
                            return
                    except FileNotFoundError:
                        return
                    await asyncio.sleep(.02)

            await asyncio.wait_for(leader_exited(), 5)
            assert not (await asyncio.wait((waiting,), timeout=.4))[0]
            assert DirectBackend.status([identity])[0]["state"] == "running"
            if action == "detach":
                await asyncio.wait_for(call.close(), 5)
                assert DirectBackend.status([identity])[0]["state"] == "running"
            if action == "cancel":
                await call.cancel()
            else:
                release.touch()
            if action != "detach":
                reply = await asyncio.wait_for(waiting, 5)
                assert reply["state"] == {"follow": "finished", "finish": "failed", "cancel": "cancelled"}[action]
                assert reply["return_code"] == (None if action == "follow" else 7)
                assert received == (b"ready\n" if action == "cancel" else b"ready\nlate output\n")
            async def group_exited():
                while DirectBackend.status([identity])[0]["state"] == "running":
                    await asyncio.sleep(.02)
                assert DirectBackend.status([identity])[0]["state"] == "finished"

            await asyncio.wait_for(group_exited(), 5)
            assert output.read_bytes() == (b"ready\n" if action == "cancel" else b"ready\nlate output\n")
        finally:
            release.touch()
            if call is not None:
                await call.close()
            if waiting is not None:
                await asyncio.gather(waiting, return_exceptions=True)
            if identity is not None and DirectBackend.status([identity])[0]["state"] == "running":
                try:
                    os.killpg(int(identity.split(":")[1]), signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if leader is not None:
                leader.wait(timeout=5)

    asyncio.run(check())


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
    assert result == dict(status, output_drained=True)
    assert result["state"] == "unknown"
    assert result["return_code"] is None
    assert "identity" in result["error"]
