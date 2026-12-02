"""Direct execution can recover liveness without claiming an exit code."""

from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from tests._helpers import named_outputs, ordinary_outputs
from tests._helpers import execution_configuration
from kkrunner.client.backend_execution import status_executions

import subprocess
import sys

import pytest

from kkrunner.backends.implementations.direct.process import direct_identity

from ._helpers import save_snapshot

from kkrunner import RunFileState
from kkrunner import RunState, RunStore
from kkrunner.backends import DirectBackend
from kkrunner.backends.config import BackendConfig
from kkrunner.targets import SshTarget
from kkrunner.files import FileEntry, FileManifest, FileMapping
from kkrunner.runs.manager import RunManager

@pytest.fixture
def ssh_loopback(monkeypatch):
    original = SshTarget._command

    def command(self, argv, cwd=None):
        if self.host == "loopback":
            assert cwd is None
            return tuple(argv)
        return original(self, argv, cwd=cwd)

    monkeypatch.setattr(SshTarget, "_command", command)
    return SshTarget("loopback", python_command=(sys.executable,))


def test_direct_status_and_follow_preserve_unverifiable_identity_diagnostics(tmp_path):
    import asyncio
    from kkrunner.backends.contracts import decode_reply
    from kkrunner.targets.contracts import Operation
    from tests.transfer_helpers import LoopbackSshTransport

    cases = [
        ("legacy-opaque-id", "A verifiable direct process identity is unavailable"),
        ("direct", "A verifiable direct process identity is unavailable"),
        ("direct:linux:42:1", "A verifiable direct process identity is unavailable"),
        ("direct:linux:42:1:invalid:extra", "A verifiable direct process identity is unavailable"),
        ("direct:linux:42:1:invalid", "Invalid direct process identity"),
        ("direct:linux:0:1:00000000-0000-0000-0000-000000000000", "Invalid direct process identity"),
        ("direct:ps:0:time:0", "Invalid direct process identity"),
        ("unknown:42:1:boot", "A verifiable direct process identity is unavailable"),
    ]
    references = [reference for reference, _ in cases]
    references += ["direct:linux:42:1:00000000-0000-0000-0000-000000000000",
                   "direct:linux:43:2:00000000-0000-0000-0000-000000000000", references[0]]
    replies = DirectBackend.status(references)
    assert LoopbackSshTransport(isolated=True).call(Operation.for_backend(DirectBackend, "status"), references) == replies
    for (_, message), reply in zip(cases, replies):
        assert reply == {"state": "unknown", "return_code": None, "failure_phase": None, "error": message}
    assert replies[-1] == replies[0]
    result = asyncio.run(asyncio.wait_for(LoopbackSshTransport().follow(
        Operation.for_backend(DirectBackend, "follow"), references[0],
        lambda *_: pytest.fail("Unverifiable execution cannot deliver output"),
        stdout_path=str(tmp_path / "out"), poll_interval=0.05,
    ), timeout=3))
    assert result == decode_reply(dict(replies[0], output_drained=True))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux procfs identity")
@pytest.mark.parametrize("remote, descendant", [(False, False), (True, False), (False, True)])
def test_direct_status_recovers_liveness_and_collects_without_exit_code(tmp_path, ssh_loopback, remote, descendant):
    import asyncio
    from kkrunner.targets.contracts import Operation
    from kkrunner.targets import LocalTarget
    from kkrunner.runs import DuplicateSubmissionError

    local, target_dir = (tmp_path / "local", tmp_path / "remote") if remote else (tmp_path, tmp_path)
    local.mkdir(exist_ok=True)
    target_dir.mkdir(exist_ok=True)
    (target_dir / "result.dat").write_text("partial result")
    if remote:
        (target_dir / "out.log").write_text("remote output")
    target = ssh_loopback if remote else LocalTarget()
    manager = RunManager(RunStore(tmp_path / "runs"))

    def entry(name):
        return FileEntry(local / name, target_dir / name if remote else None)

    files = FileManifest(outputs=named_outputs((entry("result.dat"), entry("optional.dat")),
        stdout=entry("out.log")), mapping=FileMapping(local, target_dir) if remote else None)
    record = manager.store.save(RunRecord.new(store=manager.store, directory=local,
        remote_directory=target_dir if remote else None, target=target, backend=BackendConfig("direct"),
        files=files, processing_required=True))
    # Reuse the same native process for status, FOLLOW and historical collection.
    output = tmp_path / "follow.log"
    program = ("from pathlib import Path; import time\n"
               "Path('follow.log').write_bytes(b'first\\n')\n"
               "while not Path('release').exists(): time.sleep(.01)\n"
               "with Path('follow.log').open('ab') as out: out.write(b'second\\n')")
    if descendant:
        program = ("import subprocess,sys,time; from pathlib import Path\n"
                   f"subprocess.Popen([sys.executable, '-c', {program!r}])\n"
                   "while not Path('release-leader').exists(): time.sleep(.01)")
    process = subprocess.Popen([sys.executable, "-c", program], cwd=tmp_path, start_new_session=True,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ref = direct_identity(process.pid)
        record = save_snapshot(record, state=RunState.RUNNING, execution=record.execution.submitted(ref))
        execution = record.execution
        assert manager.refresh((record,))[0].state == RunState.RUNNING
        if descendant:
            (tmp_path / "release-leader").touch()
            process.wait(timeout=5)
            assert manager.refresh((record,))[0].state == RunState.RUNNING

        async def observe():
            seen, ready = bytearray(), asyncio.Event()

            def receive(data, kind, offset):
                assert kind == "out"
                seen.extend(data)
                ready.set()

            def follow(offset):
                return asyncio.create_task(target.follow(Operation.for_backend(DirectBackend, "follow"), ref, receive,
                    stdout_path=str(output), stderr_path=None, stdout_offset=offset, stderr_offset=None, poll_interval=.05))

            stopped = follow(0)
            try:
                await asyncio.wait_for(ready.wait(), 5)
                assert seen == b"first\n"
                assert not stopped.done()
            finally:
                stopped.cancel()
                await asyncio.gather(stopped, return_exceptions=True)
            assert stopped.cancelled()
            if not descendant:
                assert process.poll() is None
            seen.clear()
            ready.clear()
            offset = 3 if remote else 0
            following = follow(offset)
            try:
                await asyncio.wait_for(ready.wait(), 5)
                (tmp_path / "release").touch()
                status, _ = await asyncio.wait_for(following, 5)
                assert status.state == RunState.FINISHED and status.return_code is None
                assert seen == b"first\nsecond\n"[offset:]
            finally:
                if not following.done():
                    following.cancel()
                    await asyncio.gather(following, return_exceptions=True)

        asyncio.run(observe())
    finally:
        (tmp_path / "release").touch()
        (tmp_path / "release-leader").touch()
        if process.poll() is None:
            process.terminate()
        process.wait(timeout=5)
    (_, finished), = status_executions(execution)
    assert finished.state == RunState.FINISHED and finished.return_code is None
    assert finished.output_pending is None
    assert "exit code unavailable" in finished.message

    competing = RunRecord.new(store=manager.store, directory=local, files=files,
        target=target, remote_directory=target_dir if remote else None, backend=BackendConfig("direct"))
    with pytest.raises(DuplicateSubmissionError):
        reserve_submitting(manager, competing)
    with manager.store.observation_lock(record):
        pending, = manager.refresh((record,))
        assert pending.state == RunState.FINISHED and pending.is_active
        assert pending.return_code is None and pending.file_state == RunFileState.WAITING
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(manager, competing)
    if remote:
        pending, = manager.refresh((pending,))
        assert pending.file_state == RunFileState.FINALIZING
        assert not (local / "out.log").exists() and not (local / "result.dat").exists()
    completed, = manager.refresh((pending,), retrieve_ended=True)
    assert completed == manager.store.get(record.id)
    assert completed.state == RunState.FINISHED and completed.return_code is None
    assert completed.file_state == RunFileState.READY
    assert completed.files.outputs.stdout.availability_state == ("available" if remote else "skipped")
    assert ordinary_outputs(completed.files.outputs)[1].availability_state == "skipped"
    assert (local / "result.dat").read_text() == "partial result"
    if remote:
        assert (local / "out.log").read_text() == "remote output"
    assert reserve_submitting(manager, competing).state == RunState.SUBMITTING

