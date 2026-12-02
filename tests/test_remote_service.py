import os
from pathlib import Path
import base64
import io
import json
import socket
import sys
from types import SimpleNamespace

from tests._helpers import capture_stream, submission_pair

import pytest
from kkrunner.backends.contracts import ObservationUnavailable

from tests._helpers import follow_backend
from kkrunner.runs import FailurePhase
from kkrunner import RunState
from kkrunner.remote.handles import decode_handle, encode_handle
from kkrunner.remote.stream import STREAM_MAGIC, StreamProtocolError, encode_frame
from kkrunner.backends.implementations.supervised import mailbox as remote_mailbox
from kkrunner.backends.implementations.supervised import backend as process_operations
from kkrunner.backends.implementations.supervised import streams as supervisor
from kkrunner.backends.implementations.supervised import worker as remote_process_worker
from kkrunner.backends.implementations.psij import backend as scheduler_operations
from kkrunner.backends.support import messages
from kkrunner.backends.contracts import SubmissionNotStarted
import asyncio


@pytest.fixture
def worker_socket_path():
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(prefix="kkrunner-test-", dir="/tmp") as directory:
        yield os.path.join(directory, "socket")


def _process_handle(tmp_path):
    outcome = tmp_path / "remote-outcomes" / ("a" * 32 + ".json")
    handle = {
        "identity": {"pid": 123, "start_time": 456, "time_basis": "linux-ticks", "boot_id": "12345678-1234-4234-8234-123456789abc"},
        "receipt_id": "a" * 32,
        "socket_path": "/tmp/test-supervisor.sock",
    }
    return (handle, encode_handle("kkrunner", handle), outcome)


def _psij_handle(tmp_path, *, executor_name="slurm"):
    handle = {"executor_name": executor_name, "url": None, "native_id": "42"}
    return (handle, encode_handle("psij", handle))


def _write_outcome(remote_id, state, return_code, failure_phase=None):
    return remote_mailbox.publish_state("a" * 32, messages.status_reply(state, return_code, failure_phase=failure_phase), remote_id)


@pytest.mark.parametrize("payload", [
    "!",
    "%%%invalid",
    base64.urlsafe_b64encode(b"not JSON").decode(),
    base64.urlsafe_b64encode(b"\xff").decode(),
    base64.urlsafe_b64encode(b"[]").decode(),
])
def test_malformed_remote_id_is_rejected_at_decode_boundary(payload):
    with pytest.raises(ValueError, match="Invalid remote execution id"):
        decode_handle("kkrunner:" + payload, "kkrunner")
    with pytest.raises(ValueError, match="Invalid remote execution id"):
        decode_handle(payload, "kkrunner")


@pytest.mark.parametrize("kind", ["psij", "kkrunner"])
def test_backend_rejects_other_backend_handle_before_native_io(tmp_path, kind):
    _, supervisor_id, _ = _process_handle(tmp_path)
    psij_handle, psij_id = _psij_handle(tmp_path)
    assert scheduler_operations.decode_psij_handle(psij_id) == psij_handle
    backend, wrong_id = (
        (scheduler_operations.PsijBackend, supervisor_id) if kind == "psij"
        else (process_operations.SupervisedBackend, psij_id)
    )
    with pytest.raises(ValueError, match=f"Invalid remote execution id for {kind} backend"):
        backend.status([wrong_id])
    with pytest.raises(ValueError, match=f"Invalid remote execution id for {kind} backend"):
        backend.cancel(wrong_id)
    with pytest.raises(ValueError, match=f"Invalid remote execution id for {kind} backend"):
        asyncio.run(follow_backend(backend, wrong_id, None, None))
    if kind == "kkrunner":
        with pytest.raises(ValueError, match="Invalid remote execution id for kkrunner backend"):
            backend.acknowledge(wrong_id)


@pytest.mark.parametrize("decode,kind,data", [
    (process_operations.decode_supervised_handle, "kkrunner", {
        "identity": {"pid": True, "start_time": 10, "time_basis": "linux-ticks",
                     "boot_id": "12345678-1234-4234-8234-123456789abc"},
        "receipt_id": "a" * 32, "socket_path": "/tmp/socket",
    }),
    (process_operations.decode_supervised_handle, "kkrunner", {
        "identity": {"pid": 11, "start_time": 10, "time_basis": "linux-ticks",
                     "boot_id": "12345678-1234-4234-8234-123456789abc"},
        "receipt_id": "../bad", "socket_path": "/tmp/socket",
    }),
    (process_operations.decode_supervised_handle, "kkrunner", {
        "pid": 42, "start_time": "123456", "receipt_id": "a" * 32, "socket_path": "/missing/socket",
    }),
    (process_operations.decode_supervised_handle, "kkrunner", {
        "identity": {"pid": 42, "start_time": 123.0, "time_basis": "linux-boot",
                     "boot_id": "12345678-1234-4234-8234-123456789abc"},
        "receipt_id": "a" * 32, "socket_path": "/missing/socket",
    }),
    (scheduler_operations.decode_psij_handle, "psij", {"executor_name": "", "native_id": "10"}),
    (scheduler_operations.decode_psij_handle, "psij", {"executor_name": "slurm", "native_id": None}),
])
def test_remote_id_rejects_wrong_field_types(decode, kind, data):
    with pytest.raises(ValueError, match="Invalid remote execution id"):
        decode(encode_handle(kind, data))


@pytest.mark.parametrize("running", [None, False, True])
@pytest.mark.parametrize("exited", [False, True])
def test_supervisor_liveness_preserves_confirmed_native_facts(tmp_path, monkeypatch, running, exited):
    handle, _, _ = _process_handle(tmp_path)
    handle["socket_path"] = str(tmp_path / "socket")
    remote_id = encode_handle("kkrunner", handle)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(process_operations.ProcessIdentity, "is_running", lambda self: running)
    facts = (messages.status_reply(RunState.FINISHED, 0, output_pending=True)
             if exited else messages.status_reply(RunState.RUNNING))
    remote_mailbox.publish_state(handle["receipt_id"], facts, remote_id)
    reply = process_operations.SupervisedBackend.status([remote_id])[0]
    if running is False:
        assert reply["state"] == ("finished" if exited else "unknown")
        assert reply["return_code"] == (0 if exited else None)
        assert not reply.get("output_pending")
        assert reply["file_error"]
    elif running is None and not exited:
        assert reply == messages.status_reply(RunState.UNKNOWN)
    else:
        assert reply == facts

    # A completed receipt remains authoritative even if liveness is unknown.
    _write_outcome(remote_id, RunState.FINISHED, 0)
    assert process_operations.SupervisedBackend.status([remote_id])[0] == messages.status_reply(RunState.FINISHED, 0)


@pytest.mark.parametrize("detached", [False, True])
def test_supervisor_recovers_result_after_launcher_loss(tmp_path, monkeypatch, detached):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    rd, wr = submission_pair()
    os.close(rd)
    spec = {
        "argv": [sys.executable, "-c", "from pathlib import Path; Path('completed').touch()"],
        "directory": str(tmp_path),
        "channels": {"out": None, "err": None},
        "receipt_id": remote_mailbox.receipt_id_for_submission("released-run"),
        "initial_follower_fd": wr,
        "initial_output": False,
        "detached": detached,
    }
    monkeypatch.setenv(remote_process_worker._SPEC_ENV, json.dumps(spec))
    assert (remote_process_worker.main() == 0) == detached
    assert (tmp_path / "completed").exists() == detached
    recovered = process_operations.SupervisedBackend.recover("released-run", {})
    handle = process_operations.decode_supervised_handle(recovered["remote_id"])
    facts = remote_mailbox.read_receipt(handle["receipt_id"])["status"]
    assert facts["state"] == ("finished" if detached else "cancelled")
    assert facts["error"] is None
    assert not Path(handle["socket_path"]).parent.exists()
    with pytest.raises(OSError):
        os.fstat(wr)


@pytest.mark.parametrize("failure", ["identity", "directory", "stream_start", "startup_cleanup"])
def test_supervisor_rejects_submission_before_start(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    rd, wr = submission_pair()
    monkeypatch.setenv(remote_process_worker._SPEC_ENV, json.dumps({
        "initial_follower_fd": wr, "receipt_id": remote_mailbox.receipt_id_for_submission("never-started"),
        "channels": {"out": None}, "initial_output": False, "detached": True,
    }))
    monkeypatch.setattr(remote_process_worker, "start_piped_process", lambda *_a, **_kw: pytest.fail("producer must not start"))
    if failure == "identity":
        monkeypatch.setattr(remote_process_worker.ProcessIdentity, "read", classmethod(lambda cls, pid: None))
        message = "Unable to verify"
    elif failure == "directory":
        def fail_directory(**kwargs):
            raise OSError("cannot allocate socket directory")
        monkeypatch.setattr(remote_process_worker.tempfile, "mkdtemp", fail_directory)
        message = "cannot allocate"
    else:
        async def fail_socket(*args, **kwargs):
            raise OSError("socket bind failed")
        monkeypatch.setattr(asyncio, "start_unix_server", fail_socket)
        message = "socket bind failed"
        if failure == "startup_cleanup":
            original_finish = remote_process_worker.SupervisorStreams.finish
            async def fail_cleanup(self, outcome=None):
                await original_finish(self, outcome)
                raise OSError("cleanup failed")
            monkeypatch.setattr(remote_process_worker.SupervisorStreams, "finish", fail_cleanup)
    with socket.socket(fileno=rd) as response:
        if failure == "startup_cleanup":
            with pytest.raises(OSError, match="cleanup failed"):
                remote_process_worker.main()
        else:
            assert remote_process_worker.main() == 127
        reply = process_operations._read_submission(response)
        assert reply["state"] == "failed"
        assert reply["failure_phase"] == "submission"
        assert reply.get("remote_id") is None
        assert message in reply["error"]
    with pytest.raises(OSError):
        os.fstat(wr)
    assert process_operations.SupervisedBackend.recover("never-started", {}) is None


@pytest.mark.skipif(__import__("os").name != "posix", reason="Supervisor needs POSIX process groups and Unix sockets")
def test_failed_initial_receipt_cannot_leave_calculation_running(tmp_path, monkeypatch):
    """An initial receipt write failure cannot release the producer."""
    from kkrunner.backends.contracts import confirm_submission

    marker = tmp_path / "must-not-run"
    request = {
        "submission_key": "a" * 32,
        "backend": "kkrunner",
        "detached": True,
        "directory": str(tmp_path),
        "argv": [
            __import__("sys").executable,
            "-c",
            "from pathlib import Path; Path('must-not-run').write_text('bad')",
        ],
        "output_file": str(tmp_path / "run.out"),
        "error_file": None,
    }

    # The supervisor publishes its own identity. A real filesystem error
    # must reach the launcher as rejection.
    blocked = tmp_path / "blocked-state"
    blocked.write_text("not a directory")
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(blocked))
    with pytest.raises(SubmissionNotStarted, match="blocked-state"):
        confirm_submission(process_operations.SupervisedBackend.submit(request))
    assert not marker.exists()


@pytest.mark.parametrize("launch_failure, close_error", [(False, OSError), (True, OSError), (False, RuntimeError), (False, None)])
def test_supervisor_stdin_ownership_and_close_failure_preserve_terminal_receipt(tmp_path, monkeypatch, launch_failure, close_error):
    from builtins import open as builtin_open

    source = tmp_path / "input"
    source.write_bytes(b"input")
    opened, children = [], []

    class Input:
        def __init__(self):
            self.stream = builtin_open(source, "rb")
            opened.append(self.stream)

        def fileno(self):
            return self.stream.fileno()

        def close(self):
            self.stream.close()
            if close_error is not None:
                raise close_error("stdin close failed")
            (tmp_path / "input-closed").touch()

    spawn = remote_process_worker.start_piped_process

    async def start(*args, **kwargs):
        if launch_failure:
            raise FileNotFoundError("calculation executable missing")
        process, exited = await spawn(*args, **kwargs)
        children.append(process)
        return process, exited

    monkeypatch.setattr(remote_process_worker, "open", lambda *args: Input(), raising=False)
    monkeypatch.setattr(remote_process_worker, "start_piped_process", start)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    reader, writer = submission_pair()
    spec = dict(directory=str(tmp_path), stdin=str(source), channels={"out": str(tmp_path / "stdout") if close_error is None else None, "err": None},
        receipt_id="d" * 32, initial_follower_fd=writer, initial_output=False, detached=True,
        argv=[sys.executable, "-c", "import time; time.sleep(30)" if close_error is RuntimeError else
              "from pathlib import Path; import sys, time\n"
              "while not Path('input-closed').exists(): time.sleep(.01)\n"
              "sys.stdout.buffer.write(sys.stdin.buffer.read())" if close_error is None else "pass"])
    try:
        code = asyncio.run(asyncio.wait_for(remote_process_worker._run(spec), 5))
    finally:
        with socket.socket(fileno=reader) as pipe:
            reply = process_operations._read_submission(pipe)
    saved = remote_mailbox.read_receipt(spec["receipt_id"])
    receipt = saved["status"]
    assert reply["remote_id"] == saved["remote_id"] and len(opened) == 1 and opened[0].closed
    assert receipt["return_code"] == code
    if launch_failure:
        assert receipt["state"] == "failed" and code == 127
        assert receipt["failure_phase"] == "launch"
        assert "calculation executable missing" in receipt["error"]
        assert "stdin close failed" not in receipt["error"]
    elif close_error is RuntimeError:
        assert children[0].returncode == code and receipt["state"] == "failed"
        assert receipt["failure_phase"] == "execution" and receipt["error"] == "stdin close failed"
    else:
        assert receipt["state"] == "finished" and code == 0
        assert receipt["failure_phase"] is receipt["error"] is None
    if close_error is OSError:
        assert "stdin close failed" in receipt["file_error"]
    elif close_error is None:
        assert "file_error" not in receipt
        assert (tmp_path / "stdout").read_bytes() == b"input"


@pytest.mark.parametrize("failure_point", ("socketpair", "popen", "json"))
def test_remote_submit_ipc_setup_failure_closes_every_fd(tmp_path, monkeypatch, failure_point):
    created = []
    real_pair = socket.socketpair

    def pair():
        if failure_point == "socketpair":
            raise OSError("cannot allocate socketpair")
        connections = real_pair()
        created.extend(connection.fileno() for connection in connections)
        return connections

    def fail_popen(*args, **kwargs):
        assert failure_point == "popen"
        assert kwargs["pass_fds"] == (created[1],)
        raise OSError("cannot allocate process")

    def fail_json(*args, **kwargs):
        raise TypeError("invalid worker specification")

    monkeypatch.setattr(process_operations.socket, "socketpair", pair)
    monkeypatch.setattr(process_operations.subprocess, "Popen", fail_popen)
    if failure_point == "json":
        monkeypatch.setattr(process_operations, "json", SimpleNamespace(dumps=fail_json))
    with pytest.raises(TypeError if failure_point == "json" else SubmissionNotStarted):
        process_operations.SupervisedBackend.submit({"argv": (sys.executable,), "directory": str(tmp_path), "detached": True})
    assert len(created) == (0 if failure_point == "socketpair" else 2)
    for fd in created:
        with pytest.raises(OSError):
            os.fstat(fd)


@pytest.mark.parametrize("wire", [
    b"", STREAM_MAGIC[:3], STREAM_MAGIC + encode_frame("out", b"x")[:-1], b"BADMAGIC",
    STREAM_MAGIC + b"X" + encode_frame("out", b"bad")[1:],
])
def test_follow_uses_confirmed_launch_failure_after_connection_loss(
    tmp_path, monkeypatch, wire, worker_socket_path,
):
    handle, _, _ = _process_handle(tmp_path)
    handle["socket_path"] = worker_socket_path
    remote_id = encode_handle("kkrunner", handle)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path))
    facts = messages.status_reply(RunState.FAILED, 127, failure_phase=FailurePhase.LAUNCH)
    remote_mailbox.publish_state(handle["receipt_id"], facts, remote_id)

    async def close_connection(reader, writer):
        try:
            await reader.readline()
            writer.write(wire)
            await writer.drain()
        finally:
            server.close()
            Path(handle["socket_path"]).unlink(missing_ok=True)
            writer.close()
            await writer.wait_closed()

    async def check():
        nonlocal server
        async with await asyncio.start_unix_server(close_connection, handle["socket_path"]) as server:
            out = io.BytesIO()
            following = follow_backend(process_operations.SupervisedBackend, remote_id, out, io.BytesIO())
            if wire == b"BADMAGIC" or wire.startswith(STREAM_MAGIC + b"X"):
                with pytest.raises(StreamProtocolError, match="unknown protocol header|unknown channel code"):
                    await asyncio.wait_for(following, 2)
            else:
                assert await asyncio.wait_for(following, 2) == facts
            assert not out.getvalue()

    server = None
    asyncio.run(check())


@pytest.mark.parametrize("offset", [-1, False])
def test_follow_rejects_invalid_offset_before_connecting(tmp_path, offset):
    from kkrunner.targets import LocalTarget
    from kkrunner.targets.contracts import Operation

    _, identity, _ = _process_handle(tmp_path)
    with pytest.raises(ValueError, match="Invalid out output offset"):
        asyncio.run(LocalTarget().follow(
            Operation.for_backend(process_operations.SupervisedBackend, "follow"),
            identity, lambda *_: None, stdout_offset=offset,
        ))


def test_standalone_supervisor_submit_rejects_attached_without_observer(tmp_path):
    with pytest.raises(SubmissionNotStarted, match="requires an initial observer"):
        process_operations.SupervisedBackend.submit({
            "argv": [sys.executable, "-c", "raise AssertionError('must not launch')"],
            "directory": str(tmp_path),
            "detached": False,
        })


@pytest.mark.parametrize("receipt", ["old-handle", "kkrunner:invalid", "psij:payload"])
def test_supervised_recovery_rejects_invalid_handle_without_consuming_receipt(tmp_path, monkeypatch, receipt):
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path))
    remote_mailbox.publish_state(remote_mailbox.receipt_id_for_submission("run-key"),
                                 messages.status_reply(RunState.QUEUED), receipt)
    with pytest.raises(ValueError, match="Invalid remote execution id"):
        process_operations.SupervisedBackend.recover("run-key", {})
    assert remote_mailbox.read_receipt(remote_mailbox.receipt_id_for_submission("run-key"))["remote_id"] == receipt
