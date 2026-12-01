"""End-to-end supervisor lifecycle tests, independent of the SSH transport."""

import asyncio
import json
import os
import socket
import sys
import tempfile
from pathlib import Path

import pytest

from kkrunner.remote.stream import STREAM_MAGIC

from kkrunner.backends.implementations.supervised import worker as remote_process_worker


@pytest.fixture
def _spec(tmp_path, monkeypatch):
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    with tempfile.TemporaryDirectory(prefix="kkrunner-test-") as directory:
        def make(tmp_path, handshake_fd, *, detached, argv=None):
            return {
                "argv": argv or [sys.executable, "-c", "import time; time.sleep(20)"],
                "directory": str(tmp_path),
                "channels": {"out": str(tmp_path / "stdout"), "err": str(tmp_path / "stderr")},
                "receipt_id": "a" * 32,
                "handshake_fd": handshake_fd,
                "socket_path": os.path.join(tempfile.mkdtemp(dir=directory), "socket"),
                "detached": detached,
            }
        yield make


def _mock_terminal_publication(monkeypatch, callback):
    """Intercept the final publication, not the preceding native facts."""
    original = remote_process_worker.publish_state

    def publish(receipt_id, facts):
        if facts["state"] in ("finished", "failed", "cancelled") and not facts.get("output_pending"):
            return callback(receipt_id, facts)
        return original(receipt_id, facts)

    monkeypatch.setattr(remote_process_worker, "publish_state", publish)


def _initial_connection(spec):
    """Pass the child endpoint exactly as Popen does in production."""
    client, supervisor = socket.socketpair()
    spec["initial_follower_fd"] = supervisor.detach()
    return client


@pytest.mark.parametrize("leader_exits, group_survives", [
    (True, False), (True, True), (False, True),
])
def test_stop_group_preserves_native_exit_future(monkeypatch, leader_exits, group_survives):
    import signal

    async def check():
        exited = asyncio.get_running_loop().create_future()
        signals = []

        def killpg(pid, sig):
            assert pid == 123
            signals.append(sig)
            if sig == signal.SIGTERM and leader_exits:
                exited.set_result(None)
            elif sig == 0 and not group_survives:
                raise ProcessLookupError
            elif sig == signal.SIGKILL and not exited.done():
                exited.set_result(None)

        monkeypatch.setattr(remote_process_worker.os, "killpg", killpg)
        from kkrunner.backends.support.process import stop_process_group
        await stop_process_group(123, exited, timeout=0)
        assert exited.done() and not exited.cancelled()
        assert signals == [
            signal.SIGTERM,
            *([0] if leader_exits else []),
            *([signal.SIGKILL] if group_survives else []),
        ]

    asyncio.run(check())


@pytest.mark.parametrize("detached,output,live_only,write_failure", [
    (False, False, False, False),
    (False, True, False, False),
    (True, True, False, False),
    (True, True, True, False),
    (False, True, True, True),
    (True, True, True, True),
])
def test_initial_observer_loss_respects_process_ownership(
    tmp_path, monkeypatch, detached, output, live_only, write_failure, _spec,
):
    async def check():
        if write_failure:
            write = asyncio.StreamWriter.write
            initial_writer = None

            def fail_output(writer, data):
                nonlocal initial_writer
                if data == STREAM_MAGIC:
                    initial_writer = writer
                elif writer is initial_writer:
                    raise BrokenPipeError("lost output connection")
                return write(writer, data)

            monkeypatch.setattr(asyncio.StreamWriter, "write", fail_output)
        captured = []
        _mock_terminal_publication(monkeypatch, lambda _receipt, outcome: captured.append(outcome))
        rd, wr = os.pipe()
        spec = _spec(tmp_path, wr, detached=detached, argv=[
            sys.executable, "-c",
            "import time; from pathlib import Path; print('first', flush=True)\n"
            "while not Path('continue').exists(): time.sleep(.01)\n"
            "print('last', flush=True); Path('completed').touch()",
        ])
        spec["initial_output"] = output
        if live_only:
            spec["channels"] = {"out": None, "err": None}
        connection = _initial_connection(spec)
        task = asyncio.create_task(remote_process_worker._run(spec, "test-identity"))
        try:
            with os.fdopen(rd, "rb") as pipe:
                assert (await asyncio.to_thread(json.load, pipe))["remote_id"] == "test-identity"
            reader, writer = await asyncio.open_unix_connection(sock=connection)
            try:
                assert await reader.readexactly(8) == STREAM_MAGIC
                if write_failure:
                    assert await asyncio.wait_for(reader.read(), 5) == b""
                else:
                    writer.close()
                    await writer.wait_closed()
                if detached:
                    (tmp_path / "continue").touch()
                code = await asyncio.wait_for(task, 5)
                assert (code == 0) == detached
                assert captured[0]["state"] == ("finished" if detached else "cancelled")
                assert captured[0]["error"] is None
                assert "file_error" not in captured[0]
                assert (tmp_path / "completed").exists() == detached
                if live_only:
                    assert not (tmp_path / "stdout").exists()
                elif detached:
                    assert (tmp_path / "stdout").read_bytes() == b"first\nlast\n"
            finally:
                writer.close()
                await writer.wait_closed()
        finally:
            connection.close()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


def test_cancel_is_delivered_to_supervisor_not_just_supervisor_pid(tmp_path, monkeypatch, _spec):

    async def check():
        captured = []
        _mock_terminal_publication(monkeypatch, lambda _receipt, outcome: captured.append(outcome))
        rd, wr = os.pipe()
        spec = _spec(tmp_path, wr, detached=True)
        task = asyncio.create_task(remote_process_worker._run(spec, "test-identity"))
        with os.fdopen(rd, "rb") as pipe:
            assert (await asyncio.to_thread(json.load, pipe))["remote_id"] == "test-identity"
            path = spec["socket_path"]
        reader, writer = await asyncio.open_unix_connection(path)
        writer.write(b'{"command":"cancel"}\n')
        await writer.drain()
        assert b'"accepted":true' in await reader.readline()
        writer.close()
        await writer.wait_closed()
        await asyncio.wait_for(task, 5)
        assert captured[0]["state"] == "cancelled"

    asyncio.run(check())


@pytest.mark.parametrize("reply, final_state", [
    (b'{"accepted":true}\n', "running"),
    (b'x"accepted":true\n', "running"),
    (b'x"accepted":true\n', "finished"),
])
def test_cancel_reads_complete_ack_and_reobserves_status(tmp_path, monkeypatch, reply, final_state):
    from kkrunner.backends.implementations.supervised import backend

    async def check():
        path = str(tmp_path / "socket")
        statuses = iter([{"state": "running"}, {"state": final_state}])
        monkeypatch.setattr(backend, "decode_handle", lambda *args, **kwargs: {"socket_path": path})
        monkeypatch.setattr(backend, "_status", lambda handle: next(statuses))
        closed = asyncio.Event()

        async def respond(reader, writer):
            try:
                assert await reader.readline() == b'{"command":"cancel"}\n'
                writer.write(reply[:5])
                await writer.drain()
                await asyncio.sleep(.02)
                writer.write(reply[5:])
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()
                closed.set()

        async with await asyncio.start_unix_server(respond, path):
            cancellation = asyncio.to_thread(backend.SupervisedBackend.cancel, "unused")
            if reply.startswith(b"x") and final_state == "running":
                with pytest.raises(RuntimeError, match="rejected cancellation"):
                    await cancellation
            else:
                assert await cancellation == {"state": final_state}
            await asyncio.wait_for(closed.wait(), 2)
        assert next(statuses, None) is None

    asyncio.run(check())


def test_failed_detached_launch_clears_previous_output(tmp_path, monkeypatch, _spec):

    async def check():
        captured = []
        _mock_terminal_publication(monkeypatch, lambda _receipt, outcome: captured.append(outcome))
        (tmp_path / "stdout").write_bytes(b"previous")
        rd, wr = os.pipe()
        spec = _spec(tmp_path, wr, detached=True, argv=[str(tmp_path / "missing-command")])
        result = await remote_process_worker._run(spec, "test-identity")
        with os.fdopen(rd, "rb") as pipe:
            assert json.load(pipe)["remote_id"] == "test-identity"
        assert result != 0
        assert (tmp_path / "stdout").read_bytes() == b""
        assert captured[0]["state"] == "failed"
        assert not list(tmp_path.glob(".*kkrunner-*"))

    asyncio.run(check())


@pytest.mark.parametrize(
    "failure, expected_message",
    [
        pytest.param(
            "publish", "Failed to write process output: disk full during output", id="spool-write"
        ),
        pytest.param("sync", "Failed to sync process output: cannot fsync output", id="final-sync"),
        pytest.param("cancel", "Failed to write process output: pump cancelled", id="pump-cancelled"),
        pytest.param("read", "Failed to write process output: pipe read failed", id="pipe-read"),
    ],
)
def test_supervisor_output_failure_is_reported_without_losing_diagnosis(
    tmp_path, monkeypatch, failure, expected_message, _spec):
    from kkrunner.backends.implementations.supervised.streams import SupervisorStreams
    from kkrunner.runs.base import FailurePhase, RunState

    reported = []
    _mock_terminal_publication(monkeypatch, lambda _receipt, outcome: reported.append(outcome)
    )

    def raise_failure(*args, **kwargs):
        if failure == "publish":
            raise OSError("disk full during output")
        if failure == "cancel":
            raise asyncio.CancelledError("pump cancelled")
        raise OSError("cannot fsync output")

    read_attempts = []
    if failure == "read":
        start_process = remote_process_worker.start_piped_process

        async def fail_read(*args):
            read_attempts.append(args)
            raise OSError("pipe read failed")

        async def start_with_failed_reader(*args, **kwargs):
            process, exited = await start_process(*args, **kwargs)
            monkeypatch.setattr(process.stdout, "read", fail_read)
            return process, exited

        monkeypatch.setattr(remote_process_worker, "start_piped_process", start_with_failed_reader)
    else:
        monkeypatch.setattr(SupervisorStreams, "publish" if failure == "cancel" else failure, raise_failure)

    async def check():
        rd, wr = os.pipe()
        spec = _spec(tmp_path, wr, detached=True, argv=[sys.executable, "-c", "print('payload', flush=True)"])
        await asyncio.wait_for(remote_process_worker._run(spec, "test-identity"), 5)
        with os.fdopen(rd, "rb") as read_pipe:
            assert json.load(read_pipe)["remote_id"] == "test-identity"

    asyncio.run(check())
    assert len(reported) == 1
    outcome = reported[0]
    assert outcome["return_code"] is not None
    # A pump failure may kill the process or race with its natural exit.
    # A final fsync failure cannot change the exit that already happened.
    assert outcome["state"] == ("finished" if outcome["return_code"] == 0 else "failed")
    assert outcome["failure_phase"] == (None if outcome["return_code"] == 0 else "execution")
    if failure == "sync":
        assert outcome["return_code"] == 0
    assert outcome["error"] == (
        None if outcome["return_code"] == 0 else f'Process exited with status {outcome["return_code"]}'
    )
    assert outcome["file_error"] == expected_message
    if failure == "read":
        assert len(read_attempts) == 1


@pytest.mark.parametrize("additional_failure", ["native_publication", "stop"])
def test_output_failure_preserves_diagnosis_with_concurrent_failure(tmp_path, monkeypatch, _spec, additional_failure):
    from kkrunner.backends.implementations.supervised.streams import SupervisorStreams

    reported = []
    original = remote_process_worker.publish_state

    async def fail_output(self, kind, data):
        if additional_failure == "stop":
            # Both events occur before the worker can handle the stop request.
            self.request_stop()
        raise OSError("output unavailable")

    def fail_state(active, facts):
        if facts.get("output_pending"):
            raise OSError("cannot publish native state")
        original(active, facts)

    monkeypatch.setattr(SupervisorStreams, "publish", fail_output)
    if additional_failure == "native_publication":
        monkeypatch.setattr(remote_process_worker, "publish_state", fail_state)
    _mock_terminal_publication(monkeypatch, lambda _, outcome: reported.append(outcome))

    async def check():
        rd, wr = os.pipe()
        spec = _spec(tmp_path, wr, detached=True, argv=[
            sys.executable, "-c", "import time; print('payload', flush=True); time.sleep(20)",
        ])
        with os.fdopen(rd, "rb") as pipe:
            await asyncio.wait_for(remote_process_worker._run(spec, "test-identity"), 5)
            assert json.load(pipe)["remote_id"] == "test-identity"

    asyncio.run(check())
    outcome, = reported
    assert outcome["state"] == "failed"
    assert outcome["failure_phase"] == "execution"
    assert outcome["error"] == f'Process exited with status {outcome["return_code"]}'
    assert outcome["file_error"] == "Failed to write process output: output unavailable"


def test_receipt_write_failure_never_emits_durable_terminal_claim(tmp_path, monkeypatch, _spec):
    from kkrunner.backends.implementations.supervised.streams import SupervisorStreams

    observed = []
    original_finish = SupervisorStreams.finish

    async def record_finish(self, outcome=None):
        observed.append(outcome)
        await original_finish(self, outcome)

    monkeypatch.setattr(SupervisorStreams, "finish", record_finish)

    def fail_receipt(*args, **kwargs):
        raise OSError("mailbox fsync failed")

    _mock_terminal_publication(monkeypatch, fail_receipt)

    async def check():
        rd, wr = os.pipe()
        spec = _spec(tmp_path, wr, detached=True, argv=[sys.executable, "-c", "print('payload', flush=True)"])
        assert await asyncio.wait_for(remote_process_worker._run(spec, "test-identity"), 5) == 0
        with os.fdopen(rd, "rb") as read_pipe:
            assert json.load(read_pipe)["remote_id"] == "test-identity"

    asyncio.run(check())
    assert observed == [
        {
            "state": "unknown",
            "return_code": None,
            "failure_phase": None,
            "error": "Unable to persist terminal receipt: mailbox fsync failed",
        }
    ]
    assert (tmp_path / "stdout").read_bytes() == b"payload\n"


@pytest.mark.parametrize("merged", [False, True])
def test_supervisor_pumps_native_binary_channels(tmp_path, monkeypatch, merged, _spec):
    from kkrunner.backends.implementations.supervised.streams import SupervisorStreams, _CHUNK

    chunks = []
    publish = SupervisorStreams.publish

    async def record_chunk(self, kind, data):
        chunks.append((kind, len(data)))
        await publish(self, kind, data)

    monkeypatch.setattr(SupervisorStreams, "publish", record_chunk)
    reported = []
    _mock_terminal_publication(monkeypatch, lambda _receipt, outcome: reported.append(outcome)
    )

    async def run():
        rd, wr = os.pipe()
        spec = _spec(
            tmp_path,
            wr,
            detached=True,
            argv=[
                sys.executable,
                "-c",
                "import sys; sys.stdout.buffer.write(b'A' * 65536 + bytes([0, 255])); sys.stdout.buffer.flush(); sys.stderr.buffer.write(b'B' * 65536 + bytes([1, 254])); sys.stderr.buffer.flush()",
            ],
        )
        if merged:
            del spec["channels"]["err"]
        return_code = await asyncio.wait_for(remote_process_worker._run(spec, "test-identity"), 5)
        with os.fdopen(rd, "rb") as pipe:
            assert json.load(pipe)["remote_id"] == "test-identity"
        return return_code

    assert asyncio.run(run()) == 0
    out = b"A" * 65536 + bytes([0, 255])
    err = b"B" * 65536 + bytes([1, 254])
    assert (tmp_path / "stdout").read_bytes() == (out + err if merged else out)
    if merged:
        assert not (tmp_path / "stderr").exists()
    else:
        assert (tmp_path / "stderr").read_bytes() == err
    assert {kind for kind, _ in chunks} == ({"out"} if merged else {"out", "err"})
    assert all(0 < size <= _CHUNK for _, size in chunks)
    assert reported[0]["state"] == "finished"


@pytest.mark.parametrize("interrupt", [False, True])
def test_supervisor_does_not_report_running_before_spawn(tmp_path, monkeypatch, _spec, interrupt):
    from select import select
    from kkrunner.backends.implementations.supervised.mailbox import read_state

    async def check():
        entered, release = asyncio.Event(), asyncio.Event()
        observed = []
        original = remote_process_worker.start_piped_process

        async def wait_before_spawn(*args, **kwargs):
            entered.set()
            await release.wait()
            return await original(*args, **kwargs)

        monkeypatch.setattr(remote_process_worker, "start_piped_process", wait_before_spawn)
        _mock_terminal_publication(monkeypatch, lambda *args: observed.append(args))
        rd, wr = os.pipe()
        spec = _spec(tmp_path, wr, detached=True, argv=[sys.executable, "-c", "pass"])
        task = asyncio.create_task(remote_process_worker._run(spec, "test-identity"))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            assert read_state(spec["receipt_id"])["state"] == "queued"
            assert not select([rd], [], [], 0)[0]
            if interrupt:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 2)
                assert observed == []
            else:
                release.set()
                assert await asyncio.wait_for(task, 5) == 0
                with os.fdopen(rd, "rb", closefd=False) as pipe:
                    reply = json.load(pipe)
                assert reply["state"] == "running"
                assert reply["remote_id"] == "test-identity"
                assert observed[0][1]["state"] == "finished"
            assert not Path(spec["socket_path"]).exists()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            os.close(rd)

    asyncio.run(check())


def test_unexpected_child_spawn_failure_is_classified_as_launch(tmp_path, monkeypatch, _spec):
    """Non-OSError failures before child creation still belong to LAUNCH."""
    from kkrunner.runs.base import FailurePhase, RunState

    reported = []

    async def broken_spawn(*_args, **_kwargs):
        raise RuntimeError("failed to prepare child subprocess")

    monkeypatch.setattr(remote_process_worker, "start_piped_process", broken_spawn)
    _mock_terminal_publication(monkeypatch, lambda _receipt, outcome: reported.append(outcome)
    )

    async def check():
        rd, wr = os.pipe()
        result = await asyncio.wait_for(remote_process_worker._run(_spec(tmp_path, wr, detached=True), "test-identity"), 5)
        with os.fdopen(rd, "rb") as pipe:
            assert json.load(pipe)["remote_id"] == "test-identity"
        return result

    assert asyncio.run(check()) == 127
    assert len(reported) == 1
    outcome = reported[0]
    assert outcome["state"] == "failed"
    assert outcome["return_code"] == 127
    assert outcome["failure_phase"] == "launch"
    assert outcome["error"] == "failed to prepare child subprocess"


@pytest.mark.parametrize("error_type", [OSError, RuntimeError])
def test_supervisor_state_publication_failure_preserves_exit_code(tmp_path, monkeypatch, error_type, _spec):
    reported = []
    original = remote_process_worker.publish_state

    def publish_state(active, facts):
        if facts.get("output_pending"):
            raise error_type("cannot publish native state")
        original(active, facts)

    monkeypatch.setattr(remote_process_worker, "publish_state", publish_state)
    _mock_terminal_publication(monkeypatch, lambda _receipt, outcome: reported.append(outcome)
    )

    async def check():
        rd, wr = os.pipe()
        spec = _spec(tmp_path, wr, detached=True, argv=[sys.executable, "-c", "raise SystemExit(7)"])
        with os.fdopen(rd, "rb") as pipe:
            result = await asyncio.wait_for(remote_process_worker._run(spec, "test-identity"), 5)
            assert json.load(pipe)["remote_id"] == "test-identity"
        return result

    assert asyncio.run(check()) == 7
    assert len(reported) == 1
    assert reported[0]["state"] == "failed"
    assert reported[0]["return_code"] == 7
    assert reported[0]["failure_phase"] == "execution"
    assert reported[0]["error"] == "Process exited with status 7"
    if error_type is RuntimeError:
        assert reported[0]["file_error"] == "cannot publish native state"
    else:
        assert "file_error" not in reported[0]


@pytest.mark.parametrize("named_stderr", [False, True])
def test_preconnected_supervisor_delivers_initial_bytes_even_before_client_reads(tmp_path, monkeypatch, named_stderr, _spec):
    from kkrunner.backends.implementations.supervised.streams import receive

    async def check():
        _mock_terminal_publication(monkeypatch, lambda *args, **kwargs: None)
        rd, wr = os.pipe()
        marker = tmp_path / "started"
        spec = _spec(tmp_path, wr, detached=True, argv=[
            sys.executable, "-c",
            "from pathlib import Path; import sys; print('first', flush=True); "
            "print('warning', file=sys.stderr, flush=True); Path('started').touch()",
        ])
        spec["channels"]["out"] = None
        if not named_stderr:
            spec["channels"]["err"] = None
        connection = _initial_connection(spec)
        task = asyncio.create_task(remote_process_worker._run(spec, "test-identity"))
        try:
            with os.fdopen(rd, "rb") as pipe:
                assert (await asyncio.to_thread(json.load, pipe))["remote_id"] == "test-identity"

            async def launched():
                while not marker.exists():
                    await asyncio.sleep(.01)

            # No FOLLOW request, no reading from the socket, and no deadline
            # in the production launch path. The program can already execute.
            await asyncio.wait_for(launched(), 3)
            reader, writer = await asyncio.open_unix_connection(sock=connection)
            try:
                received = {"out": bytearray(), "err": bytearray()}

                async def collect():
                    async for kind, offset, data in receive(reader):
                        if kind == "terminal":
                            return data
                        assert offset == len(received[kind])
                        received[kind].extend(data)

                result = await asyncio.wait_for(collect(), 5)
                assert result["return_code"] == 0
                assert received == {"out": b"first\n", "err": b"warning\n"}
            finally:
                writer.close()
                await writer.wait_closed()
            assert await asyncio.wait_for(task, 5) == 0
        finally:
            connection.close()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


@pytest.mark.parametrize("owner", [False, True])
def test_supervisor_resumes_named_cursors_but_not_unrecorded_bytes(tmp_path, owner):
    from kkrunner.backends.implementations.supervised.streams import SupervisorStreams, receive

    async def check(path):
        streams = SupervisorStreams({"out": str(tmp_path / "out"), "err": None})
        client, supervisor = socket.socketpair()
        with client, supervisor:
            await streams.start(path)
            await streams.attach_initial(supervisor, owner=owner, output=False)
            reader, writer = await asyncio.open_unix_connection(sock=client)
            follower, = streams._connections

            async def subscription(enabled):
                writer.write(b"follow\n" if enabled else b"unfollow\n")
                await writer.drain()

                async def changed():
                    while follower.enabled != enabled:
                        await asyncio.sleep(.01)

                await asyncio.wait_for(changed(), 5)

            frames = receive(reader)
            try:
                await streams.publish("out", b"saved")
                await streams.publish("err", b"missed")
                await subscription(True)
                await streams.publish("err", b"live")
                observed = [await asyncio.wait_for(anext(frames), 5) for _ in range(2)]
                assert sorted(observed) == [("err", 6, b"live"), ("out", 0, b"saved")]
                await subscription(False)
                await streams.publish("out", b"again")
                await streams.publish("err", b"gap")
                await subscription(True)
                await streams.publish("err", b"next")
                observed = [await asyncio.wait_for(anext(frames), 5) for _ in range(2)]
                assert sorted(observed) == [("err", 13, b"next"), ("out", 5, b"again")]
                assert not streams.stop_requested.done()
            finally:
                await frames.aclose()
                writer.close()
                await writer.wait_closed()
                await streams.finish({"state": "finished", "return_code": 0})

    with tempfile.TemporaryDirectory(prefix="kkrunner-test-") as directory:
        asyncio.run(check(os.path.join(directory, "socket")))


async def _wait_for_pending_exit(receipt_id):
    """Observe native exit without consuming the attached output connection."""
    from kkrunner.backends.implementations.supervised.mailbox import read_state

    async def pending():
        while True:
            facts = read_state(receipt_id)
            if facts is not None and facts.get("output_pending"):
                return facts
            await asyncio.sleep(.01)
    return await asyncio.wait_for(pending(), 5)


@pytest.mark.parametrize("disconnect", [False, True])
def test_cancel_attached_job_with_backpressured_live_output(tmp_path, monkeypatch, disconnect, _spec):
    from kkrunner.backends.implementations.supervised import mailbox
    from kkrunner.backends.implementations.supervised.streams import receive

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))

    async def check():
        rd, wr = os.pipe()
        spec = _spec(tmp_path, wr, detached=False, argv=[
            sys.executable, "-c",
            "from pathlib import Path; import os, time; Path('started').touch(); "
            "os.write(1, b'x' * (8 * 1024 * 1024)); time.sleep(20)",
        ])
        spec["channels"] = {"out": None, "err": None}
        client, supervisor = socket.socketpair()
        supervisor.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        spec["initial_follower_fd"] = supervisor.detach()
        task = asyncio.create_task(remote_process_worker._run(spec, "test-identity"))
        try:
            with os.fdopen(rd, "rb") as pipe:
                assert (await asyncio.to_thread(json.load, pipe))["remote_id"] == "test-identity"
                path = spec["socket_path"]

            async def started():
                while not (tmp_path / "started").exists():
                    await asyncio.sleep(.01)

            await asyncio.wait_for(started(), 5)
            await asyncio.sleep(.1)
            assert not task.done()
            reader, writer = await asyncio.open_unix_connection(path)
            try:
                writer.write(b'{"command":"cancel"}\n')
                await writer.drain()
                assert b'"accepted":true' in await asyncio.wait_for(reader.readline(), 5)
            finally:
                writer.close()
                await writer.wait_closed()

            # Cancellation stops the producer even though its attached output
            # is backpressured. The durable receipt may wait for the consumer.
            native = await _wait_for_pending_exit(spec["receipt_id"])
            assert native["state"] == "cancelled"
            assert native["return_code"] != 0
            assert mailbox.read_state(spec["receipt_id"])["output_pending"] is True
            assert not task.done()
            if disconnect:
                client.close()
                await asyncio.wait_for(task, 5)
                assert mailbox.read_state(spec["receipt_id"])["state"] == "cancelled"
                return

            reader, writer = await asyncio.open_unix_connection(sock=client)
            try:
                async def drain():
                    count = 0
                    async for kind, offset, data in receive(reader):
                        if kind == "terminal":
                            outcome = mailbox.read_state(spec["receipt_id"])
                            assert outcome["state"] == "cancelled"
                            assert data == dict(outcome, output_drained=True)
                            assert count > 0
                            return
                        assert kind == "out" and offset == count
                        assert data == b"x" * len(data)
                        count += len(data)

                await asyncio.wait_for(drain(), 5)
                await asyncio.wait_for(task, 5)
            finally:
                writer.close()
                await writer.wait_closed()
        finally:
            client.close()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


def test_natural_exit_remains_observable_during_attached_backpressure(tmp_path, monkeypatch, _spec):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.backends.implementations.supervised import mailbox
    from kkrunner.backends.implementations.supervised.streams import receive
    from kkrunner.remote.handles import encode_handle
    from kkrunner.support.process_identity import ProcessIdentity

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))

    async def check():
        # Write enough to cross the follower watermark, but let the process
        # exit with the final chunk still blocked in the socket writer.
        rd, wr = os.pipe()
        spec = _spec(tmp_path, wr, detached=False, argv=[
            sys.executable, "-c",
            "import os; os.write(1, b'x' * (540 * 1024))",
        ])
        spec["channels"] = {"out": None, "err": None}
        client, supervisor = socket.socketpair()
        supervisor.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        spec["initial_follower_fd"] = supervisor.detach()
        task = asyncio.create_task(remote_process_worker._run(spec, "test-identity"))
        try:
            with os.fdopen(rd, "rb") as pipe:
                assert (await asyncio.to_thread(json.load, pipe))["remote_id"] == "test-identity"
                path = spec["socket_path"]
            remote_id = encode_handle({
                "kind": "kkrunner", "socket_path": path,
                "receipt_id": spec["receipt_id"],
                "identity": ProcessIdentity.read(os.getpid()).to_dict(),
            })

            native = await _wait_for_pending_exit(spec["receipt_id"])
            assert native["state"] == "finished"
            assert native["return_code"] == 0
            assert SupervisedBackend.status([remote_id])[0] == native
            assert mailbox.read_state(spec["receipt_id"])["output_pending"] is True
            assert not task.done()
            reader, writer = await asyncio.open_unix_connection(sock=client)
            try:
                async def drain():
                    count = 0
                    async for kind, offset, data in receive(reader):
                        if kind == "terminal":
                            assert data["return_code"] == 0
                            return count
                        assert kind == "out" and offset == count
                        assert data == b"x" * len(data)
                        count += len(data)

                assert await asyncio.wait_for(drain(), 5) == 540 * 1024
                assert await asyncio.wait_for(task, 5) == 0
                assert mailbox.read_state(spec["receipt_id"])["return_code"] == 0
            finally:
                writer.close()
                await writer.wait_closed()
        finally:
            client.close()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


def test_spool_failure_stops_process_despite_other_backpressured_channel(tmp_path, monkeypatch, _spec):
    from kkrunner.backends.implementations.supervised import mailbox
    from kkrunner.backends.implementations.supervised.streams import SupervisorStreams

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    publish = SupervisorStreams.publish

    async def fail_stdout(self, kind, data):
        if kind == "out":
            raise OSError("disk full")
        await publish(self, kind, data)

    monkeypatch.setattr(SupervisorStreams, "publish", fail_stdout)

    async def check():
        rd, wr = os.pipe()
        spec = _spec(tmp_path, wr, detached=False, argv=[
            sys.executable, "-c",
            "import os, threading, time; "
            "threading.Thread(target=lambda: os.write(2, b'x' * (8 * 1024 * 1024)), daemon=True).start(); "
            "time.sleep(.2); os.write(1, b'fail'); time.sleep(20)",
        ])
        spec["channels"]["err"] = None
        client, supervisor = socket.socketpair()
        supervisor.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        spec["initial_follower_fd"] = supervisor.detach()
        task = asyncio.create_task(remote_process_worker._run(spec, "test-identity"))
        try:
            with os.fdopen(rd, "rb") as pipe:
                assert (await asyncio.to_thread(json.load, pipe))["remote_id"] == "test-identity"
                path = spec["socket_path"]

            native = await _wait_for_pending_exit(spec["receipt_id"])
            assert native["state"] == "failed"
            assert native["return_code"] != 0
            assert native["failure_phase"] == "execution"
            assert mailbox.read_state(spec["receipt_id"])["output_pending"] is True
            # Disconnect releases the blocked live-only channel. The file
            # failure and native exit must survive the loss of observation.
            client.close()
            await asyncio.wait_for(task, 5)
            outcome = mailbox.read_state(spec["receipt_id"])
            assert outcome["state"] == "failed"
            assert "disk full" in outcome["file_error"]
        finally:
            client.close()
            await asyncio.wait_for(task, 5)

    asyncio.run(check())


@pytest.mark.parametrize("exit_code", [0, 7])
def test_exited_process_with_open_output_pipe_reports_native_exit_and_pending_output(tmp_path, monkeypatch, exit_code, _spec):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.backends.implementations.supervised import mailbox
    from kkrunner.remote.handles import encode_handle
    from kkrunner.support.process_identity import ProcessIdentity

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))

    async def check():
        # A descendant temporarily keeps the stdout pipe open after its
        # parent exits. No slow reader or mocked lifecycle is necessary.
        release = tmp_path / "release"
        child = (
            "from pathlib import Path; import time; "
            "deadline = time.monotonic() + 8\n"
            "while not Path('release').exists() and time.monotonic() < deadline: "
            "time.sleep(.01)"
        )
        rd, wr = os.pipe()
        spec = _spec(tmp_path, wr, detached=True, argv=[
            sys.executable, "-c",
            "import subprocess, sys; subprocess.Popen([sys.executable, '-c', " + repr(child) + f"]); sys.exit({exit_code})",
        ])
        task = asyncio.create_task(remote_process_worker._run(spec, "test-identity"))
        try:
            with os.fdopen(rd, "rb") as pipe:
                assert (await asyncio.to_thread(json.load, pipe))["remote_id"] == "test-identity"
                path = spec["socket_path"]
            remote_id = encode_handle({
                "kind": "kkrunner", "socket_path": path,
                "receipt_id": spec["receipt_id"],
                "identity": ProcessIdentity.read(os.getpid()).to_dict(),
            })

            expected_state = "finished" if exit_code == 0 else "failed"
            expected_phase = None if exit_code == 0 else "execution"

            async def finishing():
                while True:
                    facts = SupervisedBackend.status([remote_id])[0]
                    if facts["state"] == expected_state:
                        return facts
                    await asyncio.sleep(.01)

            facts = await asyncio.wait_for(finishing(), 5)
            assert facts["return_code"] == exit_code
            assert facts["failure_phase"] == expected_phase
            assert facts["output_pending"] is True
            assert not task.done()
            assert mailbox.read_state(spec["receipt_id"])["output_pending"] is True
            release.touch()
            assert await asyncio.wait_for(task, 5) == exit_code
            receipt = SupervisedBackend.status([remote_id])[0]
            assert receipt == {key: value for key, value in facts.items() if key != "output_pending"}
        finally:
            release.touch()
            await asyncio.wait_for(task, 5)

    asyncio.run(check())


def test_draining_supervisor_serves_output_after_acknowledgement(tmp_path, monkeypatch, _spec):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.backends.implementations.supervised import mailbox
    from kkrunner.backends.implementations.supervised.streams import receive
    from kkrunner.remote.handles import encode_handle
    from kkrunner.support.process_identity import ProcessIdentity

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))

    async def check():
        rd, wr = os.pipe()
        spec = _spec(tmp_path, wr, detached=True, argv=[
            sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'x' * (4 * 1024 * 1024))",
        ])
        client, supervisor = socket.socketpair()
        supervisor.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        spec["initial_follower_fd"] = supervisor.detach()
        task = asyncio.create_task(remote_process_worker._run(spec, "test-identity"))
        try:
            with os.fdopen(rd, "rb") as pipe:
                assert (await asyncio.to_thread(json.load, pipe))["remote_id"] == "test-identity"
                path = spec["socket_path"]
            remote_id = encode_handle({
                "kind": "kkrunner", "socket_path": path,
                "receipt_id": spec["receipt_id"],
                "identity": ProcessIdentity.read(os.getpid()).to_dict(),
            })

            async def completed():
                while True:
                    facts = mailbox.read_state(spec["receipt_id"])
                    if facts and facts["state"] in ("finished", "failed", "cancelled") and not facts.get("output_pending"):
                        return
                    await asyncio.sleep(.01)

            await asyncio.wait_for(completed(), 5)
            assert not task.done(), "The supervisor must still be serving the slow observer"
            assert SupervisedBackend.status([remote_id])[0]["state"] == "finished"
            assert SupervisedBackend.acknowledge(remote_id)
            assert SupervisedBackend.status([remote_id])[0]["state"] == "unknown"
            reader, writer = await asyncio.open_unix_connection(sock=client)
            try:
                async def drain():
                    count = 0
                    async for kind, offset, data in receive(reader):
                        if kind == "terminal":
                            assert data["return_code"] == 0
                            return count
                        assert kind == "out" and offset == count
                        assert data == b"x" * len(data)
                        count += len(data)

                assert await asyncio.wait_for(drain(), 5) == 4 * 1024 * 1024
                assert await asyncio.wait_for(task, 5) == 0
            finally:
                writer.close()
                await writer.wait_closed()
        finally:
            client.close()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


@pytest.mark.parametrize("detached", [False, True])
@pytest.mark.parametrize("write_failure", [False, True])
def test_initial_observer_lost_before_supervisor_starts(tmp_path, monkeypatch, detached, write_failure, _spec):
    async def check():
        captured = []
        _mock_terminal_publication(monkeypatch, lambda _receipt, outcome: captured.append(outcome))
        rd, wr = os.pipe()
        spec = _spec(tmp_path, wr, detached=detached, argv=[
            sys.executable, "-c",
            "import time; from pathlib import Path; time.sleep(.2); Path('completed').touch()",
        ])
        spec["channels"] = {"out": None, "err": None}
        connection = _initial_connection(spec)
        if write_failure:
            write = asyncio.StreamWriter.write

            def fail_header(writer, data):
                if data == STREAM_MAGIC:
                    raise BrokenPipeError("lost initial observer")
                return write(writer, data)

            monkeypatch.setattr(asyncio.StreamWriter, "write", fail_header)
        else:
            connection.close()
        task = asyncio.create_task(remote_process_worker._run(spec, "test-identity"))
        try:
            with os.fdopen(rd, "rb") as pipe:
                assert (await asyncio.to_thread(json.load, pipe))["remote_id"] == "test-identity"
            await asyncio.wait_for(task, 5)
            assert (tmp_path / "completed").exists() is detached
            assert captured[0]["state"] == ("finished" if detached else "cancelled")
        finally:
            connection.close()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


@pytest.mark.parametrize("detached", [False, True])
def test_supervisor_wait_only_connection_receives_no_output(tmp_path, monkeypatch, detached, _spec):
    from kkrunner.backends.implementations.supervised.streams import receive

    async def check():
        _mock_terminal_publication(monkeypatch, lambda *args, **kwargs: None)
        rd, wr = os.pipe()
        spec = _spec(tmp_path, wr, detached=detached, argv=[
            sys.executable, "-c",
            "import sys; sys.stdout.buffer.write(b'x' * 1048576); print('err', file=sys.stderr)",
        ])
        spec["initial_output"] = False
        connection = _initial_connection(spec)
        task = asyncio.create_task(remote_process_worker._run(spec, "test-identity"))
        try:
            with os.fdopen(rd, "rb") as pipe:
                assert (await asyncio.to_thread(json.load, pipe))["remote_id"] == "test-identity"
            reader, writer = await asyncio.open_unix_connection(sock=connection)
            try:
                async def collect():
                    return [kind async for kind, _, _ in receive(reader)]
                assert await asyncio.wait_for(collect(), 5) == ["terminal"]
                assert await asyncio.wait_for(task, 5) == 0
            finally:
                writer.close()
                await writer.wait_closed()
        finally:
            connection.close()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        assert (tmp_path / "stdout").read_bytes() == b"x" * 1048576
        assert (tmp_path / "stderr").read_bytes() == b"err\n"

    asyncio.run(check())


def test_supervisor_releases_its_input_handle_after_spawn(tmp_path, monkeypatch, _spec):
    import builtins

    source = tmp_path / "input"
    source.write_bytes(b"input payload")
    opened = []
    released = None
    original_open = builtins.open

    class InputHandle:
        def __init__(self, path, mode):
            self.file = original_open(path, mode)

        def fileno(self):
            return self.file.fileno()

        def close(self):
            self.file.close()
            released.set()

    def open_input(path, mode):
        handle = InputHandle(path, mode)
        opened.append(handle)
        return handle

    monkeypatch.setattr(remote_process_worker, "open", open_input, raising=False)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))

    async def check():
        nonlocal released
        released = asyncio.Event()
        release = tmp_path / "release"
        rd, wr = os.pipe()
        spec = _spec(tmp_path, wr, detached=True, argv=[
            sys.executable, "-c",
            "from pathlib import Path; import sys, time\n"
            "while not Path('release').exists(): time.sleep(.01)\n"
            "sys.stdout.buffer.write(sys.stdin.buffer.read())",
        ])
        spec["stdin"] = str(source)
        task = asyncio.create_task(remote_process_worker._run(spec, "test-identity"))
        try:
            with os.fdopen(rd, "rb") as pipe:
                assert (await asyncio.to_thread(json.load, pipe))["remote_id"] == "test-identity"
            await asyncio.wait_for(released.wait(), 2)
            assert not task.done()
            assert len(opened) == 1 and opened[0].file.closed
        finally:
            release.touch()
            assert await asyncio.wait_for(task, 5) == 0
        assert (tmp_path / "stdout").read_bytes() == b"input payload"

    asyncio.run(check())


def test_interrupted_output_drain_does_not_publish_terminal_receipt(tmp_path, monkeypatch, _spec):
    from kkrunner.backends.implementations.supervised.streams import SupervisorStreams

    reported = []

    async def check():
        entered = asyncio.Event()

        async def hold_output(self, kind, data):
            entered.set()
            await asyncio.Future()

        monkeypatch.setattr(SupervisorStreams, "publish", hold_output)
        _mock_terminal_publication(monkeypatch, lambda *args: reported.append(args))
        rd, wr = os.pipe()
        spec = _spec(tmp_path, wr, detached=True, argv=[
            sys.executable, "-c", "print('output', flush=True)",
        ])
        task = asyncio.create_task(remote_process_worker._run(spec, "test-identity"))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            facts = await _wait_for_pending_exit(spec["receipt_id"])
            assert facts["state"] == "finished"
            assert facts["return_code"] == 0
            assert not task.done()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
            assert not reported
            assert not Path(spec["socket_path"]).exists()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            os.close(rd)

    asyncio.run(check())


@pytest.mark.parametrize("detached", [False, True])
def test_supervised_process_lifetime_after_client_sigkill(tmp_path, monkeypatch, detached):
    """Kill a real client without Python cleanup; the inherited socket owns lifetime."""
    import signal
    import subprocess
    import time
    from kkrunner.backends.implementations.supervised import backend, mailbox
    from kkrunner.remote.handles import decode_handle

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    command = (
        "import time; from pathlib import Path\n"
        "Path('started').touch()\n"
        "deadline = time.monotonic() + 30\n"
        "while not Path('release').exists() and time.monotonic() < deadline: time.sleep(.01)\n"
        "Path('completed').touch()"
    )
    launcher = """
import asyncio, io, json, sys
from kkrunner.backends.implementations.supervised.backend import SupervisedBackend

asyncio.run(SupervisedBackend.stream(
    json.loads(sys.argv[1]), stdout=io.BytesIO(), stderr=io.BytesIO(),
    started=lambda facts: None, output=False,
))
"""
    request = dict(argv=[sys.executable, "-c", command], directory=str(tmp_path),
                   detached=detached, submission_key="client-kill", output_file="stdout")
    client = subprocess.Popen([sys.executable, "-c", launcher, json.dumps(request)])
    identity = None

    def until(check):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            value = check()
            if value:
                return value
            time.sleep(.02)
        pytest.fail("Timed out waiting for supervisor")

    def terminal():
        facts = mailbox.read_state(handle["receipt_id"])
        if facts is not None and facts["state"] in ("finished", "cancelled", "failed") and not facts.get("output_pending"):
            return facts

    try:
        ticket = until(lambda: mailbox.recover_submission("client-kill"))
        identity = ticket["remote_id"]
        handle = decode_handle(identity, expected_kind="kkrunner")
        started = tmp_path / "started"
        until(started.exists)
        assert client.poll() is None
        client.kill()
        assert client.wait(timeout=5) == -signal.SIGKILL
        if detached:
            assert backend.SupervisedBackend.status([identity])[0]["state"] == "running"
            (tmp_path / "release").touch()
        facts = until(terminal)
        assert facts["state"] == ("finished" if detached else "cancelled")
        assert (tmp_path / "completed").exists() == detached
        assert facts["error"] is None
        assert (facts["return_code"] == 0) == detached
    finally:
        if client.poll() is None:
            client.kill()
            client.wait(timeout=5)
        (tmp_path / "release").touch()
        if identity is not None:
            backend.SupervisedBackend.cancel(identity)
