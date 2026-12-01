"""Framed FOLLOW transport keeps native output and SSH diagnostics separate."""

from tests._helpers import execution_configuration, configured_run

from kkrunner import FilePlan
import asyncio
import sys

import pytest

from kkrunner import ExecutionSpec, Run
from kkrunner.backends import SupervisedBackend
from kkrunner.targets import SshTarget
from kkrunner.files import FileMapping
from kkrunner.targets.implementations.ssh.follow import follow_framed_command
from kkrunner.execution import RunState
from kkrunner.remote.stream import (
    STREAM_MAGIC, StreamProtocolError, read_stream_frames, stream_protocol,
)


_PROTOCOL = stream_protocol()


def _reader_with(data):
    reader = asyncio.StreamReader()
    reader.feed_data(data)
    reader.feed_eof()
    return reader


class _FinishedCommand:
    def __init__(self, stdout, stderr=b"", returncode=0):
        self.stdin = None
        self.stdout = _reader_with(stdout)
        self.stderr = _reader_with(stderr)
        self.returncode = None
        self._returncode = returncode
        self.terminated = False

    async def wait(self):
        self.returncode = self._returncode
        return self.returncode

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.terminated = True


def test_framed_transport_delivers_distinct_channels_without_diagnostic_leak():
    async def check():
        process = _FinishedCommand(
            STREAM_MAGIC + _PROTOCOL.encode("out", b"stdout\n")
            + _PROTOCOL.encode("err", b"stderr\n")
            + _PROTOCOL.encode("terminal", {"state": "finished", "return_code": 0}),
            b"Warning: transport diagnostic\n",
        )
        chunks = []
        terminal = await follow_framed_command(process, lambda chunk, kind: chunks.append((kind, chunk)))
        assert chunks == [("out", b"stdout\n"), ("err", b"stderr\n")]
        assert terminal == {"state": "finished", "return_code": 0}
    asyncio.run(check())


def test_started_frame_does_not_end_the_stream():
    async def check():
        started = {"state": "running", "remote_id": "job"}
        terminal = {"state": "finished", "return_code": 0}
        data = (STREAM_MAGIC + _PROTOCOL.encode("started", started)
                + _PROTOCOL.encode("out", b"data") + _PROTOCOL.encode("terminal", terminal))
        assert [frame async for frame in read_stream_frames(_reader_with(data))] == [
            ("started", started), ("out", b"data"), ("terminal", terminal),
        ]
    asyncio.run(check())


def test_framed_transport_preserves_terminal_receipt_when_helper_exits_nonzero():
    async def check():
        process = _FinishedCommand(
            STREAM_MAGIC + _PROTOCOL.encode("terminal", {"state": "finished", "return_code": 0}),
            b"remote helper traceback\n", returncode=2,
        )
        terminal = await follow_framed_command(process, lambda *_: None)
        assert terminal == {"state": "finished", "return_code": 0}
    asyncio.run(check())


@pytest.mark.parametrize("payload", [
    b"null", b"[]", b"42", b'{"missing":"state"}', b'{"state":"invalid"}', b"{invalid",
])
def test_terminal_frame_rejects_invalid_outcomes(payload):
    from kkrunner.remote.stream import _HEADER

    async def check():
        source = _reader_with(STREAM_MAGIC + _HEADER.pack(b"T", 0, len(payload)) + payload)
        with pytest.raises(StreamProtocolError, match="terminal frame|status frame JSON"):
            await read_stream_frames(source).__anext__()
    asyncio.run(check())


def test_invalid_terminal_frame_terminates_observer_and_preserves_error():
    from kkrunner.remote.stream import _HEADER

    async def check():
        payload = b"null"
        process = _FinishedCommand(STREAM_MAGIC + _HEADER.pack(b"T", 0, len(payload)) + payload)
        with pytest.raises(StreamProtocolError, match="Invalid terminal frame outcome"):
            await follow_framed_command(process, lambda *_: None)
        assert process.terminated is False or process.returncode == 0
    asyncio.run(check())


@pytest.mark.parametrize("state", tuple(RunState))
def test_terminal_frame_accepts_every_run_state(state):
    from kkrunner.remote.stream import _HEADER

    async def check():
        payload = ('{"state":"' + state.value + '"}').encode()
        source = _reader_with(STREAM_MAGIC + _HEADER.pack(b"T", 0, len(payload)) + payload)
        assert await read_stream_frames(source).__anext__() == ("terminal", {"state": state.value})
    asyncio.run(check())


def test_frame_header_distinguishes_clean_eof_from_truncation():
    from kkrunner.remote.stream import _HEADER

    async def check():
        complete = STREAM_MAGIC + _PROTOCOL.encode("out", b"data")
        assert [frame async for frame in read_stream_frames(_reader_with(complete))] == [
            ("out", b"data"),
        ]
        header = _HEADER.pack(b"O", 0, 4)
        for size in range(1, len(header)):
            with pytest.raises(StreamProtocolError, match="middle of a frame"):
                await _consume_frames(complete + header[:size])
        with pytest.raises(StreamProtocolError, match="middle of a frame"):
            await _consume_frames(complete + header + b"ab")

    async def _consume_frames(data):
        return [frame async for frame in read_stream_frames(_reader_with(data))]

    asyncio.run(check())


def test_follow_rejects_clean_exit_without_terminal_receipt():
    async def check():
        process = _FinishedCommand(STREAM_MAGIC + _PROTOCOL.encode("out", b"partial"))
        chunks = []
        with pytest.raises(StreamProtocolError, match="without terminal frame"):
            await follow_framed_command(process, lambda data, kind: chunks.append((kind, data)))
        assert chunks == [("out", b"partial")]
    asyncio.run(check())


def test_follow_rejects_data_after_terminal_receipt():
    async def check():
        process = _FinishedCommand(
            STREAM_MAGIC + _PROTOCOL.encode("terminal", {"state": "finished", "return_code": 0})
            + _PROTOCOL.encode("out", b"late"),
        )
        with pytest.raises(StreamProtocolError, match="data after terminal frame"):
            await follow_framed_command(process, lambda *_: None)
    asyncio.run(check())


class _DiagnosticProcess:
    """Subprocess with an independent synthetic SSH diagnostic channel."""

    def __init__(self, process):
        self._process = process
        self.stdin = process.stdin
        self.pid = process.pid
        self.stdout = process.stdout
        self.stderr = _reader_with(b"Warning: Permanently added test host\n")

    @property
    def returncode(self):
        return self._process.returncode

    async def wait(self):
        return await self._process.wait()

    async def communicate(self, input=None):
        stdout, stderr = await self._process.communicate(input)
        return stdout, stderr + await self.stderr.read()

    def terminate(self):
        self._process.terminate()

    def kill(self):
        self._process.kill()


class _DiagnosticTransport(SshTarget):
    def __init__(self):
        super().__init__("loopback", python_command=(sys.executable,))

    def _command(self, argv, cwd=None):
        assert cwd is None
        return tuple(argv)

    async def _start_command(self, argv):
        return _DiagnosticProcess(await super()._start_command(argv))


def test_ssh_diagnostic_is_not_written_into_calculation_output(tmp_path):
    local_root, remote_root = tmp_path / "local", tmp_path / "remote"
    workdir = local_root / "calculation"
    workdir.mkdir(parents=True)
    remote_root.mkdir()
    client = execution_configuration(SupervisedBackend, target=_DiagnosticTransport())
    spec = ExecutionSpec(
        argv=(sys.executable, "-c", "import sys; print('stdout'); print('stderr', file=sys.stderr)"),
        file_plan=FilePlan(
        directory=workdir,
        output_file=workdir / "output.txt",
        error_file=workdir / "output.err",
        mapping=FileMapping(local_root=local_root, remote_root=remote_root),
    ),
    )
    assert configured_run(client, spec, tracked=False).run().return_code == 0
    assert (workdir / "output.txt").read_bytes() == b"stdout\n"
    assert (workdir / "output.err").read_bytes() == b"stderr\n"
    assert b"Permanently added" not in (workdir / "output.txt").read_bytes()
    assert b"Permanently added" not in (workdir / "output.err").read_bytes()


def test_ssh_supervised_observer_attaches_before_live_only_program_launch(tmp_path, monkeypatch):
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "backend-state"))
    local_root, remote_root = tmp_path / "local", tmp_path / "remote"
    workdir = local_root / "calculation"
    workdir.mkdir(parents=True)
    remote_root.mkdir()
    marker = remote_root / "calculation" / "started"

    class NoSecondObserver(_DiagnosticTransport):
        async def follow(self, operation, identity, on_output, **options):
            pytest.fail("New supervised submission must not open another SSH FOLLOW")

    client = execution_configuration(SupervisedBackend, target=NoSecondObserver())
    spec = ExecutionSpec(
        argv=(sys.executable, "-c",
              "from pathlib import Path; import sys; Path('started').touch(); "
              "print('first'); print('warning', file=sys.stderr)"),
        file_plan=FilePlan(directory=workdir, mapping=FileMapping(local_root=local_root, remote_root=remote_root)),
    )
    seen = {"out": [], "err": []}
    run = configured_run(client, spec, tracked=False,
                            output_listener=lambda text, kind: seen[kind].append(text))
    assert run.run().return_code == 0
    assert {kind: "".join(chunks) for kind, chunks in seen.items()} == {
        "out": "first\n", "err": "warning\n",
    }
    assert marker.exists()


def test_ssh_supervised_preflight_failure_reports_no_submission(tmp_path, monkeypatch):
    from kkrunner.backends.contracts import SubmissionNotStarted

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "backend-state"))
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    client = execution_configuration(SupervisedBackend, target=_DiagnosticTransport())
    run = configured_run(client, ExecutionSpec(
        [str(remote / "missing-executable")],
        file_plan=FilePlan(directory=local, mapping=FileMapping(local_root=local, remote_root=remote)),
    ), tracked=False)
    with pytest.raises(SubmissionNotStarted, match="Executable not found"):
        run.submit()
    assert run.backend_id is None


def test_ssh_observer_eof_closes_helper_without_cancelling_detached_job(tmp_path, monkeypatch):
    """EOF alone, without terminating SSH, must release a silent observation."""
    from kkrunner.targets.contracts import Operation
    from kkrunner.targets.implementations.ssh.rpc import operation_command
    from kkrunner.targets.rpc import operation_payload

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "backend-state"))
    gate = tmp_path / "release"
    output = tmp_path / "stdout"
    error = tmp_path / "stderr"

    async def exercise():
        request = {
            "argv": [sys.executable, "-c",
                     "import time; from pathlib import Path\n"
                     "while not Path('release').exists(): time.sleep(.01)\n"
                     "print('finished')"],
            "directory": str(tmp_path), "detached": True,
            "output_file": str(output), "error_file": str(error),
        }
        command = operation_command(
            Operation.for_backend(SupervisedBackend, "stream"),
            python=(sys.executable,), submitting=True,
        )
        process = await asyncio.create_subprocess_exec(
            *command, operation_payload((request,), {}),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        remote_id = None
        frames = read_stream_frames(process.stdout)
        try:
            kind, facts = await asyncio.wait_for(frames.__anext__(), 10)
            assert kind == "started"
            remote_id = facts["remote_id"]
            process.stdin.close()
            # No signal to the helper: closing stdin alone must be sufficient.
            code = await asyncio.wait_for(process.wait(), 5)
            assert code == 0, (await process.stderr.read()).decode(errors="replace")
            from kkrunner.remote.stream import StreamDisconnected
            with pytest.raises(StreamDisconnected):
                await asyncio.wait_for(frames.__anext__(), 5)
            assert SupervisedBackend.status([remote_id])[0]["state"] == "running"
            gate.touch()

            async def finished():
                while True:
                    facts = SupervisedBackend.status([remote_id])[0]
                    if RunState(facts["state"]).is_terminal and not facts.get("output_pending"):
                        return facts
                    await asyncio.sleep(.01)

            facts = await asyncio.wait_for(finished(), 5)
            assert facts["return_code"] == 0
            assert output.read_bytes() == b"finished\n"
        finally:
            gate.touch()
            await frames.aclose()
            if process.returncode is None:
                process.kill()
                await process.wait()
            if remote_id is not None:
                SupervisedBackend.cancel(remote_id)

    asyncio.run(exercise())


def test_supervised_cancel_does_not_contact_ended_process_awaiting_publication(monkeypatch):
    from kkrunner.backends.implementations.supervised import backend

    facts = {"state": "finished", "return_code": 0, "output_pending": True}
    monkeypatch.setattr(backend, "decode_supervised_handle", lambda _: {"kind": "kkrunner"})
    monkeypatch.setattr(backend, "_status", lambda _: facts)
    monkeypatch.setattr(backend.socket, "socket", lambda *args: pytest.fail("No cancellation socket needed"))
    assert SupervisedBackend.cancel("saved") == facts


@pytest.mark.parametrize("reply", [b"", ConnectionResetError(), BrokenPipeError()])
@pytest.mark.parametrize("ended", [True, False])
def test_supervised_cancel_handles_worker_retirement_race(monkeypatch, reply, ended):
    from kkrunner.backends.implementations.supervised import backend

    running = {"state": "running", "return_code": None}
    latest = {"state": "finished", "return_code": 0} if ended else running
    observations = iter((running, latest))
    monkeypatch.setattr(backend, "decode_supervised_handle", lambda _: {
        "kind": "kkrunner", "socket_path": "/unused",
    })
    monkeypatch.setattr(backend, "_status", lambda _: next(observations))

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def settimeout(self, timeout):
            pass

        def connect(self, path):
            pass

        def sendall(self, data):
            pass

        def makefile(self, mode):
            assert mode == "rb"
            return self

        def readline(self, size):
            if isinstance(reply, BaseException):
                raise reply
            return reply

    monkeypatch.setattr(backend.socket, "socket", lambda *args: Connection())
    if ended:
        assert SupervisedBackend.cancel("saved") == latest
    else:
        with pytest.raises(type(reply) if isinstance(reply, BaseException) else RuntimeError):
            SupervisedBackend.cancel("saved")


@pytest.mark.parametrize("diagnostic", [b"", b"SSH connection lost\n"])
def test_failed_framed_observer_reports_transport_diagnostic_once(diagnostic):
    async def check():
        process = _FinishedCommand(
            STREAM_MAGIC + _PROTOCOL.encode("terminal", {"state": "unknown", "return_code": None}),
            diagnostic, returncode=2,
        )
        with pytest.raises(StreamProtocolError) as error:
            await follow_framed_command(process, lambda *_: None)
        expected = "Remote stream helper exited with status 2"
        if diagnostic:
            expected += "; remote transport diagnostic: SSH connection lost"
        assert str(error.value) == expected
        assert process.returncode == 2

    asyncio.run(check())


@pytest.mark.parametrize("accept_start, count", [(False, 1), (True, 1), (True, 2)])
def test_framed_start_callback_is_single_use(accept_start, count):
    started = {"state": "running", "remote_id": "job"}
    terminal = {"state": "finished", "return_code": 0}
    seen = []

    async def check():
        process = _FinishedCommand(
            STREAM_MAGIC + _PROTOCOL.encode("started", started) * count
            + _PROTOCOL.encode("terminal", terminal),
        )
        callback = seen.append if accept_start else None
        if accept_start and count == 1:
            assert await follow_framed_command(process, lambda *_: None, on_started=callback) == terminal
        else:
            with pytest.raises(StreamProtocolError, match="Unexpected execution-start frame"):
                await follow_framed_command(process, lambda *_: None, on_started=callback)

    asyncio.run(check())
    assert seen == ([started] if accept_start else [])


@pytest.mark.parametrize("kind,offset", [("out", 12), ("terminal", 0), ("started", 0)])
def test_shared_frame_decoder_accepts_portable_encoder(kind, offset):
    from kkrunner.remote.stream import read_frames

    payload = b"data" if kind == "out" else {"state": "running" if kind == "started" else "finished"}

    async def check():
        source = _reader_with(STREAM_MAGIC + _PROTOCOL.encode(kind, payload, offset=offset))
        assert [item async for item in read_frames(source)] == [(kind, offset, payload)]

    asyncio.run(check())


def test_ssh_invocation_rejects_source_offsets():
    async def check():
        with pytest.raises(StreamProtocolError, match="Unexpected remote stream offset"):
            await read_stream_frames(_reader_with(
                STREAM_MAGIC + _PROTOCOL.encode("out", b"data", offset=4),
            )).__anext__()

    asyncio.run(check())

@pytest.mark.parametrize("output_fails", [False, True])
def test_framed_observer_preserves_reader_error_precedence(output_fails):
    class FailedDiagnostics:
        async def read(self, size):
            raise OSError("diagnostic reader failed")

    async def check():
        process = _FinishedCommand(
            STREAM_MAGIC + _PROTOCOL.encode("out", b"data")
            + _PROTOCOL.encode("terminal", {"state": "finished", "return_code": 0}),
        )
        process.stderr = FailedDiagnostics()

        def output(*args):
            if output_fails:
                raise ValueError("output receiver failed")

        error = ValueError if output_fails else OSError
        message = "output receiver failed" if output_fails else "diagnostic reader failed"
        with pytest.raises(error, match=message):
            await follow_framed_command(process, output)
        assert process.returncode == 0

    asyncio.run(check())


@pytest.mark.parametrize("already_closed", [False, True])
@pytest.mark.parametrize("cancel_cleanup", [False, True])
def test_framed_cleanup_reaps_process_without_repeating_eof_grace(
    monkeypatch, already_closed, cancel_cleanup,
):
    async def check():
        from types import SimpleNamespace

        entered = asyncio.Event()
        stopped = asyncio.Event()
        signals = []
        closed = already_closed

        def close():
            nonlocal closed
            assert not closed
            closed = True
            signals.append("eof")

        async def process_wait():
            entered.set()
            await stopped.wait()
            signals.append("reaped")
            return -9

        def terminate():
            signals.append("terminate")

        def kill():
            signals.append("kill")
            stopped.set()

        process = SimpleNamespace(
            stdin=SimpleNamespace(is_closing=lambda: closed, close=close),
            stdout=asyncio.StreamReader(), stderr=asyncio.StreamReader(),
            wait=process_wait, terminate=terminate, kill=kill,
        )
        original = asyncio.wait
        timeouts = []

        async def controlled_wait(tasks, **options):
            if "timeout" not in options:
                return await original(tasks, **options)
            assert len(tasks) == 1
            timeouts.append(options["timeout"])
            if cancel_cleanup:
                raise asyncio.CancelledError
            # Deterministically simulate expiration without sleeping.
            return await original(tasks, timeout=0)

        monkeypatch.setattr(asyncio, "wait", controlled_wait)
        observer = asyncio.create_task(follow_framed_command(process, lambda *_: None))
        await entered.wait()
        observer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await observer

        assert signals == (
            ([] if already_closed else ["eof"])
            + ([] if cancel_cleanup and not already_closed else ["terminate"])
            + ["kill", "reaped"]
        )
        assert len(timeouts) == (1 if already_closed or cancel_cleanup else 2)

    asyncio.run(check())


def test_completed_uncontrolled_framed_call_closes_stdin():
    async def check():
        from types import SimpleNamespace

        process = _FinishedCommand(
            STREAM_MAGIC + _PROTOCOL.encode("terminal", {"state": "finished"}),
        )
        closed = []
        process.stdin = SimpleNamespace(
            is_closing=lambda: bool(closed), close=lambda: closed.append(True),
        )
        assert await follow_framed_command(process, lambda *_: None) == {"state": "finished"}
        assert closed == [True]

    asyncio.run(check())


@pytest.mark.parametrize("failure", ["eof", "diagnostics", "trailing"])
def test_call_publishes_native_receipt_before_ssh_cleanup(failure, caplog):
    """The transport task may still be reading EOF after the calculation ended."""
    from kkrunner.targets.implementations.ssh.follow import open_framed_call

    async def check():
        terminal = {"state": "finished", "return_code": 0}
        process = _FinishedCommand(b"")
        process.stdout = asyncio.StreamReader()
        process.stderr = asyncio.StreamReader()
        call = open_framed_call(process, lambda *_: None, submitting=False)
        process.stdout.feed_data(STREAM_MAGIC + _PROTOCOL.encode("terminal", terminal))
        assert await asyncio.wait_for(call.wait(), 1) == terminal
        assert not call._task.done()
        if failure == "trailing":
            process.stdout.feed_data(b"unexpected trailing bytes")
        elif failure == "diagnostics":
            process.stderr.set_exception(OSError("diagnostic reader failed"))
        process.stdout.feed_eof()
        if failure != "diagnostics":
            process.stderr.feed_eof()
        await call.close()
        assert await call.wait() == terminal
        if failure != "eof":
            assert "Transport failed after response" in caplog.text

    asyncio.run(check())


def test_ssh_receiver_failure_keeps_control_and_receipt_channel_open():
    from kkrunner.client.output import OutputObservers
    from kkrunner.targets.implementations.ssh.follow import open_framed_call

    async def check():
        commands = []
        rejected = asyncio.Event()

        class Control:
            closed = False

            def write(self, data):
                commands.append(data)

            async def drain(self):
                pass

            def is_closing(self):
                return self.closed

            def close(self):
                self.closed = True

        process = _FinishedCommand(b"")
        process.stdin = Control()
        process.stdout = asyncio.StreamReader()

        def output(data, kind):
            rejected.set()
            raise OSError("receiver failed")

        call = open_framed_call(process, output, submitting=False)
        listener = lambda *_: None
        subscription = OutputObservers(listener)
        waiter = asyncio.create_task(call.wait(subscription))
        try:
            process.stdout.feed_data(STREAM_MAGIC + _PROTOCOL.encode("out", b"first"))
            await asyncio.wait_for(rejected.wait(), 2)
            assert commands == [b"unfollow\n"]
            assert not process.stdin.closed
            assert not call._task.done()
            # A change in the requested subscription must not re-enable the
            # failed receiver or send a duplicate unfollow.
            subscription.remove(listener)
            subscription.add(listener)
            await asyncio.sleep(0)
            assert commands == [b"unfollow\n"]
            await call.cancel()
            assert commands == [b"unfollow\n", b"cancel\n"]
            process.stdout.feed_data(_PROTOCOL.encode("terminal", {"state": "cancelled", "return_code": -15}))
            process.stdout.feed_eof()
            assert await asyncio.wait_for(waiter, 2) == {
                "state": "cancelled", "return_code": -15, "output_error": "receiver failed",
            }
        finally:
            process.stdout.feed_eof()
            await call.close()
            if not waiter.done():
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)

    asyncio.run(check())


def test_ssh_forwards_the_entire_producer_stream_without_interpreting_it():
    """A portable invocation can forward even bytes it cannot decode."""
    from kkrunner.remote.stream import read_frames
    from kkrunner.support.decorators import portable
    from kkrunner.targets.contracts import Operation
    from kkrunner.targets.implementations.ssh.rpc import operation_command
    from kkrunner.targets.rpc import operation_payload

    @portable
    async def operation(data, *, stdout, stderr, control):
        import asyncio
        source = asyncio.StreamReader()
        source.feed_data(bytes.fromhex(data))
        source.feed_eof()
        await control.forward_stream(source, {"offsets": {"out": 7}, "live": []})

    # Deliberately invalid producer content: the transport must not parse it.
    raw = STREAM_MAGIC + b"uninterpreted bytes"
    async def check():
        command = operation_command(Operation.standalone(operation),
                                    python=(sys.executable,), submitting=False)
        process = await asyncio.create_subprocess_exec(
            *command, operation_payload((raw.hex(),), {}),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        output, diagnostics = await asyncio.wait_for(process.communicate(), 5)
        assert process.returncode == 0, diagnostics
        source = _reader_with(output)
        assert [frame async for frame in read_frames(source)] == [
            ("relay", 0, {"offsets": {"out": 7}, "live": []}),
        ]
        assert await source.read() == raw

    asyncio.run(check())


@pytest.mark.parametrize("partial", [False, True])
def test_forwarded_stream_loss_reports_only_delivered_source_offsets(partial):
    from kkrunner.remote.stream import StreamDisconnected

    wire = (STREAM_MAGIC + _PROTOCOL.encode("relay", {"offsets": {"out": 7}, "live": []})
            + STREAM_MAGIC + _PROTOCOL.encode("out", b"first", offset=7))
    if partial:
        wire += _PROTOCOL.encode("out", b"second", offset=12)[:-2]

    async def check():
        frames = read_stream_frames(_reader_with(wire))
        assert await anext(frames) == ("out", b"first")
        with pytest.raises(StreamDisconnected) as lost:
            await anext(frames)
        assert lost.value.offsets == {"out": 12}

    asyncio.run(check())


def test_forwarded_stream_validates_source_offsets_at_receiver():
    wire = (STREAM_MAGIC + _PROTOCOL.encode("relay", {"offsets": {"out": 7}, "live": []})
            + STREAM_MAGIC + _PROTOCOL.encode("out", b"wrong", offset=8))
    async def check():
        with pytest.raises(StreamProtocolError, match="offset mismatch"):
            await anext(read_stream_frames(_reader_with(wire)))

    asyncio.run(check())


@pytest.mark.parametrize("receiver_fails", [False, True])
def test_ssh_recovers_lost_producer_at_the_receiver_cursor(tmp_path, monkeypatch, receiver_fails):
    """Disconnect a real socket mid-frame after one complete output chunk."""
    import os
    import tempfile
    from types import SimpleNamespace
    from kkrunner.backends.implementations.supervised.mailbox import publish_state
    from kkrunner.backends.support.messages import status_reply
    from kkrunner.client.backend_execution import follow_native
    from kkrunner.remote.handles import encode_handle
    from kkrunner.support.process_identity import ProcessIdentity

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "backend-state"))
    output = tmp_path / "out"
    output.write_bytes(b"firstsecond")
    receipt_id = "a" * 32
    publish_state(receipt_id, status_reply(RunState.FINISHED, 0))

    async def send(reader, writer):
        try:
            assert await reader.readline()
            writer.write(STREAM_MAGIC + _PROTOCOL.encode("out", b"first", offset=0)
                         + _PROTOCOL.encode("out", b"second", offset=5)[:-2])
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async def check(path):
        remote_id = encode_handle("kkrunner", {
            "identity": ProcessIdentity.read(os.getpid()).to_dict(),
            "receipt_id": receipt_id, "socket_path": path,
        })
        config = execution_configuration(SupervisedBackend, target=_DiagnosticTransport())
        execution = SimpleNamespace(backend=config.backend, target=config.target, backend_id=remote_id)
        chunks = []

        def receive(data, kind):
            assert kind == "out"
            chunks.append(data)
            if receiver_fails:
                raise OSError("receiver failed")

        async with await asyncio.start_unix_server(send, path):
            facts = await asyncio.wait_for(follow_native(
                execution, receive, subscription=None, stdout_path=str(output),
                stderr_path=None, stdout_offset=0, stderr_offset=None,
            ), 15)
        assert facts["state"] == "finished"
        assert facts["return_code"] == 0
        if receiver_fails:
            assert chunks == [b"first"]
            assert facts["output_error"] == "receiver failed"
        else:
            assert b"".join(chunks) == b"firstsecond"
            assert facts["output_drained"] is True

    with tempfile.TemporaryDirectory(prefix="kkrunner-relay-") as directory:
        asyncio.run(check(os.path.join(directory, "socket")))
