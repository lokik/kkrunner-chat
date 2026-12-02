"""Framed FOLLOW transport keeps native output and SSH diagnostics separate."""

from kkrunner.backends.contracts import decode_reply
from tests._helpers import execution_configuration, configured_run, read_frames

import asyncio
import sys

import pytest

from kkrunner import ExecutionSpec, Run
from kkrunner.backends import SupervisedBackend
from kkrunner.targets import SshTarget
from kkrunner.files import FileMapping
from kkrunner.targets.implementations.ssh.follow import follow_framed_command, open_framed_call
from kkrunner.execution import RunState
from kkrunner.backends.contracts import ObservationUnavailable
from kkrunner.remote.stream import (
    STREAM_MAGIC, StreamProtocolError, receive_frames, stream_protocol,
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


async def observe_command(process, on_output):
    from kkrunner.targets import Target

    class CommandTarget(Target):
        async def open_call(self, operation, identity, on_output, **options):
            return open_framed_call(process, on_output, **options)

    return await CommandTarget().follow(None, None, on_output)


def test_framed_transport_delivers_distinct_channels_without_diagnostic_leak():
    async def check():
        process = _FinishedCommand(
            STREAM_MAGIC + _PROTOCOL.encode("out", b"stdout\n")
            + _PROTOCOL.encode("err", b"stderr\n")
            + _PROTOCOL.encode("terminal", {"state": "finished", "return_code": 0}),
            b"Warning: transport diagnostic\n",
        )
        chunks = []
        terminal = await observe_command(process, lambda chunk, kind, offset: chunks.append((kind, chunk)))
        assert chunks == [("out", b"stdout\n"), ("err", b"stderr\n")]
        assert terminal == decode_reply({"state": "finished", "return_code": 0})
    asyncio.run(check())


def test_started_frame_does_not_end_the_stream():
    async def check():
        started = {"state": "running", "remote_id": "job"}
        terminal = {"state": "finished", "return_code": 0}
        data = (STREAM_MAGIC + _PROTOCOL.encode("started", started)
                + _PROTOCOL.encode("out", b"data") + _PROTOCOL.encode("terminal", terminal))
        assert [frame async for frame in read_frames(_reader_with(data))] == [
            ("started", 0, started), ("out", None, b"data"), ("terminal", 0, terminal),
        ]
    asyncio.run(check())


def test_framed_transport_preserves_terminal_receipt_when_helper_exits_nonzero():
    async def check():
        process = _FinishedCommand(
            STREAM_MAGIC + _PROTOCOL.encode("terminal", {"state": "finished", "return_code": 0}),
            b"remote helper traceback\n", returncode=2,
        )
        terminal = await observe_command(process, lambda *_: None)
        assert terminal == decode_reply({"state": "finished", "return_code": 0})
    asyncio.run(check())


@pytest.mark.parametrize("payload", [
    b"null", b"[]", b"42", b'{"output_drained":true}', b'{"state":"invalid"}',
    b'{"state":"submitting"}', b'{"state":"finished","return_code":"0"}', b"{invalid",
])
def test_invocation_rejects_invalid_terminal_facts(payload):
    from kkrunner.remote.stream import _HEADER

    async def check():
        process = _FinishedCommand(STREAM_MAGIC + _HEADER.pack(b"T", 0, len(payload)) + payload)
        with pytest.raises(StreamProtocolError, match="terminal frame|status frame JSON"):
            await observe_command(process, lambda *_: None)

    asyncio.run(check())


def test_frame_header_distinguishes_clean_eof_from_truncation():
    from kkrunner.remote.stream import _HEADER

    async def check():
        complete = STREAM_MAGIC + _PROTOCOL.encode("out", b"data")
        assert [frame async for frame in read_frames(_reader_with(complete))] == [
            ("out", None, b"data"),
        ]
        header = _HEADER.pack(b"O", 0, 4)
        for size in range(1, len(header)):
            with pytest.raises(ObservationUnavailable, match="middle of a frame"):
                await _consume_frames(complete + header[:size])
        with pytest.raises(ObservationUnavailable, match="middle of a frame"):
            await _consume_frames(complete + header + b"ab")

    async def _consume_frames(data):
        async def emit(*args, **kwargs):
            pass
        await receive_frames(_reader_with(data), emit)

    asyncio.run(check())


def test_follow_rejects_clean_exit_without_terminal_receipt():
    async def check():
        process = _FinishedCommand(STREAM_MAGIC + _PROTOCOL.encode("out", b"partial"))
        chunks = []
        with pytest.raises(ObservationUnavailable, match="without terminal frame"):
            await observe_command(process, lambda data, kind, offset: chunks.append((kind, data)))
        assert chunks == [("out", b"partial")]
    asyncio.run(check())


def test_follow_rejects_data_after_terminal_receipt():
    async def check():
        process = _FinishedCommand(
            STREAM_MAGIC + _PROTOCOL.encode("terminal", {"state": "finished", "return_code": 0})
            + _PROTOCOL.encode("out", b"late"),
        )
        call = open_framed_call(process, lambda *_: None, submitting=False)
        try:
            assert await call.wait() == decode_reply({"state": "finished", "return_code": 0})
            with pytest.raises(StreamProtocolError, match="data after terminal frame"):
                await call._task
        finally:
            await call.close()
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
    spec = ExecutionSpec.from_declarations(
        argv=(sys.executable, "-c", "import sys; print('stdout'); print('stderr', file=sys.stderr)"),
        directory=workdir,
        output_file=workdir / "output.txt",
        error_file=workdir / "output.err",
        mapping=FileMapping(local_root=local_root, remote_root=remote_root),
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
    spec = ExecutionSpec.from_declarations(
        argv=(sys.executable, "-c",
              "from pathlib import Path; import sys; Path('started').touch(); "
              "print('first'); print('warning', file=sys.stderr)"),directory=workdir, mapping=FileMapping(local_root=local_root, remote_root=remote_root))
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
    run = configured_run(client, ExecutionSpec.from_declarations(
        [str(remote / "missing-executable")],directory=local, mapping=FileMapping(local_root=local, remote_root=remote)), tracked=False)
    with pytest.raises(SubmissionNotStarted, match="Executable not found"):
        run.submit()
    assert run.backend_id is None


def test_ssh_observer_eof_closes_helper_without_cancelling_detached_job(tmp_path, monkeypatch):
    """EOF alone, without terminating SSH, must release a silent observation."""
    from kkrunner.targets.contracts import Operation
    from kkrunner.targets.implementations.ssh.rpc import live_payload, operation_command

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
            python=(sys.executable,),
        )
        process = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        process.stdin.write(live_payload((request,), {}))
        remote_id = None
        frames = read_frames(process.stdout)
        try:
            kind, _, facts = await asyncio.wait_for(frames.__anext__(), 10)
            assert kind == "started"
            remote_id = facts["remote_id"]
            process.stdin.close()
            # No signal to the helper: closing stdin alone must be sufficient.
            code = await asyncio.wait_for(process.wait(), 5)
            assert code == 0, (await process.stderr.read()).decode(errors="replace")
            # EOF retires the observer; it is not a native terminal receipt.
            assert [frame async for frame in frames] == []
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
            await observe_command(process, lambda *_: None)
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
        call = open_framed_call(process, lambda *_: None, submitting=accept_start)
        try:
            if accept_start:
                seen.append(await call.wait(acceptance=True))
            if accept_start and count == 1:
                assert await call.wait() == decode_reply(terminal)
            else:
                with pytest.raises(StreamProtocolError, match="Unexpected execution-start frame"):
                    await call.wait()
        finally:
            await call.close()

    asyncio.run(check())
    assert seen == ([(started, None)] if accept_start else [])


@pytest.mark.parametrize("kind,offset", [("out", 12), ("terminal", 0), ("started", 0)])
def test_shared_frame_decoder_accepts_portable_encoder(kind, offset):
    from tests._helpers import read_frames

    payload = b"data" if kind == "out" else {"state": "running" if kind == "started" else "finished"}

    async def check():
        source = _reader_with(STREAM_MAGIC + _PROTOCOL.encode(kind, payload, offset=offset))
        assert [item async for item in read_frames(source)] == [(kind, offset, payload)]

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

        async def output(kind, data, *, offset=None):
            if kind == "out" and output_fails:
                raise ValueError("output receiver failed")

        error = ValueError if output_fails else OSError
        message = "output receiver failed" if output_fails else "diagnostic reader failed"
        with pytest.raises(error, match=message):
            await follow_framed_command(process, output)
        assert process.returncode == 0

    asyncio.run(check())


@pytest.mark.parametrize("already_closed, cancel_cleanup", [
    (False, False), (False, True), (True, False),
])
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

        def kill():
            signals.append("kill")
            stopped.set()

        process = SimpleNamespace(
            stdin=SimpleNamespace(is_closing=lambda: closed, close=close),
            stdout=asyncio.StreamReader(), stderr=asyncio.StreamReader(),
            wait=process_wait, kill=kill,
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
            + ["kill", "reaped"]
        )
        assert len(timeouts) == (0 if already_closed else 1)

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
        assert await observe_command(process, lambda *_: None) == decode_reply({"state": "finished"})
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
        assert await asyncio.wait_for(call.wait(), 1) == decode_reply(terminal)
        assert not call._task.done()
        if failure == "trailing":
            process.stdout.feed_data(b"unexpected trailing bytes")
        elif failure == "diagnostics":
            process.stderr.set_exception(OSError("diagnostic reader failed"))
        process.stdout.feed_eof()
        if failure != "diagnostics":
            process.stderr.feed_eof()
        await call.close()
        assert await call.wait() == decode_reply(terminal)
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

        def output(data, kind, offset):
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
            assert await asyncio.wait_for(waiter, 2) == decode_reply({
                "state": "cancelled", "return_code": -15, "output_error": "receiver failed",
            })
        finally:
            process.stdout.feed_eof()
            await call.close()
            if not waiter.done():
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)

    asyncio.run(check())


def test_ssh_copies_producer_body_without_interpreting_it():
    """A producer channel can carry bytes unknown to the transport."""
    from kkrunner.support.decorators import portable
    from kkrunner.targets.contracts import Operation, framed_operation
    from kkrunner.targets.implementations.ssh.rpc import live_payload, operation_command

    @portable
    @framed_operation
    async def source(data, *, write, control, **options):
        import asyncio

        pending = asyncio.create_task(write(bytes.fromhex(data)))
        try:
            command = await control.readline()
            assert not pending.done(), "The blocked write must not block control reception"
            # Signal that the control was processed even while stdout is full.
            import sys
            print("control received", file=sys.stderr, flush=True)
            await pending
            await write(command)
        finally:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)

    raw = b"uninterpreted producer body" * 100000
    async def check():
        command = operation_command(Operation.standalone(source),
                                    python=(sys.executable,))
        process = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            process.stdin.write(live_payload((raw.hex(),), {}))
            await asyncio.wait_for(process.stdin.drain(), 5)
            first = await asyncio.wait_for(process.stdout.read(1), 5)
            process.stdin.write(b"control\n")
            await process.stdin.drain()
            assert await asyncio.wait_for(process.stderr.readline(), 5) == b"control received\n"
            output, diagnostics = await asyncio.wait_for(process.communicate(), 5)
            assert process.returncode == 0, diagnostics
            assert first + output == raw + b"control\n"
        finally:
            if process.returncode is None:
                process.kill()
                await process.communicate()

    asyncio.run(check())


def test_ssh_producer_owns_output_disconnect():
    import subprocess
    from kkrunner.support.decorators import portable
    from kkrunner.targets.contracts import Operation, framed_operation
    from kkrunner.targets.implementations.ssh.rpc import live_payload, operation_command

    @portable
    @framed_operation
    async def source(*, write, control):
        import sys

        await control.readline()
        try:
            await write(b"x" * 2000000)
        except OSError:
            print("handled disconnect", file=sys.stderr, flush=True)

    command = operation_command(Operation.standalone(source), python=(sys.executable,))
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as process:
        try:
            process.stdout.close()
            process.stdin.write(live_payload((), {}) + b"go\n")
            process.stdin.flush()
            assert process.wait(timeout=5) == 0
            assert process.stderr.read() == b"handled disconnect\n"
        finally:
            if process.poll() is None:
                process.kill()


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("scenario", ["named", "partial", "mixed", "no_greeting", "greeting_only", "terminal", "running", "receiver_fails"])
def test_disconnected_producer_recovers_only_available_output(tmp_path, monkeypatch, remote, scenario):
    """The same recovery contract must hold for a socket and the SSH byte relay."""
    import os
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace
    from kkrunner.backends.implementations.supervised.mailbox import publish_state
    from kkrunner.backends.support.messages import status_reply
    from kkrunner.client.backend_execution import follow_saved_execution
    from kkrunner.remote.handles import encode_handle
    from kkrunner.support.process_identity import ProcessIdentity
    from kkrunner.targets import LocalTarget

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "backend-state"))
    output = tmp_path / "out"
    output.write_bytes(b"saved" if scenario == "mixed" else b"firstsecond")
    receipt_id = "a" * 32
    state = RunState.RUNNING if scenario == "running" else RunState.FINISHED
    publish_state(receipt_id, status_reply(state, None if state == RunState.RUNNING else 0))
    first = STREAM_MAGIC + _PROTOCOL.encode("out", b"first", offset=0)
    wire = {
        "named": first,
        "partial": first + _PROTOCOL.encode("out", b"second", offset=5)[:-2],
        "mixed": (STREAM_MAGIC + _PROTOCOL.encode("err", b"live", offset=10)
                  + _PROTOCOL.encode("err", b"later", offset=20)),
        "no_greeting": b"",
        "greeting_only": STREAM_MAGIC,
        "terminal": first + _PROTOCOL.encode("terminal", {"state": "finished", "return_code": 0, "output_drained": False}),
        "running": first,
        "receiver_fails": first,
    }[scenario]

    async def check(path):
        remote_id = encode_handle("kkrunner", {
            "identity": ProcessIdentity.read(os.getpid()).to_dict(),
            "receipt_id": receipt_id, "socket_path": path,
        })
        execution = SimpleNamespace(backend=SimpleNamespace(implementation=SupervisedBackend, name="kkrunner"),
                                    target=_DiagnosticTransport() if remote else LocalTarget(),
                                    backend_id=remote_id, available=True)
        chunks = {"out": [], "err": []}

        async def send(reader, writer):
            try:
                assert await reader.readline()
                writer.write(wire)
                await writer.drain()
            finally:
                server.close()
                Path(path).unlink(missing_ok=True)
                writer.close()
                await writer.wait_closed()

        def receive(data, kind):
            if scenario == "receiver_fails":
                raise OSError("receiver failed")
            chunks[kind].append(data)

        options = dict(stdout_path=str(output), stderr_path=None,
                       stdout_offset=0, stderr_offset=None)
        async with await asyncio.start_unix_server(send, path) as server:
            observation = asyncio.to_thread(follow_saved_execution, execution, receive,
                                            follow_options=options)
            if scenario == "running":
                with pytest.raises(ObservationUnavailable):
                    await asyncio.wait_for(observation, 15)
                assert chunks["out"] == [b"first"]
                return
            if scenario == "receiver_fails":
                with pytest.raises(OSError, match="receiver failed"):
                    await asyncio.wait_for(observation, 15)
                assert options["stdout_offset"] == 0
                return
            facts = await asyncio.wait_for(observation, 15)
        assert facts["state"] == "finished"
        assert facts["return_code"] == 0
        if scenario == "mixed":
            assert b"".join(chunks["out"]) == b"saved"
            assert b"".join(chunks["err"]) == b"livelater"
            assert options["stderr_offset"] == 25
            assert "Live-only output cannot be recovered" in facts["output_error"]
        else:
            assert b"".join(chunks["out"]) == b"firstsecond"
            assert facts["output_drained"] is True
            assert options["stdout_offset"] == 11

    with tempfile.TemporaryDirectory(prefix="kkrunner-stream-") as directory:
        asyncio.run(check(os.path.join(directory, "socket")))
