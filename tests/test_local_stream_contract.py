"""Direct local streams, cancellation and immutable declarations."""

from tests._helpers import async_test
from tests._helpers import capture_stream

import asyncio
import os
import signal
import sys

import pytest

from kkrunner.backends import DirectBackend


@async_test
async def test_attached_direct_short_producer_write_reports_file_error(tmp_path):
    import io

    class ShortSink(io.BytesIO):
        def write(self, data):
            return super().write(data[:1])

    producer = ShortSink()
    observed = io.BytesIO()
    facts = await asyncio.wait_for(capture_stream(DirectBackend.stream,
        {"directory": str(tmp_path), "argv": [sys.executable, "-c", "print('output')"],
         "detached": False},
        stdout=observed, stderr=io.BytesIO(), control=asyncio.StreamReader(),
        files={"out": producer},
    ), 5)
    assert facts["state"] in ("finished", "failed")
    assert facts["return_code"] is not None
    assert facts["file_error"] == "Failed to write process output: Incomplete process output write"
    assert "output_error" not in facts
    assert producer.getvalue() == b"o"
    assert observed.getvalue() == b""


@pytest.mark.parametrize("exit_code, interruption", [(0, "cancel"), (7, "delivery_failure"), (7, "retire")])
@async_test
async def test_direct_late_cancel_during_output_drain_preserves_native_exit(tmp_path, monkeypatch, exit_code, interruption):
    from io import BytesIO
    from kkrunner.backends.implementations.direct import backend

    path = tmp_path / "out"
    before = (os.getcwd(), sys.stdout, sys.stderr, os.get_blocking(1), os.get_blocking(2))
    entered, release, cancel_read = asyncio.Event(), asyncio.Event(), asyncio.Event()
    confirmed = asyncio.Event()
    original = backend.collect_piped_process

    async def collect(*args, on_exit, **kwargs):
        def observed(facts):
            on_exit(facts)
            confirmed.set()

        return await original(*args, on_exit=observed, **kwargs)

    monkeypatch.setattr(backend, "collect_piped_process", collect)

    class Sink(BytesIO):
        async def write(self, data):
            assert path.read_bytes() == self.getvalue() + data
            entered.set()
            await release.wait()
            if interruption == "delivery_failure":
                raise OSError("receiver unavailable")
            return super().write(data)

    class Control(asyncio.StreamReader):
        async def readline(self):
            line = await super().readline()
            if line == b"cancel\n":
                cancel_read.set()
            return line

    sink, control = Sink(), Control()
    task = asyncio.create_task(capture_stream(DirectBackend.stream,
        {"directory": str(tmp_path), "argv": [sys.executable, "-c",
         f"print('output'); raise SystemExit({exit_code})"], "detached": False,
         "output_file": str(path)},
        stdout=sink, stderr=BytesIO(), control=control,
    ))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        await asyncio.wait_for(confirmed.wait(), 5)
        if interruption == "retire":
            task.cancel()
        else:
            control.feed_data(b"cancel\n")
            await asyncio.wait_for(cancel_read.wait(), 5)
            release.set()
        facts = await asyncio.wait_for(task, 5)
        assert facts["state"] == ("finished" if exit_code == 0 else "failed")
        assert facts["return_code"] == exit_code
        assert sink.getvalue() == (b"output\n" if interruption == "cancel" else b"")
        if interruption == "retire":
            assert facts["file_error"]
            assert facts["output_error"]
            assert not facts.get("output_pending")
        else:
            assert "file_error" not in facts
            assert facts.get("output_error") == ("receiver unavailable" if interruption == "delivery_failure" else None)
        assert path.read_bytes() == b"output\n"
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert (os.getcwd(), sys.stdout, sys.stderr, os.get_blocking(1), os.get_blocking(2)) == before


@pytest.mark.parametrize("stop", ["cancel", "eof", "acceptance_failure", "descendant"])
@async_test
async def test_attached_direct_retires_owned_process_on_stop(tmp_path, monkeypatch, stop):
    from io import BytesIO
    from kkrunner.backends.implementations.direct import backend

    ready = asyncio.Event()
    control = asyncio.StreamReader()
    children = []
    original = backend.start_piped_process

    async def record_spawn(*args, **kwargs):
        child, exited = await original(*args, **kwargs)
        children.append((child, exited))
        if stop == "descendant":
            ready.set()
        return child, exited

    monkeypatch.setattr(backend, "start_piped_process", record_spawn)

    class Sink(BytesIO):
        def write(self, data):
            ready.set()
            return super().write(data)

    def accepted(facts):
        if stop == "acceptance_failure":
            raise OSError("acceptance failed")

    program = ("import subprocess, sys; subprocess.Popen([sys.executable, '-c', "
               "'import time; time.sleep(30)'])" if stop == "descendant"
               else "import time; print('ready'); time.sleep(30)")
    task = asyncio.create_task(capture_stream(DirectBackend.stream,
        {"directory": str(tmp_path), "argv": [sys.executable, "-u", "-c", program], "detached": False},
        stdout=Sink(), stderr=BytesIO(), control=control, started=accepted,
    ))
    try:
        if stop != "acceptance_failure":
            await asyncio.wait_for(ready.wait(), 5)
            if stop == "descendant":
                await asyncio.wait_for(asyncio.shield(children[0][1]), 5)
                assert children[0][0].returncode == 0
            if stop == "cancel":
                control.feed_data(b"cancel\n")
            else:
                control.feed_eof()
        facts = await asyncio.wait_for(task, 5)
        assert facts["state"] == {"cancel": "cancelled", "descendant": "finished"}.get(stop, "failed")
        child, exited = children[0]
        assert exited.done() and child.returncode is not None
        if stop == "acceptance_failure":
            assert facts["error"] == "acceptance failed" and facts["remote_id"]
        else:
            assert facts["return_code"] == (0 if stop == "descendant" else -signal.SIGTERM)
        if stop == "descendant":
            assert not facts.get("output_pending")
        with pytest.raises(ProcessLookupError):
            os.kill(child.pid, 0)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("detached, borrowed", [(False, False), (True, False), (True, True)])
@async_test
async def test_direct_retires_only_owned_launch_descriptors(tmp_path, monkeypatch, detached, borrowed):
    import io
    from contextlib import ExitStack
    from kkrunner.backends.implementations.direct import backend

    input_path, output_path = tmp_path / "input", tmp_path / "output"
    input_path.write_bytes(b"payload")
    opened_inputs, opened_outputs = [], []
    original_output = backend.open_new_output
    original_open = open

    def track_input(path, *args, **kwargs):
        handle = original_open(path, *args, **kwargs)
        opened_inputs.append(handle)
        return handle

    def track_output(path, *args, **kwargs):
        handle = original_output(path, *args, **kwargs)
        opened_outputs.append(handle)
        return handle

    monkeypatch.setattr(backend, "open", track_input, raising=False)
    monkeypatch.setattr(backend, "open_new_output", track_output)

    with ExitStack() as owner:
        stdin = owner.enter_context(open(input_path, "rb")) if borrowed else None
        output = owner.enter_context(open(output_path, "wb")) if borrowed else None

        def accepted(facts):
            assert facts["state"] == "running"
            if borrowed:
                assert not stdin.closed and not output.closed
                assert not opened_inputs and not opened_outputs
            else:
                source, = opened_inputs
                sink, = opened_outputs
                assert source.closed
                assert sink.closed is detached

        stdout = io.BytesIO()
        commands, reads = asyncio.Queue(), asyncio.Queue()

        class Control:
            async def readline(self):
                reads.put_nowait(None)
                return await commands.get()

        program = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read()); sys.stdout.flush()"
        if not detached:
            program += ("\nimport time; from pathlib import Path\n"
                        "for name in ('second', 'third'):\n"
                        "    while not Path(name).exists(): time.sleep(.01)\n"
                        "    print(name, flush=True)")
        task = asyncio.create_task(capture_stream(DirectBackend.stream,
            {"directory": str(tmp_path), "argv": [sys.executable, "-c", program],
             "stdin": str(input_path), "output_file": str(output_path), "detached": detached},
            stdin=stdin, files={"out": output} if borrowed else None,
            stdout=stdout, stderr=io.BytesIO(), control=asyncio.StreamReader() if detached else Control(),
            started=accepted, output=detached,
        ))

        async def await_output(expected, delivered):
            while not output_path.exists() or output_path.read_bytes() != expected or stdout.getvalue() != delivered:
                await asyncio.sleep(.01)

        try:
            if not detached:
                await asyncio.wait_for(reads.get(), 5)
                await asyncio.wait_for(await_output(b"payload", b""), 5)
                commands.put_nowait(b"follow\n")
                await asyncio.wait_for(reads.get(), 5)
                (tmp_path / "second").touch()
                await asyncio.wait_for(await_output(b"payloadsecond\n", b"second\n"), 5)
                commands.put_nowait(b"unfollow\n")
                await asyncio.wait_for(reads.get(), 5)
                (tmp_path / "third").touch()
            facts = await asyncio.wait_for(task, 5)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        assert facts["state"] == "finished", facts
        assert facts["return_code"] == 0
        assert "remote_id" not in facts and "mpi_warning" not in facts
        assert facts["output_drained"] is True
        assert stdout.getvalue() == (b"payload" if detached else b"second\n")
        if borrowed:
            assert not stdin.closed and not output.closed
        else:
            assert all(handle.closed for handle in opened_inputs + opened_outputs)
    assert output_path.read_bytes() == (b"payload" if detached else b"payloadsecond\nthird\n")


@pytest.mark.parametrize("retire, failure", [
    ("eof", None), ("cancel", None), (None, "running"), (None, "exited"),
])
@async_test
async def test_detached_direct_explicit_stop_settlement(tmp_path, monkeypatch, retire, failure):
    from io import BytesIO
    from kkrunner.backends.implementations.direct import backend

    ready, stopping, release, retired, exited = (asyncio.Event() for _ in range(5))
    exit_file = tmp_path / "exit"
    original_stop = backend.stop_process_group
    original_wait = backend.wait_detached_process
    original_observe = backend.controlled_named_files
    children = []
    control = asyncio.StreamReader()
    pid = None

    async def stop(pid):
        stopping.set()
        await release.wait()
        if failure:
            raise PermissionError("stop denied")
        await original_stop(pid, timeout=.1)

    async def wait(child):
        children.append(child)
        code = await original_wait(child)
        exited.set()
        return code

    async def observe(*args, **kwargs):
        try:
            return await original_observe(*args, **kwargs)
        finally:
            retired.set()

    monkeypatch.setattr(backend, "stop_process_group", stop)
    monkeypatch.setattr(backend, "wait_detached_process", wait)
    monkeypatch.setattr(backend, "controlled_named_files", observe)

    class Sink(BytesIO):
        def write(self, data):
            written = super().write(data)
            if b"\n" in self.getvalue():
                ready.set()
            return written

    sink = Sink()
    task = asyncio.create_task(capture_stream(DirectBackend.stream,
        {"directory": str(tmp_path), "argv": [sys.executable, "-u", "-c",
         "import os, signal, time; from pathlib import Path\n"
         "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
         "print(os.getpid(), flush=True)\n"
         f"while not Path({str(exit_file)!r}).exists(): time.sleep(.02)\n"
         "raise SystemExit(7)"],
         "output_file": str(tmp_path / "out"), "detached": True},
        stdout=sink, stderr=BytesIO(), control=control,
    ))
    try:
        await asyncio.wait_for(ready.wait(), 5)
        pid = int(sink.getvalue().splitlines()[0])
        control.feed_data(b"cancel\n")
        await asyncio.wait_for(stopping.wait(), 5)
        if retire == "eof":
            control.feed_eof()
        elif retire == "cancel":
            task.cancel()
        if retire is not None:
            await asyncio.wait_for(retired.wait(), 5)
        if failure == "exited":
            exit_file.touch()
            await asyncio.wait_for(exited.wait(), 5)
        release.set()
        facts = await asyncio.wait_for(asyncio.shield(task), 5)
        assert len(children) == 1
        if failure == "exited":
            assert facts["state"] == "failed"
            assert facts["return_code"] == 7
            assert "stop denied" in facts["output_error"]
        elif failure == "running":
            assert facts["state"] == "unknown"
            assert facts["return_code"] is None
            assert "stop denied" in facts["error"]
            assert children[0].poll() is None
        else:
            assert facts["state"] == "cancelled"
            assert facts["return_code"] == -signal.SIGKILL
            assert bool(facts.get("output_error")) is (retire is not None)
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        for child in children:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await original_wait(child)


