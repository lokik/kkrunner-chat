"""Direct local streams, cancellation and immutable declarations."""

from tests._helpers import execution_configuration, configured_run

from kkrunner import FilePlan

import asyncio
import os
import signal
import sys

import pytest

from kkrunner import ExecutionSpec, Run, RunState
from kkrunner.backends import DirectBackend

from kkrunner.targets.calls import OutputSink
from kkrunner.execution import FailurePhase, MpiSpec


def _run(spec):
    return configured_run(execution_configuration(DirectBackend), spec, tracked=False)


@pytest.mark.parametrize("store_stdout, store_stderr", ((True, True), (True, False), (False, True), (False, False)))
def test_local_stream_targets_are_independent(tmp_path, store_stdout, store_stderr):
    stdout_path = tmp_path / "stdout.txt"
    stderr_path = tmp_path / "stderr.txt"
    stdout = stdout_path.open("wb") if store_stdout else None
    stderr = stderr_path.open("wb") if store_stderr else None
    run = _run(ExecutionSpec(
        argv=(sys.executable, "-c",
              "import sys; print('from stdout'); print('from stderr', file=sys.stderr)"),
        file_plan=FilePlan(input_file=None, output_file=stdout, error_file=stderr, directory=str(tmp_path)),
    ))
    observed = {"out": [], "err": []}
    run.add_output_listener(lambda data, kind: observed[kind].append(data))
    assert run.run().return_code == 0
    assert run.state is RunState.FINISHED
    assert "".join(observed["out"]) == "from stdout\n"
    assert "".join(observed["err"]) == "from stderr\n"
    assert stdout_path.exists() is store_stdout
    assert stderr_path.exists() is store_stderr
    if stdout is not None:
        assert stdout_path.read_bytes() == b"from stdout\n"
        assert stdout.closed
    if stderr is not None:
        assert stderr_path.read_bytes() == b"from stderr\n"
        assert stderr.closed


def test_concurrent_cancel_sends_a_single_stop(tmp_path, monkeypatch):
    calls = []
    killpg = os.killpg

    def observe(pid, sig):
        if sig == signal.SIGTERM:
            calls.append(pid)
        return killpg(pid, sig)

    monkeypatch.setattr(os, "killpg", observe)
    run = _run(ExecutionSpec(
        argv=(sys.executable, "-c", "import time; time.sleep(30)"),
        file_plan=FilePlan(directory=str(tmp_path), input_file=None, output_file=None),
    ))
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from tests.test_cancellation import _join_cancel

    accepted, cancelling, release = Event(), Event(), Event()
    original = run._cancel_native

    def cancel(*args, **kwargs):
        cancelling.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(run, "_cancel_native", cancel)
    with ThreadPoolExecutor(max_workers=3) as pool:
        future = pool.submit(run.run, on_submitted=lambda _: accepted.set())
        assert accepted.wait(5)
        first = pool.submit(run.cancel)
        try:
            assert cancelling.wait(5)
            second = _join_cancel(pool, run, monkeypatch)
        finally:
            release.set()
        assert first.result(timeout=5) is second.result(timeout=5) is None
        future.result(timeout=5)
        assert run.cancel() is None
    assert run.state is RunState.CANCELLED
    assert len(calls) == 1
    assert calls[0] > 0


def test_failed_output_receiver_does_not_stop_attached_calculation(tmp_path, monkeypatch, caplog):
    terminated = []
    original_killpg = os.killpg

    def record_termination(pid, sig):
        if sig == signal.SIGTERM:
            terminated.append(pid)
        return original_killpg(pid, sig)

    monkeypatch.setattr(os, "killpg", record_termination)
    release = tmp_path / "release"
    output = tmp_path / "out"

    def failing_write(self, data):
        release.touch()
        raise RuntimeError("output receiver failed")

    monkeypatch.setattr(OutputSink, "write", failing_write)
    run = _run(ExecutionSpec(
        argv=(sys.executable, "-c",
              "from pathlib import Path; import time\n"
              "print('ready', flush=True)\n"
              "deadline = time.monotonic() + 5\n"
              "while not Path('release').exists() and time.monotonic() < deadline: time.sleep(.01)\n"
              "assert Path('release').exists()\n"
              "print('completed', flush=True)"),
        file_plan=FilePlan(directory=str(tmp_path), input_file=None, output_file=str(output)),
    ))
    run.add_output_listener(lambda *_: None)
    assert run.run().return_code == 0
    assert run.state is RunState.FINISHED
    assert "output receiver failed" in caplog.text
    assert output.read_bytes() == b"ready\ncompleted\n"
    assert not terminated


def test_missing_declared_output_fails_run_but_not_backend_job(tmp_path):
    spec = ExecutionSpec(
        argv=(sys.executable, "-c", "print('ok')"),
        file_plan=FilePlan(directory=str(tmp_path), output_files=("missing.output",)),
    )
    run = _run(spec)
    with pytest.raises(FileNotFoundError, match="Required output file is missing"):
        run.run()
    from kkrunner import RunFileState
    assert run.state is RunState.FINISHED
    assert run.record.return_code == 0
    assert run.file_state is RunFileState.FAILED
    assert run.record.files.outputs.first_failed_file is not None
    assert run.record.failure_phase is None
    assert run.record.file_failure_phase is FailurePhase.DISCOVERY


def test_local_direct_spec_retains_declared_paths_during_execution(tmp_path):
    spec = ExecutionSpec(
        argv=(sys.executable, "-c", "print('ready', flush=True)"),
        file_plan=FilePlan(
        directory=str(tmp_path),
        output_file=str(tmp_path / "stdout.txt"),
        error_file=str(tmp_path / "stderr.txt"),
    ),
    )
    run = _run(spec)
    assert run.spec is spec
    assert run.run().return_code == 0
    assert run.spec is spec
    assert run.spec.file_plan.output_file == str(tmp_path / "stdout.txt")
    assert run.spec.file_plan.error_file == str(tmp_path / "stderr.txt")
    assert (tmp_path / "stdout.txt").read_text() == "ready\n"


def test_local_direct_mpi_resolution_does_not_replace_declaration(tmp_path):
    spec = ExecutionSpec(
        argv=("unused-serial",),
        mpi_argv=(sys.executable, "-c", "print('from MPI')"),
        mpi=MpiSpec(required=True, launcher=(
            sys.executable, "-c", "import os,sys; os.execv(sys.argv[1], sys.argv[1:])",
        )),
        file_plan=FilePlan(directory=str(tmp_path), output_file=str(tmp_path / "output.txt")),
    )
    run = _run(spec)
    assert run.spec is spec
    assert run.run().return_code == 0
    assert run.spec is spec
    assert run.spec.argv == ("unused-serial",)
    assert (tmp_path / "output.txt").read_text() == "from MPI\n"


def test_named_direct_output_preserves_previous_hardlinked_artifact(tmp_path):
    path = tmp_path / "out"
    alias = tmp_path / "alias"
    path.write_bytes(b"old output")
    os.link(path, alias)
    run = _run(ExecutionSpec(
        (sys.executable, "-c", "print('new output')"),
        file_plan=FilePlan(directory=tmp_path, output_file=path),
    ))
    assert run.run().return_code == 0
    assert path.read_bytes() == b"new output\n"
    assert alias.read_bytes() == b"old output"
    assert not os.path.samefile(path, alias)


def test_attached_direct_short_producer_write_reports_file_error(tmp_path):
    import io

    class ShortSink(io.BytesIO):
        def write(self, data):
            return super().write(data[:1])

    async def check():
        producer = ShortSink()
        observed = io.BytesIO()
        facts = await asyncio.wait_for(DirectBackend.stream(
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

    asyncio.run(check())


def test_attached_direct_flushes_named_output_before_async_delivery(tmp_path):
    path = tmp_path / "out"
    delivered = bytearray()

    class Sink:
        async def write(self, data):
            assert path.read_bytes() == bytes(delivered) + data
            await asyncio.sleep(0)
            delivered.extend(data)

        def flush(self):
            assert path.read_bytes() == bytes(delivered)

    async def check():
        import io

        facts = await DirectBackend.stream(
            {
                "directory": str(tmp_path),
                "argv": [sys.executable, "-c", "print('output')"],
                "output_file": str(path),
                "detached": False,
            },
            stdout=Sink(), stderr=io.BytesIO(), control=asyncio.StreamReader(),
        )
        assert facts["state"] == "finished", facts
        assert facts["return_code"] == 0
        assert bytes(delivered) == path.read_bytes() == b"output\n"

    asyncio.run(check())


@pytest.mark.parametrize("exit_code", [0, 7])
@pytest.mark.parametrize("interruption", ["cancel", "delivery_failure", "retire"])
def test_direct_late_cancel_during_output_drain_preserves_native_exit(tmp_path, monkeypatch, exit_code, interruption):
    from io import BytesIO
    from kkrunner.backends.implementations.direct import backend

    async def check():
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
        task = asyncio.create_task(DirectBackend.stream(
            {"directory": str(tmp_path), "argv": [sys.executable, "-c",
             f"print('output'); raise SystemExit({exit_code})"], "detached": False,
             "output_file": str(tmp_path / "out")},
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
            assert (tmp_path / "out").read_bytes() == b"output\n"
        finally:
            release.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


@pytest.mark.parametrize("explicit", [False, True])
def test_direct_stop_reason_distinguishes_cancel_from_control_eof(tmp_path, explicit):
    from io import BytesIO

    async def check():
        ready = asyncio.Event()
        control = asyncio.StreamReader()

        class Sink(BytesIO):
            def write(self, data):
                ready.set()
                return super().write(data)

        task = asyncio.create_task(DirectBackend.stream(
            {"directory": str(tmp_path), "argv": [sys.executable, "-u", "-c",
             "import time; print('ready'); time.sleep(30)"], "detached": False},
            stdout=Sink(), stderr=BytesIO(), control=control,
        ))
        try:
            await asyncio.wait_for(ready.wait(), 5)
            if explicit:
                control.feed_data(b"cancel\n")
            else:
                control.feed_eof()
            facts = await asyncio.wait_for(task, 5)
            assert facts["state"] == ("cancelled" if explicit else "failed")
            assert facts["return_code"] == -signal.SIGTERM
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


def test_attached_direct_acceptance_failure_retires_owned_process(tmp_path, monkeypatch):
    from io import BytesIO
    from kkrunner.backends.implementations.direct import backend

    async def check():
        children = []
        original = backend.start_piped_process

        async def record_spawn(*args, **kwargs):
            child, exited = await original(*args, **kwargs)
            children.append((child, exited))
            return child, exited

        monkeypatch.setattr(backend, "start_piped_process", record_spawn)

        def reject(facts):
            raise OSError("acceptance failed")

        facts = await asyncio.wait_for(DirectBackend.stream(
            {"directory": str(tmp_path), "argv": [sys.executable, "-c", "import time; time.sleep(30)"],
             "detached": False},
            stdout=BytesIO(), stderr=BytesIO(), control=asyncio.StreamReader(), started=reject,
        ), 5)
        child, exited = children[0]
        assert facts["state"] == "failed"
        assert facts["error"] == "acceptance failed"
        assert exited.done()
        assert child.returncode is not None
        with pytest.raises(ProcessLookupError):
            os.kill(child.pid, 0)

    asyncio.run(check())


@pytest.mark.parametrize("detached", [False, True])
@pytest.mark.parametrize("borrowed", [False, True])
def test_direct_retires_only_owned_launch_descriptors(tmp_path, monkeypatch, detached, borrowed):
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

    async def check():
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
            facts = await asyncio.wait_for(DirectBackend.stream(
                {
                    "directory": str(tmp_path),
                    "argv": [sys.executable, "-c",
                             "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"],
                    "stdin": str(input_path),
                    "output_file": str(output_path),
                    "detached": detached,
                },
                stdin=stdin, files={"out": output} if borrowed else None,
                stdout=stdout, stderr=io.BytesIO(), control=asyncio.StreamReader(),
                started=accepted,
            ), 5)
            assert facts["state"] == "finished", facts
            assert facts["return_code"] == 0
            assert stdout.getvalue() == b"payload"
            if borrowed:
                assert not stdin.closed and not output.closed
            else:
                assert all(handle.closed for handle in opened_inputs + opened_outputs)
        assert output_path.read_bytes() == b"payload"

    asyncio.run(check())


def test_attached_direct_disconnect_stops_descendants_after_leader_exit(tmp_path, monkeypatch):
    from io import BytesIO
    from kkrunner.backends.implementations.direct import backend

    async def check():
        ready = asyncio.Event()
        children = []
        original = backend.start_piped_process

        async def spawn(*args, **kwargs):
            child, exited = await original(*args, **kwargs)
            children.append((child, exited))
            ready.set()
            return child, exited

        monkeypatch.setattr(backend, "start_piped_process", spawn)
        control = asyncio.StreamReader()
        task = asyncio.create_task(DirectBackend.stream(
            {"directory": str(tmp_path), "argv": [sys.executable, "-c",
             "import subprocess, sys; subprocess.Popen([sys.executable, '-c', "
             "'import time; time.sleep(30)'])"], "detached": False},
            stdout=BytesIO(), stderr=BytesIO(), control=control,
        ))
        try:
            await asyncio.wait_for(ready.wait(), 5)
            child, exited = children[0]
            await asyncio.wait_for(asyncio.shield(exited), 5)
            assert child.returncode == 0
            control.feed_eof()
            facts = await asyncio.wait_for(asyncio.shield(task), 5)
            assert facts["state"] == "finished"
            assert facts["return_code"] == 0
            assert not facts.get("output_pending")
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


@pytest.mark.parametrize("retire, failure", [
    ("eof", None), ("cancel", None), (None, None),
    (None, "running"), ("eof", "running"), (None, "exited"),
])
def test_detached_direct_explicit_stop_settlement(tmp_path, monkeypatch, retire, failure):
    from io import BytesIO
    from kkrunner.backends.implementations.direct import backend

    async def check():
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
        task = asyncio.create_task(DirectBackend.stream(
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

    asyncio.run(check())
