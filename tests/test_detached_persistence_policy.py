"""Behavioral regression coverage for orthogonal persistence and detachment."""

from kkrunner import MemoryRunStore
import asyncio
import io
from tests._helpers import execution_configuration, configured_run


import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from kkrunner import ExecutionSpec, RunManager, RunState
from kkrunner.backends import SupervisedBackend
from kkrunner.backends import DirectBackend
from kkrunner.targets.contracts import Operation
from kkrunner.targets.implementations.ssh.rpc import live_payload, operation_command
WORKER_SOURCE = operation_command(Operation.for_backend(DirectBackend, "stream"))[-1]


def _eventually_exists(path, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return True
        time.sleep(0.05)
    return path.exists()


@pytest.mark.parametrize("raw_worker", [False, True])
def test_direct_detached_outlives_client(tmp_path, raw_worker):
    started, marker = tmp_path / "started", tmp_path / "result"
    command = [sys.executable, "-c",
        "from pathlib import Path; import time\n"
        "Path('started').touch()\n"
        "deadline = time.monotonic() + 15\n"
        "while not Path('release').exists() and time.monotonic() < deadline: time.sleep(.01)\n"
        "Path('result').write_text('survived')"]
    request = dict(directory=str(tmp_path), argv=command, detached=True,
                   output_file=str(tmp_path / "worker.out"))
    script = """
import gc, json, sys
from kkrunner import ExecutionSpec, Run
request = json.loads(sys.argv[1])
Run.create(ExecutionSpec.from_declarations(request['argv'], directory=request['directory'],
    output_file=request['output_file']), detached=True).submit()
gc.collect()
"""
    import json
    argv = [sys.executable, "-u", "-c", WORKER_SOURCE] if raw_worker else [
        sys.executable, "-c", script, json.dumps(request)]
    with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as client:
        try:
            if raw_worker:
                client.stdin.write(live_payload((request,), {}))
                client.stdin.flush()
                assert _eventually_exists(started), "target child was not launched"
                client.kill()
            assert client.wait(timeout=10) == (-9 if raw_worker else 0)
            assert not marker.exists()
            (tmp_path / "release").touch()
            assert _eventually_exists(marker)
            assert marker.read_text() == "survived"
        finally:
            (tmp_path / "release").touch()
            if client.poll() is None:
                client.kill()
                client.wait(timeout=5)


@pytest.mark.parametrize("backend, detached", [(DirectBackend, True), (DirectBackend, False), (SupervisedBackend, False)])
def test_stop_observation_respects_detachment(tmp_path, monkeypatch, backend, detached):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    gate, marker = tmp_path / "continue", tmp_path / "completed"
    spec = ExecutionSpec.from_declarations(
        (sys.executable, "-u", "-c",
         "from pathlib import Path; import time\n"
         "print('ready', flush=True)\n"
         "deadline=time.monotonic()+10\n"
         "while not Path('continue').exists() and time.monotonic()<deadline: time.sleep(.02)\n"
         "Path('completed').touch(); print('finished', flush=True)"),
        directory=tmp_path, output_file="out.txt")
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    manager = RunManager(MemoryRunStore()) if detached else None
    ready, received = Event(), []

    def listener(data, kind):
        received.append(data)
        if "ready" in data:
            ready.set()

    run = configured_run(execution_configuration(backend), spec, detached=detached,
                         tracked=manager if detached else False, output_listener=listener)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run.run)
        try:
            assert ready.wait(5)
            run.stop_observation()
            run.stop_observation()
            if detached:
                assert future.result(timeout=5).return_code is None
                assert run.state == RunState.UNKNOWN
                before = manager.store.get(run.id)
                assert before.execution.backend_id
                run.close()
                assert manager.store.get(run.id) == before
                assert not marker.exists()
        finally:
            gate.touch()
        if not detached:
            assert future.result(timeout=5).return_code == 0
            assert run.state == RunState.FINISHED
            assert "finished" not in "".join(received)
            assert (tmp_path / "out.txt").read_text() == "ready\nfinished\n"
    assert _eventually_exists(marker)


@pytest.mark.parametrize("use_pidfd, cancel", [(False, False), (True, False), (False, True), (True, True)])
def test_detached_native_wait_returns_exit_code_without_worker(tmp_path, monkeypatch, use_pidfd, cancel):
    from kkrunner.backends.implementations.direct.process import wait_detached_process

    if use_pidfd:
        if not sys.platform.startswith("linux") or not hasattr(os, "pidfd_open"):
            pytest.skip("pidfd is Linux-specific")
        try:
            fd = os.pidfd_open(os.getpid())
        except OSError:
            pytest.skip("pidfd unavailable on this kernel")
        os.close(fd)
    else:
        monkeypatch.delattr(os, "pidfd_open", raising=False)

    async def exercise():
        child = subprocess.Popen([sys.executable, "-c",
            "import time; time.sleep(10)" if cancel else "import time; time.sleep(.2); raise SystemExit(7)"])
        try:
            if use_pidfd:
                loop = asyncio.get_running_loop()
                readers = []
                original = loop.add_reader

                def add_reader(fd, *args):
                    readers.append(fd)
                    return original(fd, *args)

                monkeypatch.setattr(loop, "add_reader", add_reader)
            waiter = asyncio.create_task(wait_detached_process(child))
            if cancel:
                await asyncio.sleep(0)
                waiter.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiter
                assert child.poll() is None
            else:
                assert await asyncio.wait_for(waiter, 5) == 7
            if use_pidfd:
                assert len(readers) == 1
                with pytest.raises(OSError):
                    os.fstat(readers[0])
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()

    asyncio.run(exercise())


@pytest.mark.parametrize("operation, role", [
    ("run", "stdin"), ("submit", "stdin"), ("run", "output_file"), ("submit", "error_file"),
])
def test_detached_direct_rejects_descriptorless_stream_before_cleanup(tmp_path, operation, role):
    from kkrunner.backends.contracts import SubmissionNotStarted

    stale = tmp_path / "stale"
    stale.write_text("previous result")
    options = dict(output_file="out", error_file="err")
    options[role] = io.BytesIO()
    spec = ExecutionSpec.from_declarations(
        (sys.executable, "-c", "from pathlib import Path; Path('launched').touch()"),
        directory=tmp_path, output_files=(stale,), **options,
    )
    run = configured_run(execution_configuration(DirectBackend), spec, detached=True)
    message = ("Detached stdin requires a file descriptor" if role == "stdin"
               else "Detached output requires a named file with a file descriptor")
    with pytest.raises(SubmissionNotStarted, match=message):
        (run.run if operation == "run" else run.submit)()
    assert run.backend_id is None
    assert not (tmp_path / "launched").exists()
    assert stale.read_text() == "previous result"


@pytest.mark.parametrize("operation, detached, store_stdout, store_stderr", [
    ("run", True, True, True), ("submit", True, True, True),
    *(("run", False, out, err) for out in (False, True) for err in (False, True)),
])
def test_direct_accepts_owned_input_streams(tmp_path, operation, detached, store_stdout, store_stderr):
    from contextlib import ExitStack

    if operation == "submit" and not sys.platform.startswith("linux"):
        pytest.skip("This test requires a verifiable Linux process identity")
    data = b"input bytes" if detached else b"x" * (256 * 1024)
    source = tmp_path / "input"
    source.write_bytes(data)
    stdout, stderr = tmp_path / "out", tmp_path / "err"
    observed = {"out": [], "err": []}
    with ExitStack() as stack:
        stdin = stack.enter_context(source.open("rb") if detached else io.BytesIO(data))
        out = stack.enter_context(stdout.open("wb")) if store_stdout else None
        err = stack.enter_context(stderr.open("wb")) if store_stderr else None
        spec = ExecutionSpec.from_declarations(
            (sys.executable, "-c",
             "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read()); print('error', file=sys.stderr)"),
            directory=tmp_path, stdin=stdin, output_file=out, error_file=err)
        run = configured_run(execution_configuration(DirectBackend), spec, detached=detached)
        if not detached:
            run.add_output_listener(lambda chunk, kind: observed[kind].append(chunk))
        if operation == "submit":
            run.submit()
            assert out.closed and err.closed
            asyncio.run(asyncio.wait_for(asyncio.to_thread(run.wait), timeout=5))
        else:
            assert run.run().return_code == 0
        assert run.state == RunState.FINISHED
        for path, handle, expected in ((stdout, out, data), (stderr, err, b"error\n")):
            assert path.exists() is (handle is not None)
            if handle is not None:
                assert handle.closed and path.read_bytes() == expected
        if not detached:
            assert "".join(observed["out"]).encode() == data
            assert "".join(observed["err"]) == "error\n"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux process identity")
def test_detached_direct_accepts_identity_of_already_exited_child(tmp_path, monkeypatch):
    original = subprocess.Popen
    children = []

    def launch(*args, **kwargs):
        child = original(*args, **kwargs)
        if args and list(args[0]) == [sys.executable, "-c", "pass"]:
            children.append(child)
            # Ensure it has exited but leave its PID/start ticks available.
            os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
        return child

    monkeypatch.setattr(subprocess, "Popen", launch)
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec.from_declarations((sys.executable, "-c", "pass"),directory=tmp_path),
        detached=True,
    )
    try:
        run.submit()
        assert len(children) == 1
        assert run.backend_id.startswith("direct:")
        asyncio.run(asyncio.wait_for(asyncio.to_thread(run.wait), timeout=5))
        assert run.state == RunState.FINISHED
    finally:
        for child in children:
            child.wait()
        run.close()


@pytest.mark.parametrize("operation, queued", [("run", False), ("submit", False), ("run", True)])
def test_detached_direct_cancel_during_acceptance_preserves_native_outcome(tmp_path, monkeypatch, operation, queued):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    if operation == "submit" and sys.platform not in ("linux", "darwin"):
        pytest.skip("Explicit wait requires a verifiable process identity")
    run = configured_run(execution_configuration(DirectBackend),
        ExecutionSpec.from_declarations(
            (sys.executable, "-c", "import time; time.sleep(20)"), directory=tmp_path),
        detached=True,
    )
    entered, release, waiting = Event(), Event(), Event()
    requests, calls = [], []
    submit, cancel, wait_for = run._submit_native, run._cancel_native, run._control_lock.wait_for

    def delayed_submit(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return submit(*args, **kwargs)

    def observe_gate(*args, **kwargs):
        waiting.set()
        return wait_for(*args, **kwargs)

    def cancel_native(*args, **kwargs):
        calls.append(True)
        return cancel(*args, **kwargs)

    if queued:
        monkeypatch.setattr(run, "_submit_native", delayed_submit)
        monkeypatch.setattr(run._control_lock, "wait_for", observe_gate)
    monkeypatch.setattr(run, "_cancel_native", cancel_native)

    def accepted(current):
        assert current.backend_id is not None
        requests.append(current.cancel())
        assert current.state == RunState.CANCELLED

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            future = pool.submit(getattr(run, operation), on_submitted=accepted)
            cancellation = None
            try:
                if queued:
                    assert entered.wait(5)
                    cancellation = pool.submit(run.cancel)
                    assert waiting.wait(5) and not cancellation.done()
            finally:
                release.set()
            result = future.result(timeout=5)
            if operation == "submit":
                result = pool.submit(run.wait).result(timeout=5)
            reply = cancellation.result(timeout=5) if queued else requests[0]
        assert len(requests) == len(calls) == 1
        assert requests[0] in (None, reply)
        assert reply.state == run.state == RunState.CANCELLED
        assert result.return_code == reply.return_code
        assert run._native_scope is None
    finally:
        if (sys.platform.startswith("linux") and run.backend_id is not None
                and DirectBackend.status([run.backend_id])[0]["state"] == "running"):
            DirectBackend.cancel(run.backend_id)
        run.close()
