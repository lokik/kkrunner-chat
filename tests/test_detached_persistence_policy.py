"""Behavioral regression coverage for orthogonal persistence and detachment."""

import asyncio
import io
from tests._helpers import execution_configuration, configured_run


import os
import subprocess
import sys
import time

import pytest

from kkrunner import ExecutionSpec, RunState
from kkrunner.backends import DirectBackend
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


@pytest.mark.parametrize("operation, detached, store_stdout, store_stderr", [
    ("run", True, True, True), ("submit", True, True, True), ("exited", True, True, True),
    *(("run", False, out, err) for out in (False, True) for err in (False, True)),
])
def test_direct_accepts_owned_input_streams(tmp_path, monkeypatch, operation, detached, store_stdout, store_stderr):
    from contextlib import ExitStack

    if operation in ("submit", "exited") and not sys.platform.startswith("linux"):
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
        if operation in ("submit", "exited"):
            children = []
            if operation == "exited":
                launch = subprocess.Popen

                def exited_child(*args, **kwargs):
                    child = launch(*args, **kwargs)
                    if args and tuple(args[0]) == spec.argv:
                        children.append(child)
                        os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
                    return child

                monkeypatch.setattr(subprocess, "Popen", exited_child)
            try:
                run.submit()
                assert out.closed and err.closed
                if operation == "exited":
                    assert len(children) == 1 and run.backend_id.startswith("direct:")
                asyncio.run(asyncio.wait_for(asyncio.to_thread(run.wait), timeout=5))
            finally:
                for child in children:
                    child.wait()
                run.close()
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


@pytest.mark.parametrize("operation, queued", [
    ("run", False), ("submit", False), ("run", True),
    pytest.param("peer", False, marks=pytest.mark.skipif(not sys.platform.startswith("linux"),
        reason="Independent native cancellation needs Linux identity")),
])
def test_detached_direct_cancel_during_acceptance_preserves_native_outcome(tmp_path, monkeypatch, operation, queued):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from tests.test_cancellation import _join_cancel, _queued_cancel
    from kkrunner import RunManager, RunStore, RunFileState
    from kkrunner.runs import DuplicateSubmissionError, RunRecord

    peer = operation == "peer"
    manager = RunManager(RunStore(tmp_path / "records")) if peer else False
    other_manager = RunManager(RunStore(manager.store.directory)) if peer else None
    if operation == "submit" and sys.platform not in ("linux", "darwin"):
        pytest.skip("Explicit wait requires a verifiable process identity")
    run = configured_run(execution_configuration(DirectBackend),
        ExecutionSpec.from_declarations(
            (sys.executable, "-c", "import time; print('partial', flush=True); time.sleep(20)"), directory=tmp_path,
            output_file="output" if peer else None),
        tracked=manager, detached=True,
        process_result=(lambda _: pytest.fail("Cancelled calculation must not be processed")) if peer else None,
    )
    entered, release = Event(), Event()
    requests, calls = [], []
    submit, cancel = run._send_submission, run._request_cancel

    def delayed_submit(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return submit(*args, **kwargs)

    def cancel_native(*args, **kwargs):
        calls.append(True)
        return cancel(*args, **kwargs)

    if queued:
        monkeypatch.setattr(run, "_send_submission", delayed_submit)
    monkeypatch.setattr(run, "_request_cancel", cancel_native)

    def accepted(current):
        assert current.backend_id is not None
        if peer:
            cancelled = pool.submit(other_manager.cancel, current.id).result(timeout=5)
            assert cancelled.state == RunState.CANCELLED and cancelled.is_active
            assert cancelled.file_state in (RunFileState.WAITING, RunFileState.FINALIZING)
            assert other_manager.store.runs(active=True) == (cancelled,)
            with pytest.raises(DuplicateSubmissionError):
                other_manager.reserve(RunRecord.new(directory=tmp_path, files=current.record.files))
            requests.append(cancelled)
        else:
            requests.append(current.cancel())
            assert current.state == RunState.CANCELLED

    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            future = pool.submit(run.run if peer else getattr(run, operation), on_submitted=accepted)
            cancellation = other = None
            try:
                if queued:
                    assert entered.wait(5)
                    cancellation = _queued_cancel(pool, run, monkeypatch)
                    assert not cancellation.done()
                    other = _join_cancel(pool, run, monkeypatch)
                    assert not other.done()
            finally:
                release.set()
            result = future.result(timeout=5)
            if operation == "submit":
                result = pool.submit(run.wait).result(timeout=5)
            reply = cancellation.result(timeout=5) if queued else requests[0]
            if other is not None:
                assert other.result(timeout=5) == reply
        assert len(requests) == 1 and len(calls) == int(not peer)
        assert requests[0] in (None, reply)
        assert reply.state == run.state == RunState.CANCELLED
        if peer:
            final = other_manager.store.get(run.id)
            assert final.state == RunState.CANCELLED and final.file_state == RunFileState.DONE
            assert final.return_code is not None and not other_manager.store.runs(active=True)
        else:
            assert result.return_code == reply.return_code
        assert run._native_scope is None
    finally:
        if (sys.platform.startswith("linux") and run.backend_id is not None
                and DirectBackend.status([run.backend_id])[0]["state"] == "running"):
            DirectBackend.cancel(run.backend_id)
        run.close()
