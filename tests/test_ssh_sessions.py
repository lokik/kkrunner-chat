"""SSH/Python session reuse without an actual SSH server."""

from dataclasses import replace
from threading import Event
import asyncio
import json
from tests._helpers import async_test
import os
import sys
import time

import pytest

from kkrunner.targets.contracts import Operation
from kkrunner.targets import SshTarget
from .transfer_helpers import loopback_command, LoopbackSshTransport
from kkrunner.targets.implementations.ssh import sessions
from kkrunner.support.decorators import portable, depends_on


@portable
def _remote_pid(delay=0):
    if delay:
        time.sleep(delay)
    return os.getpid()


@portable
def _remote_error(kind="value"):
    if kind == "permission":
        raise PermissionError(13, "application error")
    if kind == "missing":
        raise FileNotFoundError(2, "application error")
    if kind == "runtime":
        raise RuntimeError("application error")
    raise ValueError("application error")


@portable
def _remote_value(value):
    return value


@pytest.fixture
def loopback(monkeypatch):
    monkeypatch.setattr(SshTarget, "_command", staticmethod(loopback_command))
    target = SshTarget("loopback", python_command=(sys.executable,),
                       pool_size=2, pool_idle_seconds=2)
    try:
        yield target
    finally:
        target.close()


async def _until(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("Timed out waiting for SSH pool state")
        await asyncio.sleep(.02)


def _registered(target):
    with sessions._CHANGED:
        return sessions._POOLS.get(target)


@portable
def _wait_for_file(started, release):
    from pathlib import Path
    Path(started).write_text(str(os.getpid()))
    deadline = time.monotonic() + 15
    while not Path(release).exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Test did not release remote operation")
        time.sleep(.02)
    return 42


@pytest.mark.parametrize("action", ["expire", "close", "cancel", "timeout"])
@async_test
async def test_queued_requests_preserve_pool_ownership(loopback, tmp_path, action):
    target = replace(loopback, pool_size=1, pool_idle_seconds=1)
    other = replace(loopback, host="other-loopback", pool_idle_seconds=30)
    started, release = tmp_path / "started", tmp_path / "release"
    operation = Operation.standalone(_remote_pid)
    blocked = Operation.standalone(_wait_for_file)
    args = (blocked, str(started), str(release))
    other_pid = await other.call_async(operation) if action == "close" else None
    first = asyncio.create_task(asyncio.to_thread(target.call, *args, rpc_timeout=2)
                                if action == "timeout" else target.call_async(*args))
    queued = None
    try:
        await _until(lambda: started.exists() and bool(started.read_text()))
        child = int(started.read_text())
        old_pool = _registered(target)
        if action == "timeout":
            with pytest.raises(TimeoutError):
                await asyncio.to_thread(target.call, operation, rpc_timeout=.1)
            assert not first.done()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(first, 5)
        else:
            queued = asyncio.create_task(target.call_async(operation))

            def enqueued():
                with sessions._CHANGED:
                    return len(old_pool._pending) == 2

            await _until(enqueued)
            if action == "expire":
                await asyncio.sleep(1.2)
                assert _registered(target) is old_pool and not queued.done()
                release.touch()
                assert await asyncio.wait_for(first, 5) == 42
                assert await asyncio.wait_for(queued, 5) == child
                await _until(lambda: _registered(target) is None)
            elif action == "close":
                target.close()
                results = await asyncio.wait_for(asyncio.gather(first, queued, return_exceptions=True), 5)
                assert isinstance(results[0], ConnectionError)
                assert isinstance(results[1], asyncio.CancelledError)
                assert await other.call_async(operation) == other_pid
                assert isinstance(await target.call_async(operation), int)
                assert _registered(target) is not old_pool
            else:
                queued.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await queued
                assert not first.done()
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(first, 5)
        if action in ("cancel", "timeout"):
            def reaped():
                if os.name != "posix":
                    return True
                try:
                    os.kill(child, 0)
                except ProcessLookupError:
                    return True
                return False

            await _until(reaped)
            await _until(lambda: _registered(target) is None)
            assert await target.call_async(operation) != child
    finally:
        release.touch()
        await asyncio.gather(first, *(task for task in (queued,) if task is not None), return_exceptions=True)
        target.close()
        if action == "close":
            other.close()


@pytest.mark.parametrize("active_request", [False, True])
@async_test
async def test_expiring_session_does_not_block_other_requests(loopback, monkeypatch, tmp_path, active_request):
    target = replace(loopback, pool_idle_seconds=1)
    operation = Operation.standalone(_remote_pid)
    started, gate = tmp_path / "started", tmp_path / "release"
    active = None
    entered, release = Event(), Event()
    original_close = sessions._Session.close
    try:
        if active_request:
            active = asyncio.create_task(target.call_async(
                Operation.standalone(_wait_for_file), str(started), str(gate)))
            await _until(started.exists)
        with monkeypatch.context() as patch:
            patch.setattr(sessions, "WORKER_SOURCE", sessions.WORKER_SOURCE + "\nimport time; time.sleep(30)\n")
            first_pid = await target.call_async(operation)
        assert await replace(target).call_async(operation) == first_pid
        with sessions._CHANGED:
            old_pool = sessions._POOLS[target]
            old_session = old_pool._idle[0][1]

        def close(session):
            if session is old_session:
                entered.set()
                assert release.wait(5)
            original_close(session)

        monkeypatch.setattr(sessions._Session, "close", close)
        assert await asyncio.to_thread(entered.wait, 5)
        assert (_registered(target) is old_pool) == active_request
        if active is not None:
            assert not active.done()
        assert await asyncio.wait_for(target.call_async(operation), 3) != first_pid
        assert (_registered(target) is old_pool) == active_request
    finally:
        release.set()
        gate.touch()
        if active is not None:
            assert await asyncio.wait_for(active, 5) == 42
    await _until(lambda: old_session.process.poll() is not None and all(
        stream.closed for stream in (old_session.process.stdin, old_session.process.stdout, old_session.diagnostics)))


@portable
def _json_contract_case(case):
    print("diagnostic, not protocol output")
    if case == "oversized":
        print("x" * 65536)
    if case == "nonfinite":
        return float("nan")
    return {"value": (1, 2)}


@pytest.mark.parametrize("invalid", [
    None, "not-json", '{"version": 2, "result": 1}', '{"version": 1}',
    '{"version": 1, "error": {"message": "missing type"}}',
    '{"version": 1, "result": 1, "error": {"type": "ValueError", "message": "bad"}}',
])
def test_lost_or_invalid_rpc_reply_retires_worker_without_retry(loopback, monkeypatch, invalid):
    operation = Operation.standalone(_remote_pid)
    if invalid is None:
        async def killed_worker():
            first = await loopback.call_async(operation)
            with sessions._CHANGED:
                _, session = sessions._POOLS[loopback]._idle[0]
            session.process.kill()
            session.process.wait()
            with pytest.raises(ConnectionError):
                await loopback.call_async(operation)
            assert await loopback.call_async(operation) != first
        asyncio.run(killed_worker())
        return

    monkeypatch.setattr(sessions, "WORKER_SOURCE", f"""
import json
import os
import sys
for index, line in enumerate(sys.stdin):
    print({invalid!r} if index == 1 else json.dumps(
        {{"version": 1, "result": os.getpid()}}
    ), flush=True)
""")
    first = loopback.call(operation, rpc_timeout=5)
    with pytest.raises(ConnectionError, match="SSH RPC failed"):
        loopback.call(operation, rpc_timeout=5)
    assert loopback.call(operation, rpc_timeout=5) != first


@pytest.mark.parametrize("failure, error, message", [
    ("spawn", OSError, "SSH unavailable"),
    ("eof", ConnectionError, "startup failure"),
    ("cancel", asyncio.CancelledError, ""),
])
def test_failed_session_start_reaps_worker_and_allows_retry(loopback, monkeypatch, failure, error, message):
    spawned, release = Event(), Event()
    processes = []
    original_popen = sessions.subprocess.Popen

    def start_process(*args, **kwargs):
        if failure == "spawn":
            raise OSError("SSH unavailable")
        process = original_popen(*args, **kwargs)
        processes.append((process, kwargs["stderr"]))
        spawned.set()
        if failure == "cancel" and not release.wait(5):
            process.kill()
            process.wait()
            raise AssertionError("Test did not release process startup")
        return process

    operation = Operation.standalone(_remote_pid)

    async def cancel_startup():
        task = asyncio.create_task(loopback.call_async(operation))
        try:
            await _until(spawned.is_set)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(sessions.subprocess, "Popen", start_process)
            if failure == "eof":
                patch.setattr(sessions, "WORKER_SOURCE",
                              "import sys; sys.stdin.readline(); "
                              "print('x'*65536 + 'startup failure', file=sys.stderr)")
            if failure == "cancel":
                asyncio.run(cancel_startup())
            else:
                with pytest.raises(error, match=message) as caught:
                    loopback.call(operation, rpc_timeout=5)
                if failure == "eof":
                    assert len(str(caught.value)) < 65700
            asyncio.run(_until(lambda: _registered(loopback) is None))
            assert len(processes) == int(failure != "spawn")
            for process, diagnostic in processes:
                asyncio.run(_until(lambda: process.poll() is not None and all(
                    stream.closed for stream in (process.stdin, process.stdout, diagnostic))))
        assert isinstance(loopback.call(operation, rpc_timeout=5), int)
    finally:
        release.set()
        loopback.close()
        for process, _ in processes:
            if process.poll() is None:
                process.kill()
                process.wait()


@portable
def increment(value):
    return value + 1


@depends_on(increment)
@portable
def twice_increment(value):
    return increment(increment(value))


@portable
@depends_on(increment, twice_increment)
def dependent_operation(value):
    return increment(twice_increment(value))


def test_ssh_calls_share_session_and_reply_contract(loopback):
    from kkrunner.targets.rpc import RemoteOperationError
    target = replace(loopback, python_command=(sys.executable, "-I", "-S"))
    pid = Operation.standalone(_remote_pid)
    operation = Operation.standalone(_json_contract_case)
    value = {"text": "Příliš žluťoučký kůň", "nested": [None, True, 2.5]}

    async def asynchronous(first):
        assert await target.call_async(Operation.standalone(_remote_value), value) == value
        for op, args, error, match in (
            (operation, ("nonfinite",), ValueError, "Out of range float"),
            *((Operation.standalone(_remote_error), (kind,), error, "application error")
              for kind, error in (("value", ValueError), ("permission", PermissionError),
                                  ("missing", FileNotFoundError), ("runtime", RemoteOperationError))),
            (Operation.standalone(_remote_value), (object(),), TypeError, "serializable"),
        ):
            with pytest.raises(error, match=match) as exc:
                await target.call_async(op, *args)
            if error in (PermissionError, FileNotFoundError):
                assert exc.value.errno == (13 if error is PermissionError else 2)
            assert await target.call_async(pid) == first
        return await target.call_async(pid)

    try:
        first = target.call(pid)
        assert first != os.getpid()
        assert target.call(Operation.standalone(dependent_operation), 39, rpc_timeout=5) == 42
        captured = 10

        def nested(value):
            return captured + value

        @portable
        def increment(value):
            return value + 2

        # A reloaded definition can have the same stable module/qualname.
        increment.__qualname__ = "increment"

        @portable
        @depends_on(increment, dependent_operation)
        def conflicting(value):
            return increment(dependent_operation(value))

        for invalid, message in ((nested, "@portable"), (conflicting, "Conflicting")):
            with pytest.raises(TypeError, match=message):
                target.call(Operation.standalone(invalid), 39)
            assert target.call(pid) == first
        assert target.call(operation, "success") == {"value": [1, 2]}
        second = asyncio.run(asynchronous(first))
        assert first == second == target.call(pid)
        assert target.call(operation, "oversized") == {"value": [1, 2]}
        second = target.call(pid)
        assert second != first

    finally:
        target.close()
