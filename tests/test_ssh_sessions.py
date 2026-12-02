"""SSH/Python session reuse without an actual SSH server."""

import asyncio
import os
import sys
import time

import pytest

from kkrunner.targets.contracts import Operation
from kkrunner.targets import SshTarget
from .transfer_helpers import loopback_command, LoopbackSshTransport
from kkrunner.targets.implementations.ssh import sessions
from kkrunner.support.decorators import portable


@portable
def _remote_pid(delay=0):
    import os
    import time
    if delay:
        time.sleep(delay)
    return os.getpid()


@portable
def _remote_error():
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


@pytest.mark.parametrize("retire", ["expire", "close"])
def test_idle_or_closed_target_reaps_worker_and_can_reconnect(loopback, retire):
    from dataclasses import replace

    target = replace(loopback, pool_idle_seconds=1 if retire == "expire" else 30)
    operation = Operation.standalone(_remote_pid)
    try:
        equivalent = replace(target)
        pid = target.call(operation)
        assert asyncio.run(equivalent.call_async(operation)) == pid
        with sessions._CHANGED:
            session = sessions._POOLS[target]._idle[0][1]
            process = session.process
        if retire == "close":
            equivalent.close()
        asyncio.run(_until(lambda: process.poll() is not None and all(
            stream.closed for stream in (process.stdin, process.stdout, session.diagnostics))))
        assert target.call(operation) != pid
    finally:
        target.close()


def test_individual_session_expires_while_other_request_is_active(loopback, tmp_path):
    from dataclasses import replace
    target = replace(loopback, pool_idle_seconds=1)
    operation = Operation.standalone(_wait_for_file)
    started, release = tmp_path / "started", tmp_path / "release"

    async def run():
        task = asyncio.create_task(target.call_async(operation, str(started), str(release)))
        try:
            await _until(started.exists)
            idle_pid = await target.call_async(Operation.standalone(_remote_pid))
            original = _registered(target)
            with sessions._CHANGED:
                idle_session = original._idle[0][1]
            await _until(lambda: idle_session.process.poll() is not None)
            assert not task.done()
            assert _registered(target) is original
            assert await target.call_async(Operation.standalone(_remote_pid)) != idle_pid
        finally:
            release.touch()
            assert await asyncio.wait_for(task, 5) == 42

    asyncio.run(run())


@portable
def _wait_for_file(started, release):
    import time
    from pathlib import Path
    Path(started).touch()
    deadline = time.monotonic() + 15
    while not Path(release).exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Test did not release remote operation")
        time.sleep(.02)
    return 42


@pytest.mark.parametrize("action", ["expire", "close"])
def test_queued_requests_keep_pool_alive_until_expiry_or_explicit_close(loopback, tmp_path, action):
    from dataclasses import replace
    target = replace(loopback, pool_size=1, pool_idle_seconds=1)
    other = replace(loopback, host="other-loopback", pool_idle_seconds=30)
    started, release = tmp_path / "started", tmp_path / "release"
    operation = Operation.standalone(_remote_pid)

    async def run():
        other_pid = await other.call_async(operation) if action == "close" else None
        first = asyncio.create_task(target.call_async(
            Operation.standalone(_wait_for_file), str(started), str(release),
        ))
        queued = None
        try:
            await _until(started.exists)
            old_pool = _registered(target)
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
                assert isinstance(await asyncio.wait_for(queued, 5), int)
                await _until(lambda: _registered(target) is None)
            else:
                target.close()
                results = await asyncio.wait_for(asyncio.gather(first, queued, return_exceptions=True), 5)
                assert isinstance(results[0], ConnectionError)
                assert isinstance(results[1], asyncio.CancelledError)
                assert await other.call_async(operation) == other_pid
                assert isinstance(await target.call_async(operation), int)
                assert _registered(target) is not old_pool
        finally:
            release.touch()
            await asyncio.gather(first, *(task for task in (queued,) if task is not None), return_exceptions=True)

    asyncio.run(run())


def test_expiring_pool_does_not_block_new_request(loopback, monkeypatch):
    from dataclasses import replace
    from threading import Event

    target = replace(loopback, pool_idle_seconds=1)
    entered, release = Event(), Event()
    original_close = sessions._Session.close

    async def run():
        first_pid = await target.call_async(Operation.standalone(_remote_pid))
        with sessions._CHANGED:
            old_pool = sessions._POOLS[target]
            old_session = old_pool._idle[0][1]

        def close(session):
            if session is old_session:
                entered.set()
                if not release.wait(5):
                    raise AssertionError("Test did not release expired session")
            original_close(session)

        monkeypatch.setattr(sessions._Session, "close", close)
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            # The registry has already dropped the old pool, even though
            # closing its interpreter is still in progress.
            assert await asyncio.wait_for(
                target.call_async(Operation.standalone(_remote_pid)), 3,
            ) != first_pid
            assert _registered(target) is not old_pool
        finally:
            release.set()
        await _until(lambda: old_session.process.poll() is not None)

    asyncio.run(run())


@portable
def _json_contract_case(case):
    print("diagnostic, not protocol output")
    if case == "oversized":
        print("x" * 65536)
    if case == "nonfinite":
        return float("nan")
    return {"value": (1, 2)}


def test_worker_retires_failed_installation_before_invocation():
    import json
    import subprocess
    from kkrunner.targets.implementations.ssh.worker import WORKER_SOURCE

    request = {"definitions": ["def broken("], "function": "_kkrunner_broken", "args": [], "kwargs": {}}
    completed = subprocess.run(
        (sys.executable, "-I", "-S", "-c", WORKER_SOURCE),
        input=json.dumps(request) + "\n", text=True, capture_output=True,
    )
    assert completed.returncode != 0
    assert not completed.stdout
    assert "SyntaxError" in completed.stderr


def test_rpc_reply_decoder_validates_envelope_and_reconstructs_supported_errors():
    import json
    from kkrunner.targets.rpc import RemoteOperationError, decode_operation_reply, operation_reply_value

    for kind, number in ((ValueError, None), (PermissionError, 13), (FileNotFoundError, 2)):
        reply = {"version": 1, "error": {"type": kind.__name__, "message": "failure", "errno": number}}
        with pytest.raises(kind, match="failure") as exc:
            operation_reply_value(decode_operation_reply(json.dumps(reply)))
        if number is not None:
            assert exc.value.errno == number
    reply["error"]["type"] = "RuntimeError"
    with pytest.raises(RemoteOperationError, match="RuntimeError: failure"):
        operation_reply_value(decode_operation_reply(json.dumps(reply)))
    for invalid in (
        "not-json", '{"version": 2, "result": 1}', '{"version": 1}',
        '{"version": 1, "error": {"message": "missing type"}}',
        '{"version": 1, "result": 1, "error": {"type": "ValueError", "message": "bad"}}',
    ):
        with pytest.raises(RemoteOperationError):
            decode_operation_reply(invalid)


@pytest.mark.parametrize("invalid", [None, "not-json"])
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


def test_session_close_reaps_worker_that_does_not_exit_on_eof(monkeypatch):
    monkeypatch.setattr(sessions, "WORKER_SOURCE", "import time; time.sleep(30)")
    session = sessions._Session(LoopbackSshTransport())
    try:
        session.close()
        assert session.process.poll() is not None
        assert session.closed and session.process.stdin.closed and session.process.stdout.closed
    finally:
        if session.process.poll() is None:
            session.process.kill()
            session.process.wait()


@pytest.mark.parametrize("failure, error, message", [
    ("spawn", OSError, "SSH unavailable"),
    ("eof", ConnectionError, "startup failure"),
])
def test_failed_session_start_reaps_worker_and_allows_retry(loopback, monkeypatch, failure, error, message):
    processes = []
    original_popen = sessions.subprocess.Popen
    def start_process(*args, **kwargs):
        if failure == "spawn":
            raise OSError("SSH unavailable")
        process = original_popen(*args, **kwargs)
        processes.append((process, kwargs["stderr"]))
        return process

    operation = Operation.standalone(_remote_pid)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(sessions.subprocess, "Popen", start_process)
            patch.setattr(sessions, "WORKER_SOURCE",
                          "import sys; sys.stdin.readline(); "
                          "print('x'*65536 + 'startup failure', file=sys.stderr)")
            with pytest.raises(error, match=message) as caught:
                loopback.call(operation, rpc_timeout=5)
            if failure == "eof":
                assert len(str(caught.value)) < 65700
            asyncio.run(_until(lambda: _registered(loopback) is None))
            assert len(processes) == int(failure != "spawn")
            for process, diagnostic in processes:
                assert process.poll() is not None
                assert all(stream.closed for stream in (process.stdin, process.stdout, diagnostic))
        assert isinstance(loopback.call(operation, rpc_timeout=5), int)
    finally:
        loopback.close()
        for process, _ in processes:
            if process.poll() is None:
                process.kill()
                process.wait()


def test_cancelled_startup_reaps_worker(loopback, monkeypatch):
    from threading import Event

    spawned, release = Event(), Event()
    processes = []
    original_popen = sessions.subprocess.Popen

    def start(*args, **kwargs):
        process = original_popen(*args, **kwargs)
        processes.append((process, kwargs["stderr"]))
        spawned.set()
        if not release.wait(5):
            process.kill()
            process.wait()
            raise AssertionError("Test did not release process startup")
        return process

    monkeypatch.setattr(sessions.subprocess, "Popen", start)

    async def cancel():
        task = asyncio.create_task(loopback.call_async(Operation.standalone(_remote_pid)))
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
        process, diagnostic = processes[0]
        await _until(lambda: process.poll() is not None and all(
            stream.closed for stream in (process.stdin, process.stdout, diagnostic)))
        await _until(lambda: _registered(loopback) is None)

    asyncio.run(cancel())


def test_ssh_calls_share_session_and_reply_contract(loopback, monkeypatch):
    from dataclasses import replace

    target = replace(loopback, python_command=(sys.executable, "-I", "-S"))
    pid = Operation.standalone(_remote_pid)
    operation = Operation.standalone(_json_contract_case)
    value = {"text": "Příliš žluťoučký kůň", "nested": [None, True, 2.5]}

    async def asynchronous(first):
        assert await target.call_async(Operation.standalone(_remote_value), value) == value
        for op, args, error, match in (
            (operation, ("nonfinite",), ValueError, "Out of range float"),
            (Operation.standalone(_remote_error), (), ValueError, "application error"),
            (Operation.standalone(_remote_value), (object(),), TypeError, "serializable"),
        ):
            with pytest.raises(error, match=match):
                await target.call_async(op, *args)
            assert await target.call_async(pid) == first
        return await target.call_async(pid)

    try:
        first = target.call(pid)
        assert first != os.getpid()
        assert target.call(operation, "success") == {"value": [1, 2]}
        second = asyncio.run(asynchronous(first))
        assert first == second == target.call(pid)
        assert target.call(operation, "oversized") == {"value": [1, 2]}
        second = target.call(pid)
        assert second != first

        def fail_stat(_):
            raise OSError("diagnostic size unavailable")

        from types import SimpleNamespace
        with monkeypatch.context() as patch:
            patch.setattr(sessions, "os", SimpleNamespace(fstat=fail_stat))
            assert target.call(operation, "success") == {"value": [1, 2]}
        assert target.call(pid) != second
    finally:
        target.close()


@portable
def _blocked_rpc(marker):
    import os
    import time
    with open(marker, "a") as source:
        source.write(str(os.getpid()) + "\n")
    time.sleep(30)


@pytest.mark.parametrize("pool_size, asynchronous", [(1, False), (2, True)])
def test_interrupted_active_rpc_retires_worker_without_retry(loopback, tmp_path, pool_size, asynchronous):
    from dataclasses import replace
    from concurrent.futures import ThreadPoolExecutor

    target = replace(loopback, pool_size=pool_size)
    marker = tmp_path / "started"
    operation = Operation.standalone(_blocked_rpc)
    pid = Operation.standalone(_remote_pid)

    def started():
        return marker.exists() and bool(marker.read_text().strip())

    def reaped():
        if os.name != "posix":
            return True
        child, = map(int, marker.read_text().splitlines())
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            return True
        return False

    try:
        if asynchronous:
            async def interrupt():
                task = asyncio.create_task(target.call_async(operation, str(marker)))
                try:
                    await _until(started)
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(task, 5)
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
            asyncio.run(interrupt())
        else:
            with ThreadPoolExecutor(max_workers=1) as callers:
                task = callers.submit(target.call, operation, str(marker), rpc_timeout=2)
                asyncio.run(_until(started))
                with pytest.raises(TimeoutError):
                    task.result(timeout=5)
        asyncio.run(_until(reaped))
        asyncio.run(_until(lambda: _registered(target) is None))
        child, = map(int, marker.read_text().splitlines())
        assert target.call(pid, rpc_timeout=5) != child
    finally:
        target.close()


@pytest.mark.parametrize("asynchronous", [False, True])
def test_queued_rpc_cancellation_does_not_interrupt_active_session(loopback, tmp_path, asynchronous):
    from dataclasses import replace
    from concurrent.futures import ThreadPoolExecutor

    target = replace(loopback, pool_size=1)
    started, release = tmp_path / "started", tmp_path / "release"
    operation = Operation.standalone(_wait_for_file)
    pid = Operation.standalone(_remote_pid)
    try:
        first = target.call(pid)
        with ThreadPoolExecutor(max_workers=1) as callers:
            active = callers.submit(target.call, operation, str(started), str(release))
            try:
                asyncio.run(_until(started.exists))
                if asynchronous:
                    async def cancel_queued():
                        task = asyncio.create_task(target.call_async(pid))

                        def queued():
                            with sessions._CHANGED:
                                return len(sessions._POOLS[target]._pending) == 2

                        try:
                            await _until(queued)
                        finally:
                            task.cancel()
                            with pytest.raises(asyncio.CancelledError):
                                await task

                    asyncio.run(cancel_queued())
                else:
                    with pytest.raises(TimeoutError):
                        target.call(pid, rpc_timeout=0.1)
                assert not active.done()
            finally:
                release.touch()
            assert active.result(timeout=5) == 42
        assert target.call(pid, rpc_timeout=5) == first
    finally:
        target.close()
