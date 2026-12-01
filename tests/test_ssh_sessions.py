"""SSH/Python session reuse without an actual SSH server."""

import asyncio
import os
import sys
import time

import pytest

from kkrunner.targets.contracts import Operation
from kkrunner.targets.implementations.ssh.source import portable_bundle
from kkrunner.targets import SshTarget
from kkrunner.targets.implementations.ssh import sessions
from kkrunner.support.decorators import depends_on, portable


@portable
def _double(value):
    return value * 2


@portable
@depends_on(_double)
def _add_one(value):
    return _double(value) + 1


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


@portable
async def _remote_async(value):
    return value


class LoopbackTransport:
    """Spawn the actual session worker locally, without an SSH installation."""

    python_command = (sys.executable,)
    pool_size = 2
    pool_idle_seconds = 2

    @staticmethod
    def _command(argv, cwd=None):
        assert cwd is None
        return tuple(argv)


def test_portable_identity_depends_on_module_and_qualname_only():
    symbol, definitions = portable_bundle(_add_one)
    assert symbol.startswith("_kkrunner_")
    assert len(definitions) == 2
    assert "_double = _kkrunner_" in definitions[-1][1]
    scope = {}
    for _name, code in definitions:
        exec(code, scope)
    assert scope[symbol](4) == 9

    # Changing a function's source does not alter its stable identity.
    @portable
    def other():
        return 99

    other.__module__ = _add_one.__module__
    other.__qualname__ = _add_one.__qualname__
    assert portable_bundle(other)[0] == symbol


@pytest.fixture
def loopback(monkeypatch):
    monkeypatch.setattr(SshTarget, "_command", staticmethod(LoopbackTransport._command))
    return SshTarget("loopback", python_command=(sys.executable,),
                     pool_size=2, pool_idle_seconds=2)


def test_pooled_rpc_rejects_coroutine_without_discarding_session(loopback):
    operation = Operation.standalone(_remote_async)
    pid = Operation.standalone(_remote_pid)
    first = loopback.call(pid)
    try:
        with pytest.raises(TypeError, match="Native operation must be synchronous"):
            loopback.call(operation, 42)
        with pytest.raises(TypeError, match="Native operation must be synchronous"):
            asyncio.run(loopback.call_async(operation, 42))
        assert loopback.call(pid) == first
    finally:
        loopback.close()


def test_reuse_install_once_and_isolate_application_errors(loopback):
    pool = loopback

    async def run():
        first = await pool.call_async(Operation.standalone(_remote_pid))
        assert first != os.getpid()
        assert await pool.call_async(Operation.standalone(_remote_pid)) == first
        assert await pool.call_async(Operation.standalone(_add_one), 12) == 25
        assert await pool.call_async(Operation.standalone(_add_one), 13) == 27
        value = {"text": "Příliš žluťoučký kůň", "nested": [None, True, 2.5]}
        assert await pool.call_async(Operation.standalone(_remote_value), value) == value
        with pytest.raises(ValueError, match="application error"):
            await pool.call_async(Operation.standalone(_remote_error))
        assert await pool.call_async(Operation.standalone(_remote_pid)) == first
        for invalid, exception in ((object(), TypeError), (float("nan"), ValueError)):
            with pytest.raises(exception):
                await pool.call_async(Operation.standalone(_remote_value), invalid)
            assert await pool.call_async(Operation.standalone(_remote_pid)) == first

    try:
        asyncio.run(run())
        with sessions._CHANGED:
            idle = list(sessions._POOLS[pool]._idle)
        assert len(idle) == 1
        assert len(idle[0][1].loaded) == 5
    finally:
        pool.close()


def test_pool_scales_to_simultaneous_requests(loopback):
    pool = loopback

    async def run():
        pids = await asyncio.gather(
            pool.call_async(Operation.standalone(_remote_pid), 1.0),
            pool.call_async(Operation.standalone(_remote_pid), 1.0),
        )
        assert len(set(pids)) == 2

    try:
        asyncio.run(run())
        with sessions._CHANGED:
            assert len(sessions._POOLS[pool]._idle) == 2
    finally:
        pool.close()


def test_worker_failure_is_not_automatically_retried(loopback):
    pool = loopback

    async def run():
        first = await pool.call_async(Operation.standalone(_remote_pid))
        with sessions._CHANGED:
            _, session = sessions._POOLS[pool]._idle[0]
        session.process.kill()
        session.process.wait()
        with pytest.raises(ConnectionError):
            await pool.call_async(Operation.standalone(_remote_pid))
        assert await pool.call_async(Operation.standalone(_remote_pid)) != first

    try:
        asyncio.run(run())
    finally:
        pool.close()


@portable
def _slow_operation():
    import time
    time.sleep(30)
    return 1


def test_cancelled_call_retires_worker_without_retry(loopback):
    pool = loopback

    async def run():
        task = asyncio.create_task(pool.call_async(Operation.standalone(_slow_operation)))
        for _ in range(100):
            with sessions._CHANGED:
                current = sessions._POOLS.get(pool)
                started = current is not None and any(current._pending.values())
            if started:
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("Remote worker did not start")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # The interrupted session is never returned to the reusable pool.
        for _ in range(100):
            with sessions._CHANGED:
                finished = pool not in sessions._POOLS
            if finished:
                break
            await asyncio.sleep(0.02)
        assert finished
        assert isinstance(await pool.call_async(Operation.standalone(_remote_pid)), int)

    try:
        asyncio.run(run())
    finally:
        pool.close()


async def _until(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("Timed out waiting for SSH pool state")
        await asyncio.sleep(.02)


def _registered(target):
    with sessions._CHANGED:
        return sessions._POOLS.get(target)


def test_idle_workers_and_empty_pool_exit(loopback):
    from dataclasses import replace
    target = replace(loopback, pool_idle_seconds=1)

    async def run():
        first = await target.call_async(Operation.standalone(_remote_pid))
        old = _registered(target)
        await _until(lambda: _registered(target) is None)
        assert old is not None
        assert await target.call_async(Operation.standalone(_remote_pid)) != first
        assert _registered(target) is not old

    asyncio.run(run())


@pytest.mark.parametrize("retire", ["expire", "close", "close_all"])
def test_expiry_worker_retires_and_restarts_with_last_pool(loopback, retire):
    from dataclasses import replace

    # Isolate the process-wide registry from pools left by other tests.
    sessions._close_all()
    target = replace(loopback, pool_idle_seconds=1)

    try:
        assert isinstance(target.call(Operation.standalone(_remote_pid)), int)
        with sessions._CHANGED:
            worker = sessions._EXPIRY_THREAD
        assert worker is not None
        if retire == "close":
            target.close()
        elif retire == "close_all":
            sessions._close_all()
        worker.join(timeout=5)
        assert not worker.is_alive()
        with sessions._CHANGED:
            assert not sessions._POOLS
            assert sessions._EXPIRY_THREAD is None

        assert isinstance(target.call(Operation.standalone(_remote_pid)), int)
        with sessions._CHANGED:
            replacement = sessions._EXPIRY_THREAD
        assert replacement is not None and replacement is not worker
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


def test_queued_requests_keep_pool_alive(loopback, tmp_path):
    from dataclasses import replace
    target = replace(loopback, pool_size=1, pool_idle_seconds=1)
    started, release = tmp_path / "started", tmp_path / "release"

    async def run():
        first = asyncio.create_task(target.call_async(
            Operation.standalone(_wait_for_file), str(started), str(release),
        ))
        await _until(started.exists)
        old = _registered(target)
        queued = asyncio.create_task(target.call_async(Operation.standalone(_remote_pid)))
        try:
            await asyncio.sleep(1.2)
            assert _registered(target) is old
            assert not queued.done()
        finally:
            release.touch()
            assert await asyncio.wait_for(first, 5) == 42
            assert isinstance(await asyncio.wait_for(queued, 5), int)
        await _until(lambda: _registered(target) is None)

    asyncio.run(run())


def test_pool_removed_after_failed_session_start(loopback, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("SSH unavailable")

    monkeypatch.setattr(sessions.subprocess, "Popen", fail)

    async def run():
        with pytest.raises(OSError, match="SSH unavailable"):
            await loopback.call_async(Operation.standalone(_remote_pid))
        await _until(lambda: _registered(loopback) is None)

    asyncio.run(run())


def test_independent_clients_share_target_sessions(monkeypatch):
    from kkrunner.backends.config import BackendConfig
    from kkrunner.client import ExecutionClient
    from kkrunner.targets import SshTarget

    monkeypatch.setattr(SshTarget, "_command", staticmethod(LoopbackTransport._command))
    target = SshTarget("loopback-client-cache", python_command=(sys.executable,))
    equivalent = SshTarget("loopback-client-cache", python_command=(sys.executable,))
    first = ExecutionClient.from_config(target, BackendConfig("direct"))
    second = ExecutionClient.from_config(equivalent, BackendConfig("kkrunner"))

    async def pid(client):
        return await client.target.call_async(Operation.standalone(_remote_pid))

    try:
        initial = asyncio.run(pid(first))
        assert asyncio.run(pid(second)) == initial
        del first
        third = ExecutionClient.from_config(equivalent, BackendConfig("direct"))
        assert asyncio.run(pid(third)) == initial
        target.close()
        # Explicit target shutdown retires the shared worker.
        assert asyncio.run(pid(second)) != initial
    finally:
        equivalent.close()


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


def test_close_target_cancels_pending_calls_without_closing_other_target(loopback, tmp_path):
    from dataclasses import replace
    target = replace(loopback, pool_size=1)
    other = replace(loopback, host="other-loopback", pool_idle_seconds=30)
    started, release = tmp_path / "started", tmp_path / "release"

    async def run():
        other_pid = await other.call_async(Operation.standalone(_remote_pid))
        first = asyncio.create_task(target.call_async(
            Operation.standalone(_wait_for_file), str(started), str(release),
        ))
        queued = None
        try:
            await _until(started.exists)
            old_pool = _registered(target)
            queued = asyncio.create_task(target.call_async(Operation.standalone(_remote_pid)))

            def enqueued():
                with sessions._CHANGED:
                    return len(old_pool._pending) == 2

            await _until(enqueued)
            with sessions._CHANGED:
                assert all(state is not sessions._CANCELLED for state in old_pool._pending.values())
            target.close()
            with sessions._CHANGED:
                assert all(state is sessions._CANCELLED for state in old_pool._pending.values())
            results = await asyncio.wait_for(
                asyncio.gather(first, queued, return_exceptions=True), 5,
            )
            assert isinstance(results[0], ConnectionError)
            assert isinstance(results[1], asyncio.CancelledError)
            assert await other.call_async(Operation.standalone(_remote_pid)) == other_pid
            assert isinstance(await target.call_async(Operation.standalone(_remote_pid)), int)
            assert _registered(target) is not old_pool
        finally:
            release.touch()
            await asyncio.gather(
                first, *(task for task in (queued,) if task is not None),
                return_exceptions=True,
            )

    asyncio.run(run())


@portable
def _json_contract_case(case):
    import errno

    print("diagnostic, not protocol output")
    if case == "missing":
        raise FileNotFoundError(errno.ENOENT, "missing")
    if case == "nonfinite":
        return float("nan")
    return {"value": (1, 2)}


@pytest.mark.parametrize("pool_size", (0, 2))
def test_json_operation_contract_is_independent_of_session_reuse(loopback, pool_size):
    from dataclasses import replace

    target = replace(loopback, pool_size=pool_size)
    operation = Operation.standalone(_json_contract_case)

    async def run():
        assert await target.call_async(operation, "success") == {"value": [1, 2]}
        with pytest.raises(FileNotFoundError, match="missing"):
            await target.call_async(operation, "missing")
        with pytest.raises(ValueError, match="Out of range float"):
            await target.call_async(operation, "nonfinite")
        assert await target.call_async(operation, "success") == {"value": [1, 2]}

    try:
        asyncio.run(run())
    finally:
        target.close()


@pytest.mark.parametrize("name, source, error", [
    ("invalid", "raise AssertionError()", "Invalid portable function identity"),
    ("_kkrunner_broken", "def broken(", "SyntaxError"),
    ("_kkrunner_missing", "pass", "KeyError"),
])
def test_worker_retires_failed_installation_before_invocation(name, source, error):
    import json
    import subprocess
    from kkrunner.targets.implementations.ssh.worker import WORKER_SOURCE

    request = {"definitions": [[name, source]], "function": name, "args": [], "kwargs": {}}
    completed = subprocess.run(
        (sys.executable, "-I", "-S", "-c", WORKER_SOURCE),
        input=json.dumps(request) + "\n", text=True, capture_output=True,
    )
    assert completed.returncode != 0
    assert completed.stdout.splitlines() == ["KKRUNNER_SESSION_1"]
    assert error in completed.stderr


@pytest.mark.parametrize("kind, number", [(ValueError, None), (PermissionError, 13), (FileNotFoundError, 2)])
def test_rpc_reconstructs_only_supported_error_types(kind, number):
    import json
    from kkrunner.targets.rpc import RemoteOperationError, operation_result

    reply = {"version": 1, "error": {"type": kind.__name__, "message": "failure", "errno": number}}
    with pytest.raises(kind, match="failure") as exc:
        operation_result(json.dumps(reply))
    if number is not None:
        assert exc.value.errno == number
    reply["error"]["type"] = "RuntimeError"
    with pytest.raises(RemoteOperationError, match="RuntimeError: failure"):
        operation_result(json.dumps(reply))
    del reply["error"]["type"]
    with pytest.raises(RemoteOperationError, match="Invalid backend operation error"):
        operation_result(json.dumps(reply))


@pytest.mark.parametrize("invalid", [
    "not-json",
    '{"version": 2, "result": 1}',
    '{"version": 1}',
    '{"version": 1, "error": {"message": "missing type"}}',
    '{"version": 1, "result": 1, "error": {"type": "ValueError", "message": "bad"}}',
])
def test_invalid_rpc_reply_retires_worker(loopback, monkeypatch, invalid):
    from kkrunner.targets.rpc import RemoteOperationError, operation_result

    # Both transports reject the same malformed envelope, but only the
    # pooled transport must retire an interpreter that could be reused.
    with pytest.raises(RemoteOperationError):
        operation_result(invalid)
    monkeypatch.setattr(sessions, "WORKER_SOURCE", f"""
import json
import os
import sys
print("KKRUNNER_SESSION_1", flush=True)
for index, line in enumerate(sys.stdin):
    print({invalid!r} if index == 1 else json.dumps(
        {{"version": 1, "result": os.getpid()}}
    ), flush=True)
""")
    operation = Operation.standalone(_remote_pid)
    try:
        first = loopback.call(operation, rpc_timeout=5)
        with pytest.raises(ConnectionError, match="Invalid remote Python session response"):
            loopback.call(operation, rpc_timeout=5)
        assert loopback.call(operation, rpc_timeout=5) != first
    finally:
        loopback.close()


@pytest.mark.parametrize("submitting", [None, True, False])
def test_one_shot_operation_script_preserves_definition_order(submitting):
    from kkrunner.targets.implementations.ssh import rpc

    operation = Operation.standalone(_add_one)
    command = rpc.operation_command(operation, python=(sys.executable,), submitting=submitting)
    framed = submitting is not None
    entry, definitions = portable_bundle(_add_one)
    bootstrap, bootstrap_definitions = portable_bundle(rpc._framed_call if framed else rpc._json_call)
    options = ""
    if framed:
        from kkrunner.remote.stream import stream_protocol
        protocol, protocol_definitions = portable_bundle(stream_protocol)
        expected_definitions = (*definitions, *bootstrap_definitions, *protocol_definitions)
        options = f", {protocol}, {submitting!r}"
    else:
        expected_definitions = (*definitions, *bootstrap_definitions)
    expected = "".join(source for _, source in expected_definitions) + f"{bootstrap}({entry}{options})\n"
    assert command == (sys.executable, *(("-u",) if framed else ()), "-c", expected)
    compile(command[-1], "<one-shot SSH operation>", "exec")


def test_close_all_retires_each_registered_target(loopback):
    from dataclasses import replace

    targets = (
        replace(loopback, host="close-all-first", pool_idle_seconds=30),
        replace(loopback, host="close-all-second", pool_idle_seconds=30),
    )
    operation = Operation.standalone(_remote_pid)

    async def exercise():
        await asyncio.gather(*(target.call_async(operation) for target in targets))
        with sessions._CHANGED:
            pools = [sessions._POOLS[target] for target in targets]
            workers = [pool._idle[0][1] for pool in pools]
        sessions._close_all()
        assert all(_registered(target) is None for target in targets)
        assert all(worker.process.poll() is not None for worker in workers)
        await asyncio.gather(*(target.call_async(operation) for target in targets))
        assert all(_registered(target) is not pool
                   for target, pool in zip(targets, pools))

    try:
        asyncio.run(exercise())
    finally:
        for target in targets:
            target.close()


@pytest.mark.parametrize("timeout", [False, True])
def test_session_close_reaps_process_and_closes_each_pipe(timeout):
    from unittest.mock import Mock, call

    session = sessions._Session.__new__(sessions._Session)
    process = session.process = Mock()
    process.wait.side_effect = (
        [sessions.subprocess.TimeoutExpired("ssh", 0.5), 0] if timeout else [0]
    )
    session.close()
    assert process.wait.call_args_list == (
        [call(timeout=0.5), call()] if timeout else [call(timeout=0.5)]
    )
    assert process.kill.call_count == int(timeout)
    for stream in (process.stdin, process.stdout, process.stderr):
        stream.close.assert_called_once_with()


@pytest.mark.parametrize("source", ["pass", "print('wrong greeting', flush=True)"])
def test_failed_session_handshake_reaps_worker(monkeypatch, source):
    monkeypatch.setattr(sessions, "WORKER_SOURCE", source)
    processes = []
    original = sessions.subprocess.Popen

    def start(*args, **kwargs):
        process = original(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(sessions.subprocess, "Popen", start)
    target = LoopbackTransport()
    try:
        with pytest.raises(ConnectionError, match="Remote Python session did not start"):
            sessions.call_pooled(target, Operation.standalone(_remote_pid))
        assert len(processes) == 1
        assert processes[0].poll() is not None
    finally:
        sessions.close_pool(target)


def test_cancelled_session_handshake_reaps_worker(monkeypatch):
    from concurrent.futures import CancelledError
    from threading import Event

    monkeypatch.setattr(sessions, "WORKER_SOURCE", "import time; time.sleep(30)")
    target = LoopbackTransport()
    entered = Event()
    original = sessions._Session.handshake

    def handshake(session):
        entered.set()
        return original(session)

    monkeypatch.setattr(sessions._Session, "handshake", handshake)
    pool, future, token = sessions._submit_pooled(
        target, Operation.standalone(_remote_pid), (), {},
    )
    try:
        assert entered.wait(5)
        with sessions._CHANGED:
            session = pool._pending[token]
            assert session is not None
            pool._cancel(token)
        with pytest.raises(CancelledError):
            future.result(timeout=5)
        assert session.process.poll() is not None
    finally:
        sessions.close_pool(target)


def test_repeated_lease_cancellation_aborts_only_once(loopback):
    from unittest.mock import Mock

    pool = sessions.SshSessionPool(loopback)
    token = object()
    session = Mock()
    try:
        with sessions._CHANGED:
            pool._pending[token] = session
            pool._cancel(token)
            pool._cancel(token)
            assert pool._pending[token] is sessions._CANCELLED
            session.abort.assert_called_once_with()
            del pool._pending[token]
            pool._cancel(token)
            assert not pool._pending
            session.abort.assert_called_once_with()
    finally:
        pool._shutdown()


def test_cancelled_spawn_releases_unpublished_session_once(monkeypatch):
    from concurrent.futures import CancelledError
    from threading import Event

    target = LoopbackTransport()
    spawned, release = Event(), Event()
    processes, closed = [], []
    original_popen = sessions.subprocess.Popen
    original_close = sessions._Session.close

    def start(*args, **kwargs):
        process = original_popen(*args, **kwargs)
        processes.append(process)
        spawned.set()
        if not release.wait(5):
            process.kill()
            process.wait()
            raise AssertionError("Test did not release process startup")
        return process

    def close(session):
        closed.append(session)
        return original_close(session)

    monkeypatch.setattr(sessions.subprocess, "Popen", start)
    monkeypatch.setattr(sessions._Session, "close", close)
    pool, future, token = sessions._submit_pooled(
        target, Operation.standalone(_remote_pid), (), {},
    )
    try:
        assert spawned.wait(5)
        with sessions._CHANGED:
            assert pool._pending[token] is None
            pool._cancel(token)
        release.set()
        with pytest.raises(CancelledError):
            future.result(timeout=5)
        assert len(closed) == 1
        assert processes[0].poll() is not None
        with sessions._CHANGED:
            assert sessions._CHANGED.wait_for(lambda: token not in pool._pending, timeout=5)
            assert not pool._idle
    finally:
        release.set()
        sessions.close_pool(target)


@pytest.mark.parametrize("failed_reader", ["_drain_stderr", "read_handshake"])
def test_failed_session_reader_start_reaps_worker(monkeypatch, failed_reader):
    monkeypatch.setattr(sessions, "WORKER_SOURCE", "import time; time.sleep(30)")
    processes = []
    original_popen = sessions.subprocess.Popen
    original_start = sessions.threading.Thread.start

    def start_process(*args, **kwargs):
        process = original_popen(*args, **kwargs)
        processes.append(process)
        return process

    def start_thread(thread):
        target = thread._target
        if target is not None and target.__name__ == failed_reader:
            raise RuntimeError("reader thread unavailable")
        return original_start(thread)

    monkeypatch.setattr(sessions.subprocess, "Popen", start_process)
    monkeypatch.setattr(sessions.threading.Thread, "start", start_thread)
    target = LoopbackTransport()
    try:
        with pytest.raises(RuntimeError, match="reader thread unavailable"):
            sessions.call_pooled(target, Operation.standalone(_remote_pid))
        assert len(processes) == 1
        process, = processes
        assert process.poll() is not None
        assert all(stream.closed for stream in (process.stdin, process.stdout, process.stderr))
    finally:
        sessions.close_pool(target)
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()


@pytest.mark.parametrize("timeout", [10, 30])
def test_idle_deadline_uses_target_configuration(loopback, timeout):
    from dataclasses import replace

    target = replace(loopback, pool_idle_seconds=timeout)

    async def exercise():
        before = time.monotonic()
        await target.call_async(Operation.standalone(_remote_pid))
        after = time.monotonic()
        with sessions._CHANGED:
            (deadline, _), = sessions._POOLS[target]._idle
        assert before + timeout <= deadline <= after + timeout

    try:
        asyncio.run(exercise())
    finally:
        target.close()


@pytest.mark.parametrize("reject", [False, True])
def test_pool_submission_releases_registration_on_failure_or_immediate_completion(monkeypatch, reject):
    from concurrent.futures import Future

    pool = sessions.SshSessionPool(LoopbackTransport())
    future = Future()
    future.set_result(42)
    tokens = []

    def submit(function, operation, args, kwargs, token):
        tokens.append(token)
        assert pool._pending == {token: None}
        if reject:
            raise RuntimeError("executor rejected submission")
        return future

    monkeypatch.setattr(pool._executor, "submit", submit)
    try:
        with sessions._CHANGED:
            if reject:
                with pytest.raises(RuntimeError, match="executor rejected submission"):
                    pool._submit(Operation.standalone(_remote_pid), (), {})
            else:
                returned, token = pool._submit(Operation.standalone(_remote_pid), (), {})
                assert returned is future and token is tokens[0]
            assert len(tokens) == 1
            assert not pool._pending
    finally:
        pool._shutdown()


def test_expiry_removes_only_due_idle_sessions(loopback, tmp_path):
    from dataclasses import replace

    target = replace(loopback, pool_idle_seconds=30)
    started, release = tmp_path / "started", tmp_path / "release"

    async def exercise():
        first = asyncio.create_task(target.call_async(
            Operation.standalone(_wait_for_file), str(started), str(release),
        ))
        try:
            await _until(started.exists)
            oldest_pid = await target.call_async(Operation.standalone(_remote_pid))
            release.touch()
            assert await asyncio.wait_for(first, 5) == 42
            with sessions._CHANGED:
                pool = sessions._POOLS[target]
                (_, oldest), (deadline, newest) = pool._idle
                assert oldest.process.pid == oldest_pid
                assert deadline > time.monotonic()
                pool._idle[0] = (time.monotonic() - 1, oldest)
                sessions._CHANGED.notify()
            await _until(lambda: oldest.process.poll() is not None)
            assert newest.process.poll() is None
            with sessions._CHANGED:
                assert list(pool._idle) == [(deadline, newest)]
            assert await target.call_async(Operation.standalone(_remote_pid)) == newest.process.pid
        finally:
            release.touch()
            await asyncio.gather(first, return_exceptions=True)

    try:
        asyncio.run(exercise())
    finally:
        target.close()


def test_failed_expiry_thread_start_does_not_publish_registration(loopback, monkeypatch):
    from dataclasses import replace

    target = replace(loopback, host="failed-expiry-start")
    original = sessions.threading.Thread.start

    def start(thread):
        if thread.name == "kkrunner-ssh-expiry":
            raise RuntimeError("expiry thread unavailable")
        return original(thread)

    # Isolate the initialization branch without disturbing a previously
    # started registry worker or allowing it to observe the temporary state.
    with sessions._CHANGED, monkeypatch.context() as patch:
        patch.setattr(sessions, "_EXPIRY_THREAD", None)
        patch.setattr(sessions.threading.Thread, "start", start)
        for _ in range(2):
            with pytest.raises(RuntimeError, match="expiry thread unavailable"):
                asyncio.run(target.call_async(Operation.standalone(_remote_pid)))
            assert sessions._EXPIRY_THREAD is None
            assert target not in sessions._POOLS

    try:
        assert isinstance(asyncio.run(target.call_async(Operation.standalone(_remote_pid))), int)
    finally:
        target.close()


@pytest.mark.parametrize("pool_size", [0, 2])
def test_synchronous_ssh_calls_share_session_and_reply_contract(loopback, pool_size, monkeypatch):
    from dataclasses import replace
    from kkrunner.support import client_loop

    target = replace(loopback, pool_size=pool_size)
    pid = Operation.standalone(_remote_pid)
    operation = Operation.standalone(_json_contract_case)
    monkeypatch.setattr(client_loop, "_client_loop",
                        lambda: pytest.fail("Synchronous RPC must not enter the client loop"))
    try:
        first = target.call(pid)
        assert first != os.getpid()
        assert target.call(operation, "success") == {"value": [1, 2]}
        with pytest.raises(FileNotFoundError, match="missing"):
            target.call(operation, "missing")
        second = asyncio.run(target.call_async(pid))
        if pool_size:
            assert first == second
            assert target.call(pid) == first
        assert target.call(operation, "success") == {"value": [1, 2]}
    finally:
        target.close()


@pytest.mark.parametrize("pool_size", [0, 1, 2])
def test_synchronous_rpc_timeout_retires_blocked_transport(loopback, pool_size):
    from dataclasses import replace

    target = replace(loopback, pool_size=pool_size)
    pid = Operation.standalone(_remote_pid)
    try:
        first = target.call(pid)
        with pytest.raises(TimeoutError):
            target.call(pid, 30, rpc_timeout=0.1)
        assert target.call(pid, rpc_timeout=5) != first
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
                with sessions._CHANGED:
                    assert len(sessions._POOLS[target]._pending) == 1
                assert not active.done()
            finally:
                release.touch()
            assert active.result(timeout=5) == 42
        assert target.call(pid, rpc_timeout=5) == first
    finally:
        target.close()
