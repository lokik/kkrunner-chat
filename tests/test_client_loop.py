"""Shared internal asyncio loop across callers and cancellation boundaries."""

from kkrunner import FilePlan
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from threading import Barrier, Event

import pytest

from kkrunner.support.client_loop import run_on_client_loop


def test_client_loop_is_reused_across_caller_threads():
    barrier = Barrier(2)
    value = ContextVar("value")

    async def inspect():
        return asyncio.get_running_loop(), value.get()

    def call(number):
        value.set(number)
        barrier.wait(timeout=5)
        return asyncio.run(run_on_client_loop(inspect))

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = [pool.submit(call, n) for n in (1, 2)]
        a, b = first.result(timeout=5), second.result(timeout=5)
    assert a[0] is b[0]
    assert (a[1], b[1]) == (1, 2)


def test_client_loop_does_not_return_cancelled_waiter_before_cleanup():
    entered, cleaned = Event(), Event()

    async def work():
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.02)
            cleaned.set()

    async def scenario():
        task = asyncio.create_task(run_on_client_loop(work))
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert cleaned.is_set()

    asyncio.run(scenario())


def test_client_loop_survives_base_exception_and_allows_nested_async_call():
    async def fail():
        raise SystemExit(42)

    async def nested():
        async def inner():
            return asyncio.get_running_loop()
        return await run_on_client_loop(inner), asyncio.get_running_loop()

    async def scenario():
        with pytest.raises(SystemExit) as caught:
            await run_on_client_loop(fail)
        assert caught.value.code == 42
        a, b = await run_on_client_loop(nested)
        assert a is b
        assert a is not asyncio.get_running_loop()

    asyncio.run(scenario())


def test_public_runs_reuse_one_internal_loop_for_sync_and_async_callers(tmp_path, monkeypatch):
    import sys
    from kkrunner import ExecutionSpec
    from kkrunner.backends import DirectBackend
    from kkrunner.client import ExecutionClient

    client = ExecutionClient(DirectBackend)
    runs = [client.create_run(ExecutionSpec(
        (sys.executable, "-c", "print('done')"),
        file_plan=FilePlan(directory=tmp_path, output_file=f"{n}.out"),
    )) for n in range(3)]
    loops = []

    for run in runs:
        original = run._binding.submit

        async def submit(*args, original=original, **kwargs):
            loops.append(asyncio.get_running_loop())
            return await original(*args, **kwargs)

        monkeypatch.setattr(run._binding, "submit", submit)

    async def scenario():
        caller = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            sync_result = pool.submit(runs[0].run)
            results = await asyncio.gather(runs[1].run_async(), runs[2].run_async())
            assert sync_result.result(timeout=5).return_code == 0
        assert all(result.return_code == 0 for result in results)
        assert len(loops) == 3 and all(loop is loops[0] for loop in loops)
        assert loops[0] is not caller

    asyncio.run(scenario())


def test_nested_synchronous_client_loop_call_is_rejected():
    from kkrunner.support.client_loop import run_on_client_loop_sync

    async def inner():
        return None

    async def work():
        with pytest.raises(RuntimeError, match="Use the async API"):
            run_on_client_loop_sync(inner)

    run_on_client_loop_sync(work)


def test_sync_native_client_uses_caller_thread_and_file_adapters_share_run_loop(monkeypatch):
    from kkrunner.client import ExecutionClient
    from kkrunner.client.file_access import FileAccess
    from kkrunner.support.client_loop import run_on_client_loop_sync

    from types import SimpleNamespace
    from kkrunner.execution import RunState

    client = ExecutionClient(target="example")
    access = FileAccess(client.target)
    execution = SimpleNamespace(target=client.target, backend=client.backend, backend_id="job")
    loops = []

    async def inspect(*args, **kwargs):
        loops.append(asyncio.get_running_loop())
        return args, kwargs

    def call(target, operation, argument):
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        if operation.method == "status":
            return [{"state": "running"} for _ in argument]
        assert operation.method == "cancel"
        return {"state": "cancelled"}

    monkeypatch.setattr(type(client.target), "call", call)
    monkeypatch.setattr(access, "_remote_cleanup", inspect)

    async def get_loop():
        return asyncio.get_running_loop()

    shared = run_on_client_loop_sync(get_loop)
    assert client.status(execution)[0].state is RunState.RUNNING
    assert client.cancel(execution).state is RunState.CANCELLED
    assert access.inspect_remote_files("run", ["path"]) == (("run", ["path"]), {})
    expected = {"path": "digest"}
    assert access.delete_remote_files("run", expected) == (
        ("run", ("path",)), {"expected": expected},
    )
    assert loops == [shared] * 2


def test_sync_history_adapters_share_client_loop(monkeypatch):
    from kkrunner import RunManager, MemoryRunStore
    from kkrunner.support.client_loop import run_on_client_loop_sync

    manager = RunManager(MemoryRunStore())
    loops = []

    async def inspect(*args, **kwargs):
        loops.append(asyncio.get_running_loop())
        return args, kwargs

    for name in ("complete", "collect_files", "reconcile_acknowledgements",
                 "refresh"):
        monkeypatch.setattr(manager, name + "_async", inspect)

    async def get_loop():
        return asyncio.get_running_loop()

    shared = run_on_client_loop_sync(get_loop)
    assert manager.complete("record", "status") == (("record", "status"), {})
    assert manager.collect_files("record") == (("record",), {})
    assert manager.reconcile_acknowledgements("record") == (("record",), {})
    assert manager.refresh(("record",), retrieve_ended=True) == (
        (("record",),), {"on_error": None, "retrieve_ended": True},
    )
    assert loops == [shared] * 4


def test_async_native_client_operations_share_run_loop_and_forward_cancellation(monkeypatch):
    from types import SimpleNamespace

    from kkrunner.backends import DirectBackend
    from kkrunner.client import ExecutionClient
    from kkrunner.execution import RunState
    from kkrunner.support.client_loop import run_on_client_loop_sync

    client = ExecutionClient(DirectBackend)
    execution = SimpleNamespace(target=client.target, backend=client.backend, backend_id="job")
    blocked = SimpleNamespace(target=client.target, backend=client.backend, backend_id="blocked")
    loops = []
    entered, cleaned = Event(), Event()

    async def call(target, operation, *args):
        loops.append(asyncio.get_running_loop())
        if operation.method == "status":
            if args[0] == ["blocked"]:
                entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cleaned.set()
            return [{"state": "finished"} for _ in args[0]]
        assert operation.method == "cancel"
        return {"state": "cancelled"}

    monkeypatch.setattr(type(client.target), "call_async", call)

    async def get_loop():
        return asyncio.get_running_loop()

    shared = run_on_client_loop_sync(get_loop)

    async def scenario():
        assert asyncio.get_running_loop() is not shared
        pending = asyncio.create_task(client.status_async(blocked))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            status, = await asyncio.wait_for(client.status_async(execution), 5)
            assert status.state is RunState.FINISHED
            status = await asyncio.wait_for(client.cancel_async(execution), 5)
            assert status.state is RunState.CANCELLED
        finally:
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(pending, 5)
        assert cleaned.is_set()

    asyncio.run(scenario())
    assert loops == [shared] * 3
