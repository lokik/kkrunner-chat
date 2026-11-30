"""Shared internal asyncio loop across callers and cancellation boundaries."""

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
