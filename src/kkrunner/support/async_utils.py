"""Run async operations from synchronous APIs, including inside event loops."""

import asyncio
from concurrent.futures import Future
from contextvars import copy_context
from functools import partial
from threading import Thread


def run_coro_sync(coro):
    """Run a coroutine synchronously without nesting the caller's event loop.

    A running loop requires a separate thread. Propagate its return value or
    *any* exception to the original caller instead of losing worker failures.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result = Future()

    def worker():
        try:
            result.set_result(asyncio.run(coro))
        except BaseException as exc:
            result.set_exception(exc)

    thread = Thread(target=worker)
    thread.start()
    thread.join()
    return result.result()


async def wait_for_completion(future, *, on_cancel=None):
    """Wait for actual completion without cancelling the Future being observed."""
    interrupted = None
    while not future.done():
        try:
            await asyncio.wait((future,))
        except asyncio.CancelledError as exc:
            if interrupted is None and on_cancel is not None:
                on_cancel()
            interrupted = exc
    return interrupted


async def finish_blocking(function, /, *args, **kwargs):
    """Wait for a blocking operation even when its async owner is cancelled.

    Return the actual result and any interruption separately so a completed
    transaction can still be published. Never cancel the executor Future:
    cancelling it cannot stop work that has already started in a thread.
    """
    loop = asyncio.get_running_loop()
    call = partial(copy_context().run, function, *args, **kwargs)
    future = loop.run_in_executor(None, call)
    interrupted = await wait_for_completion(future)
    return future.result(), interrupted


async def run_blocking(function, /, *args, **kwargs):
    """Run blocking work outside the loop, then propagate deferred cancellation."""
    result, interrupted = await finish_blocking(function, *args, **kwargs)
    if interrupted is not None:
        raise interrupted
    return result
