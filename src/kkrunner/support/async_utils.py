"""Drain synchronous work invoked by an asynchronous operation."""

import asyncio
from contextvars import copy_context
from functools import partial


async def finish_blocking(function, /, *args, **kwargs):
    """Wait for a blocking operation even when its async owner is cancelled.

    Return the actual result and any interruption separately so a completed
    transaction can still be published. Never cancel the executor Future:
    cancelling it cannot stop work that has already started in a thread.
    """
    loop = asyncio.get_running_loop()
    call = partial(copy_context().run, function, *args, **kwargs)
    future = loop.run_in_executor(None, call)
    interrupted = None
    while not future.done():
        try:
            await asyncio.wait((future,))
        except asyncio.CancelledError as exc:
            interrupted = exc
    return future.result(), interrupted


async def run_blocking(function, /, *args, **kwargs):
    """Run blocking work outside the loop, then propagate deferred cancellation."""
    result, interrupted = await finish_blocking(function, *args, **kwargs)
    if interrupted is not None:
        raise interrupted
    return result
