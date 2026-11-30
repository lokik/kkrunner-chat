"""One lazy process-local asyncio loop for internal client operations.

Only this boundary schedules operations across loops. Cancellation of an
external waiter is forwarded to the operation, and its actual completion
is awaited before control returns to the caller.
"""

import asyncio
import atexit
import os
from concurrent.futures import Future
from threading import Lock, Thread


_lock = Lock()
_loop = None
_thread = None


def _serve(loop):
    asyncio.set_event_loop(loop)
    try:
        loop.run_forever()
    finally:
        try:
            tasks = asyncio.all_tasks(loop)
            for task in tasks:
                task.cancel()
            if tasks:
                loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            # At interpreter exit the thread pool has already been joined.
            # shutdown_default_executor() would start another thread here.
            loop.close()


def _client_loop():
    global _loop, _thread
    with _lock:
        if _loop is None:
            loop = asyncio.new_event_loop()
            thread = Thread(target=_serve, args=(loop,), name="kkrunner-client-loop", daemon=True)
            try:
                thread.start()
            except BaseException:
                loop.close()
                raise
            _loop, _thread = loop, thread
        return _loop


def _after_fork():
    # The parent's thread no longer exists in a forked process.
    global _lock, _loop, _thread
    _lock = Lock()
    _loop = _thread = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


@atexit.register
def _shutdown():
    if _loop is not None and not _loop.is_closed():
        _loop.call_soon_threadsafe(_loop.stop)
        _thread.join()


def _submit(loop, function, args, kwargs):
    """Expose completion, not the cancellable proxy of a running asyncio task."""
    completion = Future()
    completion.set_running_or_notify_cancel()
    task = None

    async def invoke():
        try:
            return await function(*args, **kwargs), None
        except BaseException as exc:
            # Even SystemExit/KeyboardInterrupt are results of this operation,
            # not reasons to terminate the shared event loop.
            return None, exc

    def publish(finished):
        if finished.cancelled():
            completion.set_exception(asyncio.CancelledError())
            return
        value, error = finished.result()
        if error is None:
            completion.set_result(value)
        else:
            completion.set_exception(error)

    def start():
        nonlocal task
        coroutine = invoke()
        try:
            task = loop.create_task(coroutine)
        except BaseException as exc:
            coroutine.close()
            completion.set_exception(exc)
        else:
            task.add_done_callback(publish)

    def cancel():
        if task is not None:
            task.cancel()

    loop.call_soon_threadsafe(start)
    return completion, lambda: loop.call_soon_threadsafe(cancel)


async def run_on_client_loop(function, /, *args, **kwargs):
    """Invoke an async function on the shared loop, without blocking its caller."""
    loop = _client_loop()
    if asyncio.get_running_loop() is loop:
        return await function(*args, **kwargs)
    future, cancel = _submit(loop, function, args, kwargs)
    wrapped = asyncio.wrap_future(future)
    interrupted = None
    while not wrapped.done():
        try:
            await asyncio.wait((wrapped,))
        except asyncio.CancelledError as exc:
            if interrupted is None:
                cancel()
            interrupted = exc
    if interrupted is not None:
        wrapped.exception()
        raise interrupted
    return wrapped.result()


def run_on_client_loop_sync(function, /, *args, **kwargs):
    """Wait for an operation on the client loop without constructing a caller loop."""
    loop = _client_loop()
    try:
        current = asyncio.get_running_loop()
    except RuntimeError:
        current = None
    if current is loop:
        raise RuntimeError("Use the async API inside the KKRunner client loop")
    future, cancel = _submit(loop, function, args, kwargs)
    try:
        return future.result()
    except KeyboardInterrupt:
        if not future.done():
            cancel()
            # A caller interrupt must not release ownership before the
            # internal operation has finished its cancellation cleanup.
            while not future.done():
                try:
                    future.result()
                except BaseException:
                    pass
        raise


def schedule_on_client_loop(callback, *, immediate=False):
    """Dispatch a short control operation on the process-local client loop."""
    loop = _client_loop()
    if immediate:
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if current is loop:
            callback()
            return
    loop.call_soon_threadsafe(callback)
