"""Shared internal asyncio loop across callers and cancellation boundaries."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from threading import Barrier, Event

import pytest

from kkrunner.support.client_loop import run_on_client_loop_sync


def test_client_loop_is_reused_across_caller_threads():
    barrier = Barrier(2)
    value = ContextVar("value")

    async def inspect():
        return asyncio.get_running_loop(), value.get()

    def call(number):
        value.set(number)
        barrier.wait(timeout=5)
        return run_on_client_loop_sync(inspect)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = [pool.submit(call, n) for n in (1, 2)]
        a, b = first.result(timeout=5), second.result(timeout=5)
    assert a[0] is b[0]
    assert (a[1], b[1]) == (1, 2)


@pytest.mark.parametrize("stage", ["cancel", "drain", "reply", "error", KeyboardInterrupt, SystemExit, asyncio.CancelledError])
def test_caller_interruption_preserves_actual_native_completion(monkeypatch, stage):
    from concurrent.futures import Future
    from kkrunner.support import client_loop

    entered, release, cleaned = Event(), Event(), Event()
    native_error = isinstance(stage, type)
    failure = stage("native rejection") if native_error else OSError("native rejection")
    async def inspect():
        return asyncio.get_running_loop()

    loop = run_on_client_loop_sync(inspect) if native_error else None
    interrupt = KeyboardInterrupt("caller interrupted")

    class InterruptedFuture(Future):
        interrupted = False

        def result(self, timeout=None):
            if self.interrupted:
                return super().result(timeout)
            self.interrupted = True
            if stage in ("reply", "error"):
                super().result(timeout)
            else:
                assert entered.wait(5)
                if stage == "drain":
                    release.set()
            raise interrupt

    async def work():
        entered.set()
        try:
            if stage == "cancel":
                await asyncio.Event().wait()
            if stage == "drain":
                assert await asyncio.to_thread(release.wait, 5)
            if native_error or stage == "error":
                raise failure
            return "confirmed"
        finally:
            await asyncio.sleep(0)
            cleaned.set()

    if not native_error:
        monkeypatch.setattr(client_loop, "Future", InterruptedFuture)
    if stage == "drain":
        submit = client_loop._submit

        def uncancellable(*args):
            future, _ = submit(*args)
            return future, lambda: pytest.fail("Cleanup must not be cancelled by its waiter")

        monkeypatch.setattr(client_loop, "_submit", uncancellable)
    value, error, interrupted = client_loop.wait_on_client_loop(work, cancel_on_interrupt=stage != "drain")
    assert interrupted is (None if native_error else interrupt)
    assert cleaned.is_set()
    if native_error:
        assert error is failure and value is None
        assert run_on_client_loop_sync(inspect) is loop
    elif stage == "cancel":
        assert isinstance(error, asyncio.CancelledError)
        assert value is None
    elif stage == "error":
        assert error is failure and value is None
    else:
        assert value == "confirmed" and error is None


def test_nested_synchronous_client_loop_call_is_rejected(monkeypatch):
    from tests._helpers import native_run

    job = native_run(backend_id="existing", detached=True)
    monkeypatch.setattr(job, "_cancel_native", lambda *a: pytest.fail("Cancellation cannot reach native I/O"))

    async def inner():
        return None

    async def work():
        for call in (lambda: run_on_client_loop_sync(inner), job.cancel):
            with pytest.raises(RuntimeError, match="Blocking KKRunner operations"):
                call()

    run_on_client_loop_sync(work)
    assert job._cancel_future is None


