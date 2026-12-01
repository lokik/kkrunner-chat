"""The synchronous cancellation caller owns publication and interruption."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident

import pytest

from kkrunner import RunState
from kkrunner.execution import ExecutionStatus
from kkrunner.support import client_loop
from kkrunner.support.client_loop import run_on_client_loop_sync
from tests._helpers import native_run, live_cancel


class Binding:
    @live_cancel
    async def cancel(self, record):
        raise AssertionError("Unexpected native cancellation")


def running():
    binding = Binding()
    run = native_run(binding, initial_status=ExecutionStatus(RunState.RUNNING),
                     backend_id="native-1", detached=True)
    return run, binding


def test_confirmed_cancellation_is_committed_on_requester_after_publication_interrupt(monkeypatch):
    run, binding = running()
    caller = get_ident()
    status = ExecutionStatus(RunState.CANCELLED, return_code=-15)
    interruption = KeyboardInterrupt("publication interrupted")
    calls = []
    attempts = []
    original = run._publish_cancellation

    @live_cancel
    async def cancel(record):
        assert get_ident() != caller
        calls.append(record.execution.backend_id)
        return status

    def publish(reply, before):
        assert get_ident() == caller
        attempts.append(reply)
        if len(attempts) == 1:
            raise interruption
        return original(reply, before)

    monkeypatch.setattr(binding, "cancel", cancel)
    monkeypatch.setattr(run, "_publish_cancellation", publish)
    with pytest.raises(KeyboardInterrupt) as caught:
        run.cancel()
    assert caught.value is interruption
    assert calls == ["native-1"]
    assert attempts == [status, status]
    assert run.state is RunState.CANCELLED
    assert run.record.return_code == -15
    assert run._cancel_future is None
    assert run.cancel() is None


@pytest.mark.parametrize("fails", [False, True])
def test_interrupted_requester_does_not_replace_shared_outcome(monkeypatch, fails):
    run, binding = running()
    entered, release, joined = Event(), Event(), Event()
    status = ExecutionStatus(RunState.CANCELLED, return_code=-15)
    interruption = KeyboardInterrupt("requester interrupted")
    failure = OSError("native cancellation failed")
    calls = []
    original_wait = client_loop.wait_on_client_loop

    @live_cancel
    async def cancel(record):
        import asyncio
        calls.append(record.execution.backend_id)
        entered.set()
        assert await asyncio.to_thread(release.wait, 5)
        if fails:
            raise failure
        return status

    def wait_for_native(*args, **kwargs):
        assert kwargs["cancel_on_interrupt"] is False
        value, error, interrupted = original_wait(*args, **kwargs)
        assert interrupted is None
        return value, error, interruption

    monkeypatch.setattr(binding, "cancel", cancel)
    monkeypatch.setattr(client_loop, "wait_on_client_loop", wait_for_native)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(run.cancel)
        try:
            assert entered.wait(5)
            pending = run._cancel_future
            original_result = pending.result

            def join(*args, **kwargs):
                joined.set()
                return original_result(*args, **kwargs)

            monkeypatch.setattr(pending, "result", join)
            second = pool.submit(run.cancel)
            assert joined.wait(5)
        finally:
            release.set()
        with pytest.raises(KeyboardInterrupt) as caught:
            first.result(timeout=5)
        assert caught.value is interruption
        if fails:
            assert caught.value.__cause__ is failure
            with pytest.raises(OSError) as shared:
                second.result(timeout=5)
            assert shared.value is failure
        else:
            assert second.result(timeout=5) == status
    assert calls == ["native-1"]
    assert run.state is (RunState.RUNNING if fails else RunState.CANCELLED)
    assert run.record.return_code == (None if fails else -15)
    assert run._cancel_future is None


def test_blocking_cancel_rejects_internal_output_callback():
    run, _ = running()

    async def callback():
        with pytest.raises(RuntimeError, match="client loop"):
            run.cancel()

    run_on_client_loop_sync(callback)
    assert run.state is RunState.RUNNING
    assert run._cancel_future is None
