"""The synchronous cancellation caller owns publication and interruption."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident

import pytest

from kkrunner import RunState
from kkrunner.execution import ExecutionStatus
from kkrunner.support.client_loop import run_on_client_loop_sync
from tests._helpers import native_run


class Binding:
    def cancel(self, identity, *, detached):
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

    def cancel(identity, *, detached):
        assert get_ident() == caller
        calls.append(identity)
        return status, None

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
    assert run.return_code == -15
    assert run._cancel_future is None
    assert run.cancel() is None


def test_interrupted_requester_does_not_replace_shared_confirmed_reply(monkeypatch):
    import asyncio
    from kkrunner.backends import configured_backend
    from kkrunner.client import backend_execution

    entered, release, joined = Event(), Event(), Event()
    status = ExecutionStatus(RunState.CANCELLED, return_code=-15)
    interruption = KeyboardInterrupt("requester interrupted")
    calls = []
    original_wait = backend_execution.wait_on_client_loop

    class Call:
        observe_only = False

        async def cancel(self):
            calls.append("native-1")
            entered.set()
            assert await asyncio.to_thread(release.wait, 5)

        async def wait(self):
            return {"state": "cancelled", "return_code": -15}

    binding = backend_execution.ExecutionBinding(configured_backend("direct"), object())
    binding._call = Call()
    run = native_run(binding, initial_status=ExecutionStatus(RunState.RUNNING),
                     backend_id="native-1", detached=True)

    def wait_for_native(*args, **kwargs):
        assert kwargs["cancel_on_interrupt"] is False
        completed, interrupted = original_wait(*args, **kwargs)
        assert interrupted is None
        return completed, interruption

    monkeypatch.setattr(backend_execution, "wait_on_client_loop", wait_for_native)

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
        assert second.result(timeout=5) == status
    assert calls == ["native-1"]
    assert run.state is RunState.CANCELLED
    assert run.return_code == -15
    assert run._cancel_future is None


def test_blocking_cancel_rejects_internal_output_callback():
    run, _ = running()

    async def callback():
        with pytest.raises(RuntimeError, match="client loop"):
            run.cancel()

    run_on_client_loop_sync(callback)
    assert run.state is RunState.RUNNING
    assert run._cancel_future is None
