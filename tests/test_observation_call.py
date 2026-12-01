"""Shared subscribed observation owns invocation cleanup."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from kkrunner.targets.calls import Call


@pytest.mark.parametrize("outcome", ["success", "failure", "cancelled"])
def test_target_follow_releases_call(outcome):
    from types import SimpleNamespace
    from contextlib import nullcontext
    from kkrunner.targets import Target
    from kkrunner.client.output import OutputObservers

    async def exercise():
        facts = {"state": "finished"}
        failure = {"failure": RuntimeError("observation failed"),
                   "cancelled": asyncio.CancelledError()}.get(outcome)
        call = SimpleNamespace(wait=AsyncMock(return_value=facts, side_effect=failure),
                               close=AsyncMock(return_value=None))
        target = Target()
        target.open_call = AsyncMock(return_value=call)
        subscription = OutputObservers()
        completion = AsyncMock()
        with nullcontext() if failure is None else pytest.raises(type(failure)):
            assert await target.follow(None, "saved", lambda *_: None,
                                       subscription=subscription, completion=completion) is facts
        call.wait.assert_awaited_once_with(subscription, completion=completion)
        call.close.assert_awaited_once_with()

    asyncio.run(exercise())


@pytest.mark.parametrize("observe_only, write_fails", [(True, False), (False, False), (False, True)])
def test_cancel_control_respects_call_ownership(observe_only, write_fails):
    async def exercise():
        release = asyncio.Event()
        facts = {"state": "finished"}

        async def invoke(*args):
            await release.wait()
            return facts

        send = AsyncMock(side_effect=OSError("closed") if write_fails else None)
        call = Call(invoke, send, observe_only=observe_only)
        try:
            if observe_only:
                with pytest.raises(RuntimeError, match="Observation-only"):
                    await call.cancel()
                send.assert_not_awaited()
            elif write_fails:
                with pytest.raises(OSError, match="closed"):
                    await call.cancel()
                send.assert_awaited_once_with(b"cancel")
            else:
                await call.cancel()
                send.assert_awaited_once_with(b"cancel")
            # A failed control write must not retire the invocation.
            release.set()
            assert await call.wait() == facts
        finally:
            await call.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("write_fails", [False, True])
def test_completion_forwarding_survives_subscription_control_write(write_fails):
    from kkrunner.client.output import OutputObservers

    async def exercise():
        loop = asyncio.get_running_loop()
        terminal, completion = loop.create_future(), loop.create_future()
        changing, released = asyncio.Event(), asyncio.Event()
        subscription = OutputObservers(lambda *_: None)
        commands = []

        async def send(command):
            commands.append(command)
            if command == b"follow":
                changing.set()
                if write_fails:
                    raise OSError("closed")
                try:
                    await asyncio.Future()
                finally:
                    released.set()
            else:
                terminal.set_result({"state": "finished"})

        call = Call(lambda *_: terminal, send, output=False)
        try:
            waiting = asyncio.create_task(call.wait(subscription, completion=completion))
            await asyncio.wait_for(changing.wait(), 1)
            completion.set_result({"state": "finished"})
            assert await asyncio.wait_for(waiting, 1) == {"state": "finished"}
            assert commands == [b"follow", b"complete"]
            assert write_fails or released.is_set()
        finally:
            await call.close()

    asyncio.run(exercise())


def test_completion_control_failure_does_not_cancel_invocation():
    from kkrunner.client.output import OutputObservers

    async def exercise():
        loop = asyncio.get_running_loop()
        terminal = loop.create_future()
        facts = {"state": "finished"}
        send = AsyncMock(side_effect=OSError("cannot send completion"))
        call = Call(lambda *_: terminal, send)
        try:
            completion = loop.create_future()
            completion.set_result(None)
            with pytest.raises(OSError, match="cannot send completion"):
                await asyncio.wait_for(call.wait(
                    OutputObservers(lambda *_: None), completion=completion,
                ), 1)
            terminal.set_result(facts)
            assert await call.wait() == facts
        finally:
            await call.close()

    asyncio.run(exercise())


def test_terminal_reply_retires_pending_completion_and_subscription():
    from kkrunner.client.output import OutputObservers

    async def exercise():
        loop = asyncio.get_running_loop()
        terminal, completion = loop.create_future(), loop.create_future()
        send = AsyncMock()
        call = Call(lambda *_: terminal, send)
        subscription = OutputObservers(lambda *_: None)
        try:
            waiting = asyncio.create_task(call.wait(subscription, completion=completion))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            facts = {"state": "finished"}
            terminal.set_result(facts)
            assert await asyncio.wait_for(waiting, 1) == facts
            assert not completion.done()
            completion.cancel()
            send.assert_not_awaited()
            # A subsequent subscription can wait without the retired waiter.
            assert await call.wait(subscription) == facts
        finally:
            await call.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("accepted", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_submission_prefers_real_acceptance_over_invocation_result(accepted, fails, monkeypatch):
    async def exercise():
        acceptance = {"state": "running", "remote_id": "job"}
        outcome = {"state": "failed"}
        failure = RuntimeError("invocation failed")
        ended = asyncio.Event()

        async def invoke(started, receive):
            try:
                if accepted:
                    started(acceptance)
                if fails:
                    raise failure
                return outcome
            finally:
                ended.set()

        call = Call(invoke, AsyncMock())
        try:
            await ended.wait()

            def unexpected(*args, **kwargs):
                pytest.fail("Already available submission facts need no wait")

            with monkeypatch.context() as patch:
                patch.setattr(asyncio, "wait", unexpected)
                if accepted:
                    assert await call.wait(acceptance=True) == acceptance
                elif fails:
                    with pytest.raises(RuntimeError) as error:
                        await call.wait(acceptance=True)
                    assert error.value is failure
                else:
                    assert await call.wait(acceptance=True) == outcome
                if fails:
                    with pytest.raises(RuntimeError) as error:
                        await call.wait()
                    assert error.value is failure
                else:
                    assert await call.wait() == outcome
        finally:
            await call.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("acceptance_wait", [False, True])
def test_cancelled_wait_does_not_retire_invocation(acceptance_wait):
    from kkrunner.client.output import OutputObservers

    async def exercise():
        release = asyncio.Event()
        acceptance = {"state": "running", "remote_id": "job"}
        outcome = {"state": "finished"}

        async def invoke(started, receive):
            await release.wait()
            started(acceptance)
            return outcome

        call = Call(invoke, AsyncMock())
        subscription = None if acceptance_wait else OutputObservers(lambda *_: None)
        try:
            waiting = asyncio.create_task(call.wait(subscription, acceptance=acceptance_wait))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            second = asyncio.create_task(call.wait(subscription, acceptance=acceptance_wait))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            release.set()
            assert await second == (acceptance if acceptance_wait else outcome)
            assert await call.wait(acceptance=True) == acceptance
            assert await call.wait() == outcome
        finally:
            await call.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("outcome", ["pending", "finished", "failed"])
def test_local_close_retires_owned_task_without_control_write(outcome):
    from kkrunner.targets import LocalTarget
    from kkrunner.targets.contracts import Operation

    async def exercise():
        entered, released = asyncio.Event(), asyncio.Event()

        async def invoke(request, **options):
            entered.set()
            try:
                if outcome == "pending":
                    await asyncio.Future()
                if outcome == "failed":
                    raise RuntimeError("native failure")
                return {"state": "finished"}
            finally:
                released.set()

        call = await LocalTarget().open_call(Operation.standalone(invoke), {}, lambda *_: None)
        await entered.wait()
        await call.close()
        assert released.is_set()
        assert call._task.done()
        if outcome == "pending":
            assert call._task.cancelled()
        elif outcome == "failed":
            with pytest.raises(RuntimeError, match="native failure"):
                await call.wait()
        else:
            assert await call.wait() == {"state": "finished"}
        await call.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("graceful", [False, True])
def test_ssh_close_gives_control_eof_before_retiring_task(monkeypatch, graceful):
    from types import SimpleNamespace
    from kkrunner.targets.implementations.ssh import follow

    async def exercise():
        eof, entered, released = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def invoke(*args, **kwargs):
            entered.set()
            try:
                await eof.wait()
                if not graceful:
                    await asyncio.Future()
                return {"state": "finished"}
            finally:
                released.set()

        process = SimpleNamespace(stdin=SimpleNamespace(is_closing=eof.is_set, close=eof.set))
        monkeypatch.setattr(follow, "follow_framed_command", invoke)
        call = follow.open_framed_call(process, lambda *_: None)
        await entered.wait()
        if not graceful:
            original = asyncio.wait

            async def short_grace(tasks, *, timeout):
                assert eof.is_set()
                assert tuple(tasks) == (call._task,)
                return await original(tasks, timeout=0)

            monkeypatch.setattr(asyncio, "wait", short_grace)
        await call.close()
        assert eof.is_set()
        assert released.is_set()
        assert call._task.done()
        if graceful:
            assert await call.wait() == {"state": "finished"}
        else:
            assert call._task.cancelled()

    asyncio.run(exercise())


def test_plain_wait_creates_no_control_tasks(monkeypatch):
    async def exercise():
        terminal = asyncio.get_running_loop().create_future()
        call = Call(lambda *_: terminal, AsyncMock())
        facts = {"state": "finished"}
        asyncio.get_running_loop().call_soon(terminal.set_result, facts)

        def unexpected(*args, **kwargs):
            pytest.fail("Unsubscribed wait must not create control tasks")

        monkeypatch.setattr(asyncio, "create_task", unexpected)
        assert await call.wait() is facts

    asyncio.run(exercise())


def test_completion_without_subscription_creates_only_completion_forwarder():
    async def exercise():
        terminal = asyncio.get_running_loop().create_future()
        facts = {"state": "finished"}

        async def send(command):
            assert command == b"complete"
            terminal.set_result(facts)

        control = AsyncMock(side_effect=send)
        call = Call(lambda *_: terminal, control)
        completion = asyncio.get_running_loop().create_future()
        completion.set_result(None)
        try:
            assert await asyncio.wait_for(call.wait(completion=completion), 1) == facts
            control.assert_awaited_once()
        finally:
            await call.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("transport", ["local", "ssh"])
@pytest.mark.parametrize("outcome", ["finished", "failed", "cancelled"])
def test_completed_invocation_needs_no_control_tasks_or_cleanup_wait(transport, outcome, monkeypatch):
    from kkrunner.client.output import OutputObservers

    async def exercise():
        closed = []

        async def retire(task):
            assert task.done()
            if not closed:
                closed.append(True)

        terminal = asyncio.get_running_loop().create_future()
        call = Call(lambda *_: terminal, AsyncMock(), retire=retire if transport == "ssh" else None)
        if outcome == "finished":
            terminal.set_result({"state": "finished"})
        elif outcome == "failed":
            terminal.set_exception(RuntimeError("native failure"))
        else:
            terminal.cancel()

        def unexpected(*args, **kwargs):
            pytest.fail("A completed invocation requires no asynchronous cleanup wait")

        with monkeypatch.context() as patch:
            for name in ("wait", "wait_for", "gather", "shield", "create_task"):
                patch.setattr(asyncio, name, unexpected)
            completion = AsyncMock()
            subscription = OutputObservers(lambda *_: None)
            if outcome == "failed":
                with pytest.raises(RuntimeError, match="native failure"):
                    await call.wait(subscription, completion=completion)
            elif outcome == "cancelled":
                with pytest.raises(asyncio.CancelledError):
                    await call.wait(subscription, completion=completion)
            else:
                assert await call.wait(subscription, completion=completion) == {"state": "finished"}
            completion.assert_not_awaited()
            await call.close()
            await call.close()
        assert len(closed) == int(transport == "ssh")
        if outcome == "failed":
            with pytest.raises(RuntimeError, match="native failure"):
                await call.wait()
        elif outcome == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await call.wait()
        else:
            assert await call.wait() == {"state": "finished"}

    asyncio.run(exercise())


@pytest.mark.parametrize("outcome", ["absent", "unknown", "invalid", "terminal"])
def test_failed_control_close_still_retires_invocation(outcome, caplog):
    async def exercise():
        entered, released = asyncio.Event(), asyncio.Event()
        facts = {"state": "failed", "return_code": 7}

        async def invoke(started, receive):
            entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                if outcome != "absent":
                    return {"unknown": {"state": "unknown"}, "invalid": {"state": "not-a-state"},
                            "terminal": facts}[outcome]
                raise
            finally:
                released.set()

        async def retire(task):
            raise OSError("control close failed")

        call = Call(invoke, AsyncMock(), retire=retire)
        await entered.wait()
        if outcome == "terminal":
            assert await call.close() is facts
            assert "control close failed" in caplog.text
        else:
            with pytest.raises(OSError, match="control close failed"):
                await call.close()
        assert released.is_set()
        assert call._task.cancelled() is (outcome == "absent")

    asyncio.run(exercise())


@pytest.mark.parametrize("cleanup_error", [OSError, asyncio.CancelledError])
def test_target_follow_preserves_confirmed_result_during_cleanup(cleanup_error):
    from types import SimpleNamespace
    from kkrunner.targets import Target

    async def exercise():
        facts = {"state": "finished", "return_code": 7}
        call = SimpleNamespace(wait=AsyncMock(return_value=facts),
                               close=AsyncMock(side_effect=cleanup_error()))
        target = Target()
        target.open_call = AsyncMock(return_value=call)
        assert await target.follow(None, "saved", lambda *_: None) is facts
        call.close.assert_awaited_once()

    asyncio.run(exercise())


@pytest.mark.parametrize("terminal", [False, True])
def test_interrupted_follow_keeps_only_confirmed_exit(terminal):
    from kkrunner.targets import LocalTarget
    from kkrunner.targets.contracts import Operation

    async def exercise():
        entered = asyncio.Event()
        facts = {"state": "failed", "return_code": 7} if terminal else {"state": "unknown"}

        async def invoke(identity, **options):
            entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                return facts

        task = asyncio.create_task(LocalTarget().follow(
            Operation.standalone(invoke), "saved", lambda *_: None,
        ))
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        if terminal:
            assert await asyncio.wait_for(task, 2) is facts
        else:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)

    asyncio.run(exercise())


@pytest.mark.parametrize("outcome", ["finished", "failed", "pending"])
@pytest.mark.parametrize("forward", [False, True])
def test_interrupted_wait_preserves_only_received_outcomes(outcome, forward):
    async def exercise():
        release = asyncio.Event()
        facts = {"state": "finished", "return_code": 0}
        failure = OSError("native failure")

        async def invoke(_, receive):
            await release.wait()
            waiter.cancel()
            if outcome == "pending":
                await asyncio.Future()
            if outcome == "failed":
                raise failure
            return facts

        completion = asyncio.get_running_loop().create_future()
        call = Call(invoke, None, submitting=False)
        waiter = asyncio.create_task(call.wait(completion=completion if forward else None))
        try:
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            release.set()
            if outcome == "pending":
                with pytest.raises(asyncio.CancelledError):
                    await waiter
            elif outcome == "failed":
                with pytest.raises(OSError) as caught:
                    await waiter
                assert caught.value is failure
            else:
                assert await waiter is facts
            assert not completion.done()
        finally:
            completion.cancel()
            await call.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("retirement", ["invalid", "unknown", "failure", "terminal"])
@pytest.mark.parametrize("interrupted", [False, True])
def test_follow_retires_once_without_replacing_primary_failure(retirement, interrupted):
    from types import SimpleNamespace
    from kkrunner.targets import Target

    async def exercise():
        error = asyncio.CancelledError() if interrupted else OSError("observation failed")
        terminal = {"state": "failed", "return_code": 7}
        reply = {
            "invalid": {"state": "not-a-state"},
            "unknown": {"state": "unknown"},
            "terminal": terminal,
        }.get(retirement)
        call = SimpleNamespace(
            wait=AsyncMock(side_effect=error),
            close=AsyncMock(return_value=reply, side_effect=OSError("cleanup failed")
                            if retirement == "failure" else None),
        )
        target = Target()
        target.open_call = AsyncMock(return_value=call)
        if retirement == "terminal":
            assert await target.follow(None, "saved", lambda *_: None) is terminal
        else:
            with pytest.raises(type(error)) as caught:
                await target.follow(None, "saved", lambda *_: None)
            assert caught.value is error
        call.close.assert_awaited_once_with()

    asyncio.run(exercise())


def test_live_call_close_preserves_native_error_and_deferred_interrupt(monkeypatch):
    from threading import get_ident
    from kkrunner.backends import DirectBackend
    from tests._helpers import execution_configuration, native_call_run
    from kkrunner.runs import run as run_module

    client = execution_configuration(DirectBackend)
    binding = native_call_run(client.backend, client.target)
    caller = get_ident()
    calls = []
    error = OSError("native close failed")
    interrupt = KeyboardInterrupt("requester interrupted")
    original_wait = run_module.wait_on_client_loop

    class Call:
        async def close(self):
            assert get_ident() != caller
            calls.append("close")
            raise error

    def unexpected_loop(*args, **kwargs):
        pytest.fail("No invocation needs to be closed")

    with monkeypatch.context() as patch:
        patch.setattr(run_module, "wait_on_client_loop", unexpected_loop)
        assert binding._close_call() == (None, None)

    binding._call = Call()

    def wait(*args, **kwargs):
        assert kwargs["cancel_on_interrupt"] is False
        value, native_error, interrupted = original_wait(*args, **kwargs)
        assert value is None and native_error is error and interrupted is None
        return value, native_error, interrupt

    monkeypatch.setattr("kkrunner.runs.run.wait_on_client_loop", wait)
    assert binding._close_call() == (error, interrupt)
    monkeypatch.setattr(run_module, "wait_on_client_loop", unexpected_loop)
    assert binding._close_call() == (None, None)
    assert binding._close_call() == (None, None)
    assert calls == ["close"]
