"""Shared subscribed observation owns invocation cleanup."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from kkrunner.targets.calls import Call


def _call(**options):
    return Call(lambda _, receive: asyncio.get_running_loop().create_future(), AsyncMock(), **options)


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


@pytest.mark.parametrize("observe_only", [False, True])
@pytest.mark.parametrize("write_fails", [False, True])
def test_cancel_control_respects_call_ownership(observe_only, write_fails):

    async def exercise():
        send = AsyncMock(side_effect=OSError("closed") if write_fails else None)
        call = Call(lambda _, receive: asyncio.get_running_loop().create_future(), send, observe_only=observe_only)
        call.close = AsyncMock()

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

        # A failed control write does not own the invocation's lifetime.
        call.close.assert_not_awaited()

    asyncio.run(exercise())


@pytest.mark.parametrize("write_fails", [False, True])
def test_completion_forwarding_survives_subscription_control_write(write_fails):
    from kkrunner.client.output import OutputObservers

    async def exercise():
        call = _call(output=False)
        loop = asyncio.get_running_loop()
        terminal, completion = loop.create_future(), loop.create_future()
        changing, released = asyncio.Event(), asyncio.Event()
        subscription = OutputObservers(lambda *_: None)
        call._task = terminal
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

        call._send_control = send
        waiting = asyncio.create_task(call.wait(subscription, completion=lambda: completion))
        await asyncio.wait_for(changing.wait(), 1)
        completion.set_result({"state": "finished"})
        assert await asyncio.wait_for(waiting, 1) == {"state": "finished"}
        assert commands == [b"follow", b'complete {"state": "finished"}']
        assert write_fails or released.is_set()

    asyncio.run(exercise())


def test_completion_control_failure_does_not_cancel_invocation():
    from kkrunner.client.output import OutputObservers

    async def exercise():
        call = _call()
        loop = asyncio.get_running_loop()
        call._task = loop.create_future()
        completion = loop.create_future()
        call._send_control = AsyncMock(side_effect=OSError("cannot send completion"))
        completion.set_result({"state": "finished"})
        with pytest.raises(OSError, match="cannot send completion"):
            await asyncio.wait_for(call.wait(
                OutputObservers(lambda *_: None), completion=lambda: completion,
            ), 1)
        assert not call._task.done()
        call._task.cancel()

    asyncio.run(exercise())


def test_terminal_reply_retires_pending_completion_and_subscription():
    from kkrunner.client.output import OutputObservers

    async def exercise():
        call = _call()
        loop = asyncio.get_running_loop()
        call._task, completion = loop.create_future(), loop.create_future()
        call._send_control = AsyncMock()
        subscription = OutputObservers(lambda *_: None)
        waiting = asyncio.create_task(call.wait(subscription, completion=lambda: completion))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        facts = {"state": "finished"}
        call._task.set_result(facts)
        assert await asyncio.wait_for(waiting, 1) is facts
        assert completion.cancelled()
        assert subscription._waiting is None
        call._send_control.assert_not_awaited()

    asyncio.run(exercise())


@pytest.mark.parametrize("accepted", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_submission_prefers_real_acceptance_over_invocation_result(accepted, fails, monkeypatch):
    async def exercise():
        call = _call()
        acceptance = {"state": "running", "remote_id": "job"}
        outcome = {"state": "failed"}

        async def invoke():
            if accepted:
                call._started(acceptance)
            if fails:
                raise RuntimeError("invocation failed")
            return outcome

        call._task = asyncio.create_task(invoke())
        # Exercise the race where both facts are available before submission().
        await asyncio.wait((call._task,))

        def unexpected(*args, **kwargs):
            pytest.fail("Already available submission facts need no wait")

        monkeypatch.setattr(asyncio, "wait", unexpected)
        if accepted:
            assert await call.wait(acceptance=True) is acceptance
        elif fails:
            with pytest.raises(RuntimeError, match="invocation failed"):
                await call.wait(acceptance=True)
        else:
            assert await call.wait(acceptance=True) is outcome
        assert call._accepted.done() is accepted
        if fails:
            with pytest.raises(RuntimeError, match="invocation failed"):
                await call.wait()
        else:
            assert await call.wait() is outcome

    asyncio.run(exercise())


def test_cancelled_submission_wait_does_not_cancel_acceptance_or_invocation():
    async def exercise():
        call = _call()
        release = asyncio.Event()
        acceptance = {"state": "running", "remote_id": "job"}
        outcome = {"state": "finished"}

        async def invoke():
            await release.wait()
            call._started(acceptance)
            return outcome

        call._task = asyncio.create_task(invoke())
        submission = asyncio.create_task(call.wait(acceptance=True))
        await asyncio.sleep(0)
        submission.cancel()
        with pytest.raises(asyncio.CancelledError):
            await submission
        assert not call._accepted.done() and not call._task.done()
        release.set()
        assert await call.wait(acceptance=True) is acceptance
        assert await call.wait() is outcome

    asyncio.run(exercise())


def test_cancelled_output_wait_does_not_cancel_invocation():
    from kkrunner.client.output import OutputObservers

    async def exercise():
        call = _call()
        call._task = asyncio.get_running_loop().create_future()
        subscription = OutputObservers(lambda *_: None)
        waiting = asyncio.create_task(call.wait(subscription))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert not call._task.done()
        assert subscription._waiting is None
        call._task.set_result({"state": "finished"})
        assert await call.wait() == {"state": "finished"}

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
        call = _call()
        call._task = asyncio.get_running_loop().create_future()
        facts = {"state": "finished"}
        asyncio.get_running_loop().call_soon(call._task.set_result, facts)

        def unexpected(*args, **kwargs):
            pytest.fail("Unsubscribed wait must not create control tasks")

        monkeypatch.setattr(asyncio, "create_task", unexpected)
        assert await call.wait() is facts

    asyncio.run(exercise())


@pytest.mark.parametrize("outcome", ["finished", "failed", "cancelled"])
def test_completed_invocation_creates_no_control_tasks(outcome, monkeypatch):
    from kkrunner.client.output import OutputObservers

    async def exercise():
        call = _call(output=False)
        call._task = asyncio.get_running_loop().create_future()
        facts = {"state": "finished"}
        if outcome == "finished":
            call._task.set_result(facts)
        elif outcome == "failed":
            call._task.set_exception(RuntimeError("native failure"))
        else:
            call._task.cancel()

        def unexpected(coroutine, *args, **kwargs):
            coroutine.close()
            pytest.fail("Completed invocation needs no control task")

        monkeypatch.setattr(asyncio, "create_task", unexpected)
        completion = AsyncMock()
        subscription = OutputObservers(lambda *_: None)
        if outcome == "finished":
            assert await call.wait(subscription, completion=completion) is facts
        elif outcome == "failed":
            with pytest.raises(RuntimeError, match="native failure"):
                await call.wait(subscription, completion=completion)
        else:
            with pytest.raises(asyncio.CancelledError):
                await call.wait(subscription, completion=completion)
        completion.assert_not_awaited()

    asyncio.run(exercise())


def test_completion_without_subscription_creates_only_completion_forwarder():
    async def exercise():
        call = _call()
        call._task = asyncio.get_running_loop().create_future()
        facts = {"state": "finished"}

        async def send(command):
            assert command == b'complete {"state": "finished"}'
            call._task.set_result(facts)

        call._send_control = AsyncMock(side_effect=send)
        completion = AsyncMock(return_value=facts)
        assert await asyncio.wait_for(call.wait(completion=completion), 1) is facts
        completion.assert_awaited_once_with()
        call._send_control.assert_awaited_once()

    asyncio.run(exercise())


@pytest.mark.parametrize("transport", ["local", "ssh"])
@pytest.mark.parametrize("outcome", ["finished", "failed", "cancelled"])
def test_close_completed_invocation_needs_no_async_wait(transport, outcome, monkeypatch):
    async def exercise():
        closed = []

        async def retire(task):
            assert task.done()
            if not closed:
                closed.append(True)

        call = _call(retire=retire if transport == "ssh" else None)
        if outcome == "finished":
            call._task.set_result({"state": "finished"})
        elif outcome == "failed":
            call._task.set_exception(RuntimeError("native failure"))
        else:
            call._task.cancel()

        def unexpected(*args, **kwargs):
            pytest.fail("A completed invocation requires no asynchronous cleanup wait")

        with monkeypatch.context() as patch:
            for name in ("wait", "wait_for", "gather", "shield"):
                patch.setattr(asyncio, name, unexpected)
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



@pytest.mark.parametrize("terminal", [False, True])
def test_failed_control_close_still_retires_invocation(terminal, caplog):
    async def exercise():
        entered, released = asyncio.Event(), asyncio.Event()
        facts = {"state": "failed", "return_code": 7}

        async def invoke(started, receive):
            entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                if terminal:
                    return facts
                raise
            finally:
                released.set()

        async def retire(task):
            raise OSError("control close failed")

        call = Call(invoke, AsyncMock(), retire=retire)
        await entered.wait()
        if terminal:
            assert await call.close() is facts
            assert "control close failed" in caplog.text
        else:
            with pytest.raises(OSError, match="control close failed"):
                await call.close()
        assert released.is_set()
        assert call._task.cancelled() is not terminal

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
