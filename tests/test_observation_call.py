"""Shared subscribed observation owns invocation cleanup."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from kkrunner.targets.calls import _Call


@pytest.mark.parametrize("with_completion", [False, True])
@pytest.mark.parametrize("outcome", ["success", "failure", "cancelled"])
def test_observation_releases_call(with_completion, outcome):
    async def exercise():
        call = _Call()
        subscription = object()
        completion = object() if with_completion else None
        call.close = AsyncMock()
        wait = call.wait_with_output = AsyncMock()
        facts = {"state": "finished"}
        if outcome == "failure":
            wait.side_effect = RuntimeError("observation failed")
            with pytest.raises(RuntimeError, match="observation failed"):
                await call.observe(subscription, completion)
        elif outcome == "cancelled":
            wait.side_effect = asyncio.CancelledError
            with pytest.raises(asyncio.CancelledError):
                await call.observe(subscription, completion)
        else:
            wait.return_value = facts
            assert await call.observe(subscription, completion) is facts
        wait.assert_awaited_once_with(subscription, completion=completion)
        call.close.assert_awaited_once_with()

    asyncio.run(exercise())


@pytest.mark.parametrize("transport", ["local", "ssh"])
@pytest.mark.parametrize("observe_only", [False, True])
@pytest.mark.parametrize("write_fails", [False, True])
def test_cancel_control_respects_call_ownership(transport, observe_only, write_fails):
    from kkrunner.targets.implementations.local.call import LocalCall
    from kkrunner.targets.implementations.ssh.call import SshCall

    async def exercise():
        cls = LocalCall if transport == "local" else SshCall
        call = cls.__new__(cls)
        _Call.__init__(call, observe_only=observe_only)
        call._send_control = AsyncMock(side_effect=OSError("closed") if write_fails else None)
        call.close = AsyncMock()

        if observe_only:
            with pytest.raises(RuntimeError, match="Observation-only"):
                await call.cancel()
            call._send_control.assert_not_awaited()
        elif write_fails:
            with pytest.raises(OSError, match="closed"):
                await call.cancel()
            call._send_control.assert_awaited_once_with(b"cancel")
        else:
            await call.cancel()
            call._send_control.assert_awaited_once_with(b"cancel")

        if transport == "ssh" and write_fails and not observe_only:
            call.close.assert_awaited_once_with()
        else:
            call.close.assert_not_awaited()

    asyncio.run(exercise())


@pytest.mark.parametrize("write_fails", [False, True])
def test_completion_forwarding_survives_subscription_control_write(write_fails):
    from kkrunner.client.contracts import OutputSubscription

    async def exercise():
        call = _Call(output=False)
        loop = asyncio.get_running_loop()
        terminal, completion = loop.create_future(), loop.create_future()
        changing, released = asyncio.Event(), asyncio.Event()
        subscription = OutputSubscription(True)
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
        waiting = asyncio.create_task(call.wait_with_output(subscription, completion=completion))
        await asyncio.wait_for(changing.wait(), 1)
        completion.set_result({"state": "finished"})
        assert await asyncio.wait_for(waiting, 1) == {"state": "finished"}
        assert commands == [b"follow", b'complete {"state": "finished"}']
        assert write_fails or released.is_set()

    asyncio.run(exercise())


def test_completion_control_failure_does_not_cancel_invocation():
    from kkrunner.client.contracts import OutputSubscription

    async def exercise():
        call = _Call()
        loop = asyncio.get_running_loop()
        call._task = loop.create_future()
        completion = loop.create_future()
        call._send_control = AsyncMock(side_effect=OSError("cannot send completion"))
        completion.set_result({"state": "finished"})
        with pytest.raises(OSError, match="cannot send completion"):
            await asyncio.wait_for(call.wait_with_output(
                OutputSubscription(True), completion=completion,
            ), 1)
        assert not call._task.done()
        call._task.cancel()

    asyncio.run(exercise())


def test_terminal_reply_retires_pending_completion_and_subscription():
    from kkrunner.client.contracts import OutputSubscription

    async def exercise():
        call = _Call()
        loop = asyncio.get_running_loop()
        call._task, completion = loop.create_future(), loop.create_future()
        call._send_control = AsyncMock()
        subscription = OutputSubscription(True)
        waiting = asyncio.create_task(call.wait_with_output(subscription, completion=completion))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        facts = {"state": "finished"}
        call._task.set_result(facts)
        assert await asyncio.wait_for(waiting, 1) is facts
        assert completion.cancelled()
        assert not subscription._changed._waiters
        call._send_control.assert_not_awaited()

    asyncio.run(exercise())
