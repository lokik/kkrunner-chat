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
        call.wait_with_output = AsyncMock()
        call.wait_with_completion = AsyncMock()
        wait = call.wait_with_completion if with_completion else call.wait_with_output
        other = call.wait_with_output if with_completion else call.wait_with_completion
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
        if with_completion:
            wait.assert_awaited_once_with(subscription, completion)
        else:
            wait.assert_awaited_once_with(subscription)
        other.assert_not_awaited()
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
