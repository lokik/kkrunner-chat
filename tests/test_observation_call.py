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
