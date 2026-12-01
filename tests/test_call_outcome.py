"""Confirmed invocation outcomes survive interruption of the observer."""

import asyncio

import pytest

from kkrunner.targets.calls import Call


@pytest.mark.parametrize("outcome", ["finished", "failed", "pending"])
@pytest.mark.parametrize("forward", [False, True])
def test_interrupted_wait_preserves_only_received_outcomes(outcome, forward):
    async def exercise():
        release, forwarding, retired = asyncio.Event(), asyncio.Event(), asyncio.Event()
        facts = {"state": "finished", "return_code": 0}
        failure = OSError("native failure")

        async def invoke(_):
            await release.wait()
            waiter.cancel()
            if outcome == "pending":
                await asyncio.Future()
            if outcome == "failed":
                raise failure
            return facts

        async def completion():
            forwarding.set()
            try:
                await asyncio.Future()
            finally:
                retired.set()

        call = Call(invoke, None, submitting=False)
        waiter = asyncio.create_task(call.wait(completion=completion if forward else None))
        try:
            if forward:
                await forwarding.wait()
            else:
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
            assert not forward or retired.is_set()
        finally:
            await call.close()

    asyncio.run(exercise())
