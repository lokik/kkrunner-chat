"""Shared subscribed observation owns invocation cleanup."""

from kkrunner.backends.contracts import decode_delivery, decode_reply
import asyncio
from tests._helpers import async_test
from unittest.mock import AsyncMock

import pytest

from kkrunner.targets.calls import Call


@pytest.mark.parametrize("command, write_fails", [
    ("cancel", True), ("complete", True), ("follow", False), ("follow", True),
])
@async_test
async def test_failed_or_blocked_control_write_preserves_native_invocation(command, write_fails):
    from kkrunner.client.output import OutputObservers

    loop = asyncio.get_running_loop()
    terminal, completion = loop.create_future(), loop.create_future()
    changing, released = asyncio.Event(), asyncio.Event()
    subscription = OutputObservers(lambda *_: None)
    commands = []
    facts = {"state": "finished"}

    async def invoke(emit):
        await emit("terminal", await terminal)

    async def send(data):
        commands.append(data)
        if data == command.encode():
            changing.set()
            if write_fails:
                raise OSError("closed")
            try:
                await asyncio.Future()
            finally:
                released.set()
        else:
            assert data == b"complete"
            terminal.set_result(facts)

    call = Call(invoke, send, output=command != "follow")
    try:
        if command == "follow":
            waiting = asyncio.create_task(call.wait(subscription, completion=completion))
            await asyncio.wait_for(changing.wait(), 1)
            completion.set_result(facts)
            assert await asyncio.wait_for(waiting, 1) == decode_reply(facts)
            assert commands == [b"follow", b"complete"]
            assert write_fails or released.is_set()
        else:
            completion.set_result(None)
            with pytest.raises(OSError, match="closed"):
                if command == "cancel":
                    await call.cancel()
                else:
                    await asyncio.wait_for(call.wait(subscription, completion=completion), 1)
            assert commands == [command.encode()]
            terminal.set_result(facts)
        assert await call.wait() == decode_reply(facts)
    finally:
        await call.close()


@pytest.mark.parametrize("outcome", ["absent", "unknown", "invalid", "terminal", "accepted"])
@async_test
async def test_failed_control_close_still_retires_invocation(outcome, caplog):
    entered, released = asyncio.Event(), asyncio.Event()
    facts = {"state": "failed", "return_code": 7}

    async def invoke(emit):
        if outcome == "accepted":
            await emit("started", {"state": "running", "remote_id": "job"})
        entered.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            if outcome == "accepted":
                raise RuntimeError("invocation failed after acceptance")
            if outcome != "absent":
                await emit("terminal", {"unknown": {"state": "unknown"}, "invalid": {"state": "not-a-state"},
                                        "terminal": facts}[outcome])
            else:
                raise
        finally:
            released.set()

    async def retire(task):
        raise OSError("control close failed")

    call = Call(invoke, AsyncMock(), retire=retire)
    await entered.wait()
    if outcome == "accepted":
        assert await call.wait(acceptance=True) == ({"state": "running", "remote_id": "job"}, None)
    if outcome == "terminal":
        assert await call.close() == decode_reply(facts)
        assert "control close failed" in caplog.text
    else:
        with pytest.raises(OSError, match="control close failed"):
            await call.close()
    assert released.is_set()
    if outcome == "accepted":
        assert await call.wait(acceptance=True) == ({"state": "running", "remote_id": "job"}, None)


@pytest.mark.parametrize("acceptance, outcome, forward", [
    (True, "accepted", False), (True, "rejected", False), (True, "pending", False),
    (False, "finished", False), (False, "unobserved", False), (False, "failed", True), (False, "pending", True),
])
@async_test
async def test_interrupted_wait_preserves_only_received_outcomes(acceptance, outcome, forward):
    from kkrunner.client.output import OutputObservers

    release, retry = asyncio.Event(), asyncio.Event()
    facts = {"state": "finished", "return_code": 0, "output_pending": None} if outcome == "unobserved" else {"state": "finished", "return_code": 0}
    started = {"state": "running", "remote_id": "accepted"}
    rejected = {"state": "failed", "failure_phase": "launch"}
    failure = OSError("native failure")

    async def invoke(emit):
        await release.wait()
        if outcome == "accepted":
            await emit("started", started)
        waiter.cancel()
        if outcome == "accepted":
            await asyncio.Future()
        if outcome == "pending":
            await retry.wait()
            await emit("started", started)
        if outcome == "failed":
            raise failure
        await emit("terminal", rejected if outcome == "rejected" else facts)

    completion = asyncio.get_running_loop().create_future()
    retire = AsyncMock()
    call = Call(invoke, AsyncMock(), submitting=acceptance or outcome == "pending", retire=retire)
    subscription = OutputObservers(lambda *_: None) if outcome == "pending" and not acceptance else None
    waiter = asyncio.create_task(call.wait(subscription, acceptance=acceptance, completion=completion if forward else None))
    try:
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        release.set()
        if outcome == "pending":
            with pytest.raises(asyncio.CancelledError):
                await waiter
            second = asyncio.create_task(call.wait(subscription, acceptance=acceptance,
                completion=completion if forward else None))
            retry.set()
            assert await asyncio.wait_for(second, 2) == ((started, None) if acceptance else decode_reply(facts))
            assert await call.wait() == decode_reply(facts)
            await call.close()
            await call.close()
            retire.assert_awaited()
            assert await call.wait(acceptance=True) == (started, None)
            assert await call.wait() == decode_reply(facts)
        elif outcome == "failed":
            with pytest.raises(OSError) as caught:
                await waiter
            assert caught.value is failure
        else:
            expected = ((started, None) if outcome == "accepted" else
                        ({}, decode_reply(rejected)[0]) if outcome == "rejected" else decode_reply(facts))
            receipt = await waiter
            assert receipt == expected
            if not acceptance:
                assert await call.close() is receipt
        assert not completion.done()
    finally:
        completion.cancel()
        await call.close()


@pytest.mark.parametrize("delivery", [{"output_drained": 1}, {"output_drained": True, "output_error": 7}])
def test_invalid_delivery_preserves_native_result(delivery):
    from kkrunner.execution import ExecutionStatus, RunState
    assert decode_reply({"state": "failed", "return_code": 7, **delivery}) == (
        ExecutionStatus(RunState.FAILED, 7), {"output_error": "Invalid output delivery reply"},
    )
    with pytest.raises(ValueError, match="Invalid output delivery reply"):
        decode_delivery(delivery)
