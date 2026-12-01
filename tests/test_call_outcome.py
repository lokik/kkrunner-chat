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

        async def invoke(_, receive):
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


def test_run_publishes_exit_received_during_owned_call_retirement():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from kkrunner.backends.config import BackendConfig
    from kkrunner.execution import RunState
    from kkrunner.targets import Target as TransportTarget
    from tests._helpers import native_call_run, drive_native, prepare_native_submission

    entered = Event()

    class Target(TransportTarget):
        async def open_call(self, operation, request, on_output, **options):
            async def invoke(started, receive):
                started({"state": "running", "remote_id": "job"})
                entered.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    return {"state": "failed", "return_code": 7, "output_drained": True}

            async def send(command):
                pass

            return Call(invoke, send, output=options["output"])

    run = native_call_run(BackendConfig("direct"), Target(), detached=True)
    request = prepare_native_submission(run, {"directory": "."})
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(drive_native, run, request=request)
        try:
            assert entered.wait(5)
            run.stop_observation()
        finally:
            run.stop_observation()
        result = future.result(timeout=5)
    assert result.state == RunState.FAILED
    assert result.return_code == 7
