"""Output subscriptions do not own native execution lifetime."""

from kkrunner.targets import Target as TransportTarget

import asyncio

import pytest

from kkrunner.backends import configured_backend
from tests._helpers import native_call_run
from kkrunner.execution import RunState
from kkrunner.support.client_loop import run_on_client_loop_sync
from threading import get_ident


@pytest.mark.parametrize("backend, submit_only, operation", [
    ("direct", False, "stream"),
    ("direct", True, "stream"),
    ("kkrunner", False, "stream"),
    ("kkrunner", True, "submit"),
    ("psij", False, "submit"),
    ("slurm", False, "submit"),
])
def test_submission_selects_declared_native_operation(backend, submit_only, operation):
    calls = []
    caller = get_ident()
    facts = {"remote_id": "accepted", "state": "running"}
    class Call:
        async def wait(self, *, acceptance=False):
            assert acceptance
            return facts

    class Target(TransportTarget):
        async def open_call(self, op, request, on_output, **options):
            assert get_ident() != caller
            calls.append(op.method)
            assert op.method != "submit"
            assert options["observe_only"] is (backend != "direct")
            assert options["output"] is (not submit_only)
            assert options["local_io"] is None
            return Call()

        def call(self, op, request):
            assert get_ident() == caller
            calls.append(op.method)
            assert op.method == "submit"
            return facts

        async def call_async(self, *args, **kwargs):
            pytest.fail("A standalone submission must not enter the async transport")

    def exercise():
        binding = native_call_run(configured_backend(backend), Target(), detached=True)
        binding.add_output_listener(lambda *_: None)
        options = dict(stdout_path=None, stderr_path=None, stdout_offset=0, stderr_offset=0)
        identity, status, interrupted = binding._submit_native(
            binding.record, {}, follow_options=options,
            submit_only=submit_only,
        )
        assert identity == "accepted"
        assert status.state is RunState.RUNNING
        assert interrupted is None
        assert calls == [operation]

    exercise()


@pytest.mark.parametrize("observe_only, detached, write_fails", [
    (True, False, False), (False, False, False),
    (False, True, False), (False, True, True),
])
def test_call_ownership_controls_cancellation_and_retirement(observe_only, detached, write_fails):
    from kkrunner.targets.calls import Call

    async def exercise():
        entered = asyncio.Event()
        terminal = asyncio.get_running_loop().create_future()
        controls, requests, retired = [], [], []
        facts = {"state": "finished" if write_fails else "cancelled",
                 "return_code": 0 if write_fails else -15, "output_drained": True}

        async def send(command):
            controls.append(command)
            entered.set()
            if write_fails:
                raise OSError("control closed")

        async def retire(task):
            retired.append(task.done())

        class Target(TransportTarget):
            def call(self, operation, identity):
                requests.append((operation.method, identity))
                return facts

        # Use the opposite backend shape to ensure that ownership belongs
        # to the actual live invocation, not a second backend method probe.
        backend = "direct" if observe_only else "kkrunner"
        run = native_call_run(configured_backend(backend), Target(), backend_id="accepted", detached=detached)
        call = Call(lambda _, receive: terminal, send, retire=retire,
                    observe_only=observe_only, submitting=False)
        run._call = call
        cancel = asyncio.create_task(asyncio.to_thread(run._cancel_native, run.record))
        try:
            if observe_only:
                status, error, interrupted = await asyncio.wait_for(cancel, 5)
                assert requests == [("cancel", "accepted")] and not controls
            else:
                await asyncio.wait_for(entered.wait(), 5)
                assert controls == [b"cancel"] and not requests
                if detached:
                    assert not cancel.done()
                    terminal.set_result(facts)
                status, error, interrupted = await asyncio.wait_for(cancel, 5)
            assert error is interrupted is None
            if detached or observe_only:
                assert status.state == RunState(facts["state"])
                assert status.return_code == facts["return_code"]
            else:
                assert status is None
            assert not retired
            if not terminal.done():
                terminal.set_result(facts)
            observed, error, replay = await run._observe_native(run.record, follow_options={
                "stdout_path": None, "stderr_path": None,
                "stdout_offset": 0, "stderr_offset": None,
            })
            assert observed.state == RunState(facts["state"])
            assert observed.return_code == facts["return_code"]
            assert error is None and not replay
        finally:
            if not terminal.done():
                terminal.set_result(facts)
            await asyncio.gather(cancel, return_exceptions=True)
            assert await asyncio.to_thread(run._close_call) == (None, None)
        assert retired == [True]

    run_on_client_loop_sync(exercise)
