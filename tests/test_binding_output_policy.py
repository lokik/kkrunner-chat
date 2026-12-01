"""Output subscriptions do not own native execution lifetime."""

from kkrunner.targets import Target as TransportTarget

import asyncio

import pytest

from kkrunner.backends import configured_backend
from tests._helpers import native_call_run
from kkrunner.client.contracts import OutputSubscription
from kkrunner.execution import RunState
from kkrunner.support.client_loop import run_on_client_loop_sync
from threading import get_ident


@pytest.mark.parametrize("backend, detached", [
    ("direct", False),
    ("direct", True),
    ("kkrunner", False),
    ("kkrunner", True),
])
def test_live_call_uses_subscription_without_replaying_attached_pipes(backend, detached):
    def exercise():
        enabled = False
        subscription = OutputSubscription(lambda: enabled)
        calls = []
        attached_pipe = backend == "direct" and not detached

        class Call:
            observe_only = backend != "direct"

            async def submission(self):
                return {"remote_id": "accepted", "state": "running"}

            async def wait(self, requested=None):
                assert requested is subscription
                calls.append("subscribed")
                facts = {"state": "finished", "return_code": 0}
                if not attached_pipe:
                    facts["output_drained"] = True
                return facts

        class Target(TransportTarget):
            async def open_call(self, operation, request, on_output, **options):
                assert options["output"] is False
                assert options["observe_only"] is (backend != "direct")
                assert operation.method == ("stream" if backend == "direct" else "submit_and_follow")
                return Call()

            async def follow(self, *args, **kwargs):
                pytest.fail("A live attached pipe must not replay named files")

        binding = native_call_run(configured_backend(backend), Target())
        options = dict(stdout_path="out", stderr_path=None, stdout_offset=0, stderr_offset=None)
        identity, _, interrupted = binding._submit_native(
            {}, lambda *_: None, detached=detached, follow_options=options,
            output_requested=subscription,
        )
        enabled = True
        subscription.notify()
        reply, native_error, observation_interrupt = binding._wait_native(
            identity, lambda *_: None, detached=detached, follow_options=options,
            output_requested=subscription,
        )
        assert native_error is observation_interrupt is interrupted is None
        status, error = reply
        assert calls == ["subscribed"]
        assert status.state is RunState.FINISHED
        assert status.return_code == 0
        assert error is None

    exercise()


@pytest.mark.parametrize("detached", [False, True])
def test_supervised_live_observer_does_not_own_cancellation(detached):
    def exercise():
        calls = []

        class Call:
            observe_only = True

            async def submission(self):
                return {"remote_id": "accepted", "state": "running"}

            async def cancel(self):
                pytest.fail("A Supervised observer does not own the native process")

        class Target(TransportTarget):
            async def open_call(self, operation, request, on_output, **options):
                assert operation.method == "submit_and_follow"
                assert options["observe_only"]
                return Call()

            def call(self, operation, identity):
                calls.append((operation.method, identity))
                return {"state": "cancelled", "return_code": -15}

        binding = native_call_run(configured_backend("kkrunner"), Target())
        options = dict(stdout_path=None, stderr_path=None, stdout_offset=0, stderr_offset=0)
        identity, _, interrupted = binding._submit_native(
            {}, lambda *_: None, detached=detached, follow_options=options,
        )
        assert interrupted is None
        status, error, interrupted = binding._cancel_native(identity, detached=detached)
        assert error is interrupted is None
        assert calls == [("cancel", "accepted")]
        assert status.state is RunState.CANCELLED
        assert status.return_code == -15

    exercise()


@pytest.mark.parametrize("backend, submit_only, operation", [
    ("direct", False, "stream"),
    ("direct", True, "stream"),
    ("kkrunner", False, "submit_and_follow"),
    ("kkrunner", True, "submit"),
    ("psij", False, "submit"),
    ("psij", True, "submit"),
    ("slurm", False, "submit"),
    ("slurm", True, "submit"),
])
def test_submission_selects_declared_native_operation(backend, submit_only, operation):
    calls = []
    caller = get_ident()
    facts = {"remote_id": "accepted", "state": "running"}
    resources = object()

    def local_io(detached):
        assert backend == "direct" and detached and get_ident() == caller
        return resources

    class Call:
        async def submission(self):
            return facts

    class Target(TransportTarget):
        async def open_call(self, op, request, on_output, **options):
            assert get_ident() != caller
            calls.append(op.method)
            assert op.method != "submit"
            assert options["observe_only"] is (backend != "direct")
            assert options["output"] is (not submit_only)
            assert options["local_io"] is (resources if backend == "direct" else None)
            return Call()

        def call(self, op, request):
            assert get_ident() == caller
            calls.append(op.method)
            assert op.method == "submit"
            return facts

        async def call_async(self, *args, **kwargs):
            pytest.fail("A standalone submission must not enter the async transport")

    def exercise():
        binding = native_call_run(configured_backend(backend), Target())
        options = dict(stdout_path=None, stderr_path=None, stdout_offset=0, stderr_offset=0)
        identity, status, interrupted = binding._submit_native(
            {}, lambda *_: None, detached=True, follow_options=options,
            submit_only=submit_only, local_io=local_io,
        )
        assert identity == "accepted"
        assert status.state is RunState.RUNNING
        assert interrupted is None
        assert calls == [operation]

    exercise()


@pytest.mark.parametrize("transport", ["local", "ssh"])
def test_detached_cancel_reads_native_outcome_after_control_write_failure(transport):
    from unittest.mock import AsyncMock
    from kkrunner.targets.calls import _Call
    from kkrunner.targets.implementations.local.call import LocalCall
    from kkrunner.targets.implementations.ssh.call import SshCall

    async def exercise():
        cls = LocalCall if transport == "local" else SshCall
        call = cls.__new__(cls)
        _Call.__init__(call)
        entered = asyncio.Event()

        async def fail_control(*args):
            entered.set()
            raise OSError("control closed")

        call._send_control = AsyncMock(side_effect=fail_control)
        call.close = AsyncMock()
        call._task = asyncio.get_running_loop().create_future()
        binding = native_call_run(configured_backend("direct"), TransportTarget())
        binding._call = call
        cancel = asyncio.create_task(asyncio.to_thread(binding._cancel_native, "accepted", detached=True))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            call._send_control.assert_awaited_once_with(b"cancel")
            call.close.assert_not_awaited()
            assert not cancel.done()
            assert not call._task.done()
            call._task.set_result({"state": "finished", "return_code": 0})
            status, error, interrupted = await cancel
            assert error is interrupted is None
            assert status.state is RunState.FINISHED
            assert status.return_code == 0
            call.close.assert_not_awaited()
        finally:
            if not call._task.done():
                call._task.cancel()
            await asyncio.gather(cancel, return_exceptions=True)
            assert await asyncio.to_thread(binding._close_call) == (None, None)
        call.close.assert_awaited_once_with()

    run_on_client_loop_sync(exercise)


@pytest.mark.parametrize("observe_only", [False, True])
def test_existing_call_ownership_drives_observation_and_cancellation(observe_only):
    """The live invocation, not the backend's methods, owns these decisions."""
    async def exercise():
        subscription = OutputSubscription(lambda: True)
        calls = []

        class Call:
            async def wait(self, requested):
                assert requested is subscription
                return {"state": "finished", "return_code": 0, "output_drained": True}

            async def cancel(self):
                calls.append("control")

        class Target(TransportTarget):
            def call(self, operation, identity):
                calls.append((operation.method, identity))
                return {"state": "cancelled"}

        # Deliberately use the opposite backend shape so a backend method
        # probe cannot accidentally satisfy either assertion.
        backend = "direct" if observe_only else "kkrunner"
        binding = native_call_run(configured_backend(backend), Target())
        binding._call = Call()
        binding._call.observe_only = observe_only
        status, error = await binding._observe_native(
            "accepted", lambda *_: None, detached=False,
            follow_options=dict(stdout_path=None, stderr_path=None,
                                stdout_offset=0, stderr_offset=0),
            output_requested=subscription,
        )
        assert status.state is RunState.FINISHED
        assert error is None
        _, error, interrupted = await asyncio.to_thread(binding._cancel_native, "accepted", detached=False)
        assert error is interrupted is None
        assert calls == ([("cancel", "accepted")] if observe_only else ["control"])

    asyncio.run(exercise())
