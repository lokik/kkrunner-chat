"""A live native pipe is not a named-file subscription."""

import asyncio

import pytest

from kkrunner.backends import configured_backend
from kkrunner.client.backend_execution import ExecutionBinding
from kkrunner.client.contracts import OutputSubscription
from kkrunner.execution import RunState


@pytest.mark.parametrize("backend, detached", [
    ("direct", False),
    ("direct", True),
    ("kkrunner", False),
    ("kkrunner", True),
])
def test_live_call_uses_subscription_only_for_named_output(backend, detached):
    async def exercise():
        subscription = OutputSubscription(False)
        calls = []
        attached_pipe = backend == "direct" and not detached

        class Call:
            async def submission(self):
                return {"remote_id": "accepted", "state": "running"}

            async def wait(self):
                calls.append("wait")
                return {"state": "finished", "return_code": 0}

            async def wait_with_output(self, requested):
                assert requested is subscription
                calls.append("subscribed")
                return {"state": "finished", "return_code": 0, "output_drained": True}

        class Target:
            async def open_call(self, operation, request, on_output, **options):
                assert options["output"] is attached_pipe
                assert options["observe_only"] is (backend != "direct")
                assert operation.method == ("stream" if backend == "direct" else "submit_and_follow")
                return Call()

            async def follow(self, *args, **kwargs):
                pytest.fail("A live attached pipe must not replay named files")

        binding = ExecutionBinding(configured_backend(backend), Target())
        options = dict(stdout_path="out", stderr_path=None, stdout_offset=0, stderr_offset=None)
        identity, _ = await binding.submit(
            {}, lambda *_: None, detached=detached, follow_options=options,
            output_requested=subscription,
        )
        subscription.set(True)
        status, error = await binding.observe(
            identity, lambda *_: None, detached=detached, follow_options=options,
            output_requested=subscription,
        )
        assert calls == (["wait"] if attached_pipe else ["subscribed"])
        assert status.state is RunState.FINISHED
        assert status.return_code == 0
        assert error is None

    asyncio.run(exercise())


@pytest.mark.parametrize("detached", [False, True])
def test_supervised_live_observer_does_not_own_cancellation(detached):
    async def exercise():
        calls = []

        class Call:
            async def submission(self):
                return {"remote_id": "accepted", "state": "running"}

            async def cancel(self):
                pytest.fail("A Supervised observer does not own the native process")

        class Target:
            async def open_call(self, operation, request, on_output, **options):
                assert operation.method == "submit_and_follow"
                assert options["observe_only"]
                return Call()

            async def call(self, operation, identity):
                calls.append((operation.method, identity))
                return {"state": "cancelled", "return_code": -15}

        binding = ExecutionBinding(configured_backend("kkrunner"), Target())
        options = dict(stdout_path=None, stderr_path=None, stdout_offset=0, stderr_offset=0)
        identity, _ = await binding.submit(
            {}, lambda *_: None, detached=detached, follow_options=options,
        )
        status = await binding.cancel(identity, detached=detached)
        assert calls == [("cancel", "accepted")]
        assert status.state is RunState.CANCELLED
        assert status.return_code == -15

    asyncio.run(exercise())


@pytest.mark.parametrize("backend, submit_only, operation", [
    ("direct", False, "stream"),
    ("direct", True, "stream"),
    ("kkrunner", False, "submit_and_follow"),
    ("kkrunner", True, "submit"),
    ("psij", False, "submit"),
    ("slurm", False, "submit"),
])
def test_submission_selects_declared_native_operation(backend, submit_only, operation):
    calls = []
    facts = {"remote_id": "accepted", "state": "running"}

    class Call:
        async def submission(self):
            return facts

    class Target:
        async def open_call(self, op, request, on_output, **options):
            calls.append(op.method)
            assert op.method != "submit"
            return Call()

        async def call(self, op, request):
            calls.append(op.method)
            assert op.method == "submit"
            return facts

    async def exercise():
        binding = ExecutionBinding(configured_backend(backend), Target())
        options = dict(stdout_path=None, stderr_path=None, stdout_offset=0, stderr_offset=0)
        identity, status = await binding.submit(
            {}, lambda *_: None, detached=True, follow_options=options,
            submit_only=submit_only,
        )
        assert identity == "accepted"
        assert status.state is RunState.RUNNING
        assert calls == [operation]

    asyncio.run(exercise())
