"""A live native pipe is not a named-file subscription."""

import asyncio

import pytest

from kkrunner.backends import configured_backend
from kkrunner.client.backend_execution import bind_execution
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
                return Call()

            async def follow(self, *args, **kwargs):
                pytest.fail("A live attached pipe must not replay named files")

        binding = bind_execution(configured_backend(backend), Target())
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
