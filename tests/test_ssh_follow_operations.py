"""FOLLOW is an observation operation, not a backend-specific wire method."""

import asyncio
import sys

import pytest

from kkrunner.targets.contracts import Operation
from kkrunner.targets import SshTarget
from kkrunner.support.decorators import portable


@portable
async def follow(identity, stdout, stderr, **options):
    await stdout.write(b"saved output")
    await stderr.write(b"diagnostic")
    return {"state": "finished", "return_code": None}


def test_ssh_follow_can_observe_a_portable_operation_without_backend(monkeypatch):
    monkeypatch.setattr(SshTarget, "_command", lambda self, argv, cwd=None: tuple(argv))
    target = SshTarget("loopback", python_command=(sys.executable, "-I", "-S"))

    async def exercise():
        chunks = []
        facts = await target.follow(Operation.standalone(follow), "identity",
                                    lambda data, kind: chunks.append((kind, data)))
        assert facts == {"state": "finished", "return_code": None}
        assert chunks == [("out", b"saved output"), ("err", b"diagnostic")]

    asyncio.run(exercise())


@portable
async def inspect_invocation(argument, stdout, stderr, **options):
    return {
        "state": "finished",
        "argument": argument,
        "controlled": "control" in options,
        "execution": "started" in options,
        "output": options.get("output"),
        "offset": options.get("stdout_offset"),
    }


@pytest.mark.parametrize("mode, output", [
    ("execute", True), ("execute", False), ("follow", None),
    ("observe", True), ("observe", False),
])
def test_framed_invocation_modes_preserve_arguments(monkeypatch, mode, output):
    from kkrunner.client.contracts import OutputSubscription

    monkeypatch.setattr(SshTarget, "_command", lambda self, argv, cwd=None: tuple(argv))
    target = SshTarget("loopback", python_command=(sys.executable, "-I", "-S"))
    operation = Operation.standalone(inspect_invocation)

    async def exercise():
        argument = {"argv": ["program"]} if mode == "execute" else "identity"
        if mode == "execute":
            call = await target.open_call(operation, argument, lambda *_: None, output=output)
            try:
                facts = await call.wait()
            finally:
                await call.close()
        else:
            subscription = None if mode == "follow" else OutputSubscription(output)
            facts = await target.follow(operation, argument, lambda *_: None,
                                        subscription=subscription, stdout_offset=7)
        assert facts == {
            "state": "finished",
            "argument": argument,
            "controlled": mode != "follow",
            "execution": mode == "execute",
            "output": None if mode == "execute" and output else output,
            "offset": None if mode == "execute" else 7,
        }

    asyncio.run(exercise())
