"""FOLLOW is an observation operation, not a backend-specific wire method."""

import asyncio
import sys

import pytest

from kkrunner.targets.contracts import Operation
from kkrunner.targets import LocalTarget, SshTarget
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
    ("execute", True), ("execute", False), ("observe", None),
    ("observe", True), ("observe", False),
])
@pytest.mark.parametrize("local", [False, True])
def test_invocation_modes_preserve_arguments(monkeypatch, mode, output, local):
    from kkrunner.client.output import OutputObservers

    monkeypatch.setattr(SshTarget, "_command", lambda self, argv, cwd=None: tuple(argv))
    target = LocalTarget() if local else SshTarget("loopback", python_command=(sys.executable, "-I", "-S"))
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
            subscription = None if output is None else OutputObservers((lambda *_: None) if output else None)
            facts = await target.follow(operation, argument, lambda *_: None,
                                        subscription=subscription, stdout_offset=7)
        assert facts == {
            "state": "finished",
            "argument": argument,
            "controlled": True,
            "execution": mode == "execute",
            "output": None if mode == "execute" and output else True if output is None else output,
            "offset": None if mode == "execute" else 7,
        }

    asyncio.run(exercise())


def test_portable_output_notifications_wake_without_polling(tmp_path):
    import subprocess
    from kkrunner.support.growing_file_tail import output_notifications
    from kkrunner.targets.implementations.ssh.source import portable_bundle

    # Execute the actual bundled watcher without imports from KKRunner.
    entrypoint, definitions = portable_bundle(output_notifications)
    script = "\n".join(source for _, source in definitions) + f"""
import asyncio
from pathlib import Path
import sys

async def check():
    path = Path(sys.argv[1])
    with {entrypoint}({{"out": path}}) as changed:
        if changed is None:
            print("unavailable")
            return
        path.write_bytes(b"output")
        await asyncio.wait_for(changed.wait(), 2)
        print("notified")

asyncio.run(check())
"""
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script, str(tmp_path / "out")],
        capture_output=True, text=True, check=True, timeout=5,
    )
    if result.stdout.strip() == "unavailable":
        pytest.skip("Filesystem notifications unavailable")
    assert result.stdout.strip() == "notified"


@pytest.mark.parametrize("local", [False, True])
def test_portable_replay_uses_shared_reader(monkeypatch, tmp_path, local):
    from kkrunner.support.growing_file_tail import controlled_named_files

    monkeypatch.setattr(SshTarget, "_command", lambda self, argv, cwd=None: tuple(argv))
    target = LocalTarget() if local else SshTarget("loopback", python_command=(sys.executable, "-I", "-S"))
    path = tmp_path / "out"
    path.write_bytes(b"saved output")

    async def exercise():
        chunks = []
        facts = {"state": "finished", "return_code": 0}
        result = await target.follow(
            Operation.standalone(controlled_named_files), facts,
            lambda data, kind: chunks.append((kind, data)),
            stdout_path=str(path), stderr_path=None, stdout_offset=0, stderr_offset=0,
        )
        assert result == dict(facts, output_drained=True)
        assert chunks == [("out", b"saved output")]

    asyncio.run(exercise())
