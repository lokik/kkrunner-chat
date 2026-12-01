"""A backend operation has the same contract in both execution locations."""


import asyncio
import json
import os
import sys

import pytest

from kkrunner.targets.contracts import Operation
from kkrunner.targets import LocalTarget, SshTarget
from kkrunner.support.decorators import portable


@portable
def portable_add(a, b):
    return a + b


class LoopbackSshTransport(SshTarget):
    """Execute the real target Python commands without an SSH daemon."""

    def __init__(self):
        super().__init__("loopback", python_command=(sys.executable,))

    def _command(self, argv, cwd=None):
        assert cwd is None
        return tuple(argv)


@pytest.mark.parametrize("endpoint_type", [LocalTarget, LoopbackSshTransport])
def test_portable_call(endpoint_type):
    endpoint = endpoint_type()
    async def verify():
        result = await endpoint.call_async(Operation.standalone(portable_add), 19, 23)
        assert result == 42
    asyncio.run(verify())


@portable
async def portable_start(request, stdout, stderr, *, started, control):
    import inspect

    pending = started({"remote_id": request["id"], "state": "running"})
    if inspect.isawaitable(pending):
        await pending
    pending = stdout.write(b"output")
    if inspect.isawaitable(pending):
        await pending
    return {"state": "finished", "return_code": 0}


@pytest.mark.parametrize("endpoint_type", [LocalTarget, LoopbackSshTransport])
@pytest.mark.parametrize("observe_only", [False, True])
def test_standalone_streaming_operation_uses_same_dispatch(endpoint_type, observe_only):
    async def verify():
        received = []
        call = await endpoint_type().open_call(
            Operation.standalone(portable_start), {"id": "test"},
            lambda data, kind: received.append((kind, data)), observe_only=observe_only,
        )
        try:
            assert call.observe_only is observe_only
            assert await call.wait(acceptance=True) == {"remote_id": "test", "state": "running"}
            assert await call.wait() == {"state": "finished", "return_code": 0}
            assert received == [("out", b"output")]
        finally:
            await call.close()
    asyncio.run(verify())


@portable
async def portable_controlled_start(request, stdout, stderr, *, started, control, output=True):
    import inspect

    pending = started({"remote_id": request["id"], "state": "running"})
    if inspect.isawaitable(pending):
        await pending
    if output or await control.readline() != b"follow\n":
        raise RuntimeError("Expected output subscription")
    if request.get("roundtrip"):
        pending = stdout.write(b"following")
        if inspect.isawaitable(pending):
            await pending
        if await control.readline() != b"unfollow\n":
            raise RuntimeError("Expected output unsubscription")
    return {"state": "finished", "return_code": 0}


@pytest.mark.parametrize("endpoint_type", [LocalTarget, LoopbackSshTransport])
@pytest.mark.parametrize("cancel_waiter", [False, True])
def test_subscription_waiter_does_not_own_invocation(endpoint_type, cancel_waiter):
    from kkrunner.client.output import OutputObservers

    async def verify():
        call = await endpoint_type().open_call(
            Operation.standalone(portable_controlled_start), {"id": "test"},
            lambda *_: None, output=False,
        )
        try:
            await asyncio.wait_for(call.wait(acceptance=True), 5)
            subscription = OutputObservers()
            listener = lambda *_: None
            waiter = asyncio.create_task(call.wait(subscription))
            await asyncio.sleep(0)
            if cancel_waiter:
                waiter.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiter
                # Cancellation of the waiting coroutine must not cancel the
                # invocation. Its control channel must still be usable.
                waiter = call.wait(subscription)
            subscription.add(listener)
            assert await asyncio.wait_for(waiter, 5) == {
                "state": "finished", "return_code": 0,
            }
        finally:
            await call.close()
    asyncio.run(verify())


@pytest.mark.parametrize("endpoint_type", [LocalTarget, LoopbackSshTransport])
def test_subscription_waiter_forwards_follow_and_unfollow(endpoint_type):
    from kkrunner.client.output import OutputObservers

    async def verify():
        subscription = OutputObservers()
        listener = lambda *_: None
        received = bytearray()

        def output(data, kind):
            received.extend(data)
            if received == b"following":
                subscription.remove(listener)

        call = await endpoint_type().open_call(
            Operation.standalone(portable_controlled_start),
            {"id": "test", "roundtrip": True}, output, output=False,
        )
        try:
            await asyncio.wait_for(call.wait(acceptance=True), 5)
            subscription.add(listener)
            assert await asyncio.wait_for(
                call.wait(subscription), 5,
            ) == {"state": "finished", "return_code": 0}
            assert received == b"following"
        finally:
            await call.close()

    asyncio.run(verify())


@pytest.mark.parametrize("endpoint_type", [LocalTarget, LoopbackSshTransport])
def test_installed_call(endpoint_type):
    endpoint = endpoint_type()
    async def verify():
        from kkrunner.backends import SupervisedBackend
        operation = Operation.for_backend(SupervisedBackend, "acknowledge_submission")
        assert await endpoint.call_async(operation, "missing-submission") is False
    asyncio.run(verify())


def test_reject_nonportable_operation_before_submission():
    captured = 10
    def nested(value):
        return captured + value
    # Source delivery requires explicit @portable; detailed validation is test-only.
    from kkrunner.targets.implementations.ssh.rpc import operation_command
    with pytest.raises(TypeError, match="@portable"):
        operation_command(Operation.standalone(nested))
    from kkrunner.backends import SupervisedBackend
    with pytest.raises(ValueError, match="static backend operation"):
        Operation.for_backend(SupervisedBackend, "not-an-operation")


@pytest.mark.parametrize("endpoint_type", [LocalTarget, LoopbackSshTransport])
def test_installed_backend_operation_receives_only_explicit_json_arguments(endpoint_type):
    endpoint = endpoint_type()
    async def verify():
        from kkrunner.backends import PsijBackend
        operation = Operation.for_backend(PsijBackend, "status")
        # Installed backend receives the explicit identity batch, not client
        # configuration or Python objects. Invalid identity fails before PSI/J.
        assert await endpoint.call_async(operation, []) == []
        with pytest.raises(ValueError, match="Invalid remote execution id"):
            await endpoint.call_async(operation, ["!"])
    asyncio.run(verify())


@pytest.mark.parametrize("transport_type", [LocalTarget, LoopbackSshTransport])
def test_class_backend_operation_runs_locally_and_over_ssh(transport_type, tmp_path, monkeypatch):
    """The generated import-only helper must execute a real installed backend."""
    from kkrunner.backends import backend_class

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "mailbox"))
    operation = Operation.for_backend(
        backend_class("kkrunner"), "acknowledge_submission"
    )

    async def verify():
        reply = await transport_type().call_async(operation, "missing-submission")
        assert reply is False

    asyncio.run(verify())


def test_installed_class_helper_source_never_contains_supervisor_implementation():
    from kkrunner.backends import backend_class
    from kkrunner.targets.implementations.ssh.rpc import operation_command

    op = Operation.for_backend(backend_class("kkrunner"), "submit")
    command = operation_command(op, python=(sys.executable,))
    script = command[-1]
    compile(script, "<ssh import-only helper>", "exec")
    assert "from kkrunner.backends.implementations.supervised.backend import SupervisedBackend" in script
    assert "_local_submit" not in script
    assert "class SupervisorStreams" not in script


def test_local_operation_receives_and_returns_native_python_objects():
    value = object()

    def sync(argument):
        assert argument is value
        return argument

    operation = Operation.standalone(sync)
    target = LocalTarget()
    assert target.call(operation, value) is value
    assert asyncio.run(target.call_async(operation, value)) is value


@portable
async def portable_async_identity(value):
    return value


@pytest.mark.parametrize("endpoint_type", [LocalTarget, LoopbackSshTransport])
def test_ordinary_operations_do_not_execute_coroutines(endpoint_type):
    target = endpoint_type()
    operation = Operation.standalone(portable_async_identity)
    with pytest.raises(TypeError, match="Native operation must be synchronous"):
        target.call(operation, 42)
    with pytest.raises(TypeError, match="Native operation must be synchronous"):
        asyncio.run(target.call_async(operation, 42))


@portable
async def portable_controlled_follow(identity, stdout, stderr, *, control, output=True):
    if output or await control.readline() != b"follow\n":
        raise RuntimeError("Expected output subscription")
    return {"state": "finished", "return_code": 0, "identity": identity}


@pytest.mark.parametrize("endpoint_type", [LocalTarget, LoopbackSshTransport])
def test_existing_observation_has_no_submission_future(endpoint_type, monkeypatch):
    from kkrunner.client.output import OutputObservers
    seen = []
    open_call = endpoint_type.open_call

    subscription = OutputObservers()
    listener = lambda *_: None

    async def verify_call(target, *args, **kwargs):
        call = await open_call(target, *args, **kwargs)
        assert call.observe_only
        assert call._accepted is None
        with pytest.raises(RuntimeError, match="no submission"):
            await call.wait(acceptance=True)
        seen.append(True)
        subscription.add(listener)
        return call

    monkeypatch.setattr(endpoint_type, "open_call", verify_call)

    async def verify():
        facts = await asyncio.wait_for(endpoint_type().follow(
            Operation.standalone(portable_controlled_follow), "saved",
            lambda *_: None, subscription=subscription,
        ), 5)
        assert facts == {"state": "finished", "return_code": 0, "identity": "saved"}
        assert seen == [True]

    asyncio.run(verify())


@pytest.mark.parametrize("endpoint_type", [LocalTarget, LoopbackSshTransport])
@pytest.mark.parametrize("output", [False, True])
def test_follow_accepts_completion_without_subscription(endpoint_type, tmp_path, output):
    from kkrunner.support.growing_file_tail import controlled_named_files

    path = tmp_path / "out"
    path.write_bytes(b"saved output")
    facts = {"state": "finished", "return_code": 0}
    seen = []

    async def completion():
        seen.append("completion")
        return facts

    async def verify():
        chunks = []
        reply = await asyncio.wait_for(endpoint_type().follow(
            Operation.standalone(controlled_named_files), None,
            lambda data, kind: chunks.append(data),
            completion=completion, output=output, stdout_path=str(path),
        ), 5)
        assert reply == dict(facts, output_drained=output)
        assert b"".join(chunks) == (b"saved output" if output else b"")
        assert seen == ["completion"]

    asyncio.run(verify())


class _OperationFixture:
    @staticmethod
    def public():
        return 42

    @staticmethod
    def _private():
        pass

    @classmethod
    def class_method(cls):
        pass

    def instance_method(self):
        pass


class _InheritedOperation(_OperationFixture):
    pass


@pytest.mark.parametrize("name", ["_private", "class_method", "instance_method", "missing", None])
def test_operation_requires_explicit_public_static_method(name):
    with pytest.raises(ValueError, match="static backend operation"):
        Operation.for_backend(_OperationFixture, name)


def test_operation_accepts_declared_static_method_but_not_inherited_or_nested():
    assert Operation.for_backend(_OperationFixture, "public").method == "public"
    with pytest.raises(ValueError, match="static backend operation"):
        Operation.for_backend(_InheritedOperation, "public")

    class Nested:
        public = staticmethod(lambda: 42)

    with pytest.raises(TypeError, match="top-level class"):
        Operation.for_backend(Nested, "public")
