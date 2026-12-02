"""A backend operation has the same contract in both execution locations."""


from kkrunner.backends.contracts import ObservationUnavailable, confirm_submission, decode_reply
from kkrunner.client.output import decode_delivery
import asyncio
import sys

import pytest

from kkrunner.targets.contracts import Operation
from kkrunner.targets import LocalTarget, SshTarget
from kkrunner.support.decorators import portable


class LoopbackSshTransport(SshTarget):
    """Execute the real target Python commands without an SSH daemon."""

    def __init__(self, *, isolated=False):
        python = (sys.executable, "-I", "-S") if isolated else (sys.executable,)
        super().__init__("loopback", python_command=python, pool_size=0)

    def _command(self, argv, cwd=None):
        assert cwd is None
        return tuple(argv)


@pytest.fixture(params=[LocalTarget, LoopbackSshTransport])
def portable_endpoint(request):
    return LocalTarget() if request.param is LocalTarget else LoopbackSshTransport(isolated=True)


@portable
def portable_add(a, b):
    return a + b


def test_portable_call(portable_endpoint):
    operation = Operation.standalone(portable_add)
    assert portable_endpoint.call(operation, 19, 23) == 42
    assert asyncio.run(portable_endpoint.call_async(operation, 19, 23)) == 42


@portable
async def inspect_invocation(argument, *, emit, control, output, stdout_offset=None):
    submitting = isinstance(argument, dict)
    assert argument in ({"argv": ["program"]}, {"argv": ["program"], "invalid": True}, "identity")
    assert control is not None
    assert stdout_offset == (None if submitting else 7)
    if submitting:
        await emit("started", {"remote_id": "test", "state": "invalid" if argument.get("invalid") else "running"})
    if output:
        await emit("out", b"saved output")
        await emit("err", b"diagnostic")
    await emit("terminal", {
        "state": "finished", "return_code": 0 if submitting else None, "output_drained": output,
    })

@pytest.mark.parametrize("mode, output", [
    ("execute", True), ("execute", False), ("invalid_acceptance", True),
    ("observe", None), ("observe", True), ("observe", False),
])
def test_invocation_modes_preserve_arguments_and_output(portable_endpoint, mode, output):
    from kkrunner.client.output import OutputObservers

    async def verify():
        submitting = mode != "observe"
        argument = {"argv": ["program"]} if submitting else "identity"
        if mode == "invalid_acceptance":
            argument["invalid"] = True
        received = []
        operation = Operation.standalone(inspect_invocation)

        def receive(data, kind, offset):
            received.append((kind, data))

        if submitting:
            call = await portable_endpoint.open_call(operation, argument, receive,
                                                     output=output)
            try:
                acceptance = await call.wait(acceptance=True)
                if mode == "invalid_acceptance":
                    with pytest.raises(ObservationUnavailable) as error:
                        confirm_submission(*acceptance)
                    assert error.value.backend_id == "test"
                else:
                    identity, status = confirm_submission(*acceptance)
                    assert identity == "test" and status.state.value == "running"
                facts = await call.wait()
            finally:
                await call.close()
        else:
            subscription = None if output is None else OutputObservers((lambda *_: None) if output else None)
            facts = await portable_endpoint.follow(operation, argument, receive,
                                                   subscription=subscription, stdout_offset=7)
        assert facts == decode_reply({
            "state": "finished", "return_code": 0 if submitting else None,
            "output_drained": True if output is None else output,
        })
        assert received == ([] if output is False else [("out", b"saved output"), ("err", b"diagnostic")])

    asyncio.run(verify())


@portable
async def portable_controlled_start(request, *, emit, control, output=True):
    await emit("started", {"remote_id": request["id"], "state": "running"})
    if output or await control.readline() != b"follow\n":
        raise RuntimeError("Expected output subscription")
    await emit("out", b"following")
    if await control.readline() != b"unfollow\n":
        raise RuntimeError("Expected output unsubscription")
    await emit("terminal", {"state": "finished", "return_code": 0})

@pytest.mark.parametrize("cancel_waiter", [False, True])
def test_subscription_roundtrip_survives_waiter_cancellation(portable_endpoint, cancel_waiter):
    from kkrunner.client.output import OutputObservers

    async def verify():
        subscription = OutputObservers()
        listener = lambda *_: None
        received = bytearray()

        def output(data, kind, offset):
            assert kind == "out"
            received.extend(data)
            if received == b"following":
                subscription.remove(listener)

        call = await portable_endpoint.open_call(
            Operation.standalone(portable_controlled_start), {"id": "test"},
            output, output=False,
        )
        try:
            assert await asyncio.wait_for(call.wait(acceptance=True), 5) == ({
                "remote_id": "test", "state": "running",
            }, None)
            waiter = asyncio.create_task(call.wait(subscription))
            await asyncio.sleep(0)
            if cancel_waiter:
                waiter.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiter
                waiter = asyncio.create_task(call.wait(subscription))
            subscription.add(listener)
            assert await asyncio.wait_for(waiter, 5) == decode_reply({"state": "finished", "return_code": 0})
            assert received == b"following"
        finally:
            await call.close()

    asyncio.run(verify())


def test_reject_nonportable_operation_before_submission():
    captured = 10
    def nested(value):
        return captured + value
    # Source delivery requires explicit @portable; detailed validation is test-only.
    from kkrunner.targets.implementations.ssh.rpc import operation_command
    with pytest.raises(TypeError, match="@portable"):
        operation_command(Operation.standalone(nested))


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


def test_local_live_invocation_preserves_native_message_objects():
    accepted = {"state": "running", "remote_id": "test"}
    result = {"state": "finished", "return_code": 0}
    native_argument, data = object(), b"output"

    async def produce(argument, *, emit, **options):
        assert argument is native_argument
        await emit("started", accepted)
        await emit("out", data)
        await emit("terminal", result)

    async def check():
        received = []
        call = await LocalTarget().open_call(
            Operation.standalone(produce), native_argument,
            lambda chunk, kind, offset: received.append(chunk),
        )
        try:
            assert await call.wait(acceptance=True) == (accepted, None)
            reply = await call.wait()
            from kkrunner.execution import ExecutionStatus, RunState
            assert reply == (ExecutionStatus(RunState.FINISHED, 0), {})
            assert await call.wait() is reply
            assert await call.close() is reply
            assert received[0] is data
        finally:
            await call.close()

    asyncio.run(check())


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


def test_ordinary_operations_do_not_execute_coroutines(portable_endpoint):
    target = portable_endpoint
    operation = Operation.standalone(portable_async_identity)
    with pytest.raises(TypeError, match="Native operation must be synchronous"):
        target.call(operation, 42)
    with pytest.raises(TypeError, match="Native operation must be synchronous"):
        asyncio.run(target.call_async(operation, 42))


@portable
async def portable_controlled_follow(identity, *, emit, control, output=True):
    if output or await control.readline() != b"follow\n":
        raise RuntimeError("Expected output subscription")
    assert identity == "saved"
    await emit("terminal", {"state": "finished", "return_code": 0})


def test_existing_observation_rejects_submission_wait_but_can_subscribe(portable_endpoint):
    from kkrunner.client.output import OutputObservers

    async def verify():
        subscription = OutputObservers()
        call = await portable_endpoint.open_call(
            Operation.standalone(portable_controlled_follow), "saved", lambda *_: None,
            submitting=False, output=False,
        )
        try:
            with pytest.raises(RuntimeError, match="no submission"):
                await call.wait(acceptance=True)
            subscription.add(lambda *_: None)
            assert await asyncio.wait_for(call.wait(subscription), 5) == decode_reply({
                "state": "finished", "return_code": 0,
            })
        finally:
            await call.close()

    asyncio.run(verify())


@pytest.mark.parametrize("known, output, start", [(True, True, 0), (True, True, 6), (False, True, 0), (False, False, 0)])
def test_follow_replays_named_files_with_known_or_forwarded_completion(portable_endpoint, tmp_path, known, output, start):
    from kkrunner.support.growing_file_tail import observe_named_files

    path = tmp_path / "out"
    path.write_bytes(b"saved output")
    seen = []

    async def completion():
        seen.append("completion")
        return object()  # The native result is not forwarded to the reader.

    async def verify():
        chunks = []
        reply = await asyncio.wait_for(portable_endpoint.follow(
            Operation.standalone(observe_named_files), known,
            lambda data, kind, offset: chunks.append((kind, offset, data)),
            completion=None if known else asyncio.create_task(completion()), decode=decode_delivery,
            output=output, stdout_path=str(path),
            stdout_offset=start, stderr_offset=None,
        ), 5)
        assert reply == (None, {"output_drained": output})
        assert chunks == ([("out", start, b"saved output"[start:])] if output else [])
        assert seen == ([] if known else ["completion"])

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
