"""A backend operation has the same contract in both execution locations."""


from kkrunner.backends.contracts import decode_delivery
import asyncio
import json
import subprocess
import sys
from kkrunner.targets.implementations.ssh.rpc import operation_command

import pytest

from kkrunner.targets.contracts import Operation
from kkrunner.targets import LocalTarget
from .transfer_helpers import LoopbackSshTransport
from kkrunner.support.decorators import portable


@pytest.fixture(params=[LocalTarget, LoopbackSshTransport])
def portable_endpoint(request):
    return LocalTarget() if request.param is LocalTarget else LoopbackSshTransport(isolated=True)


def test_reject_nonportable_operation_before_submission():
    captured = 10
    def nested(value):
        return captured + value
    # Source delivery requires explicit @portable; detailed validation is test-only.
    with pytest.raises(TypeError, match="@portable"):
        LoopbackSshTransport().call(Operation.standalone(nested))


@portable
async def portable_async_identity(value=None, *, stream=None):
    return value


def test_ordinary_operations_do_not_execute_coroutines(portable_endpoint):
    target = portable_endpoint
    operation = Operation.standalone(portable_async_identity)
    with pytest.raises(TypeError, match="Native operation must be synchronous"):
        target.call(operation, 42)
    with pytest.raises(TypeError, match="Native operation must be synchronous"):
        asyncio.run(target.call_async(operation, 42))


@pytest.mark.parametrize("direction", ("input", "output"))
def test_binary_bootstrap_requires_synchronous_native_operation(direction):
    command = operation_command(
        Operation.standalone(portable_async_identity), python=(sys.executable, "-I", "-S"),
        stream=direction,
    )
    result = subprocess.run(
        command, input=json.dumps({"args": [], "kwargs": {}}) + "\n",
        text=True, capture_output=True,
    )
    assert result.returncode != 0
    assert "Native operation must be synchronous" in result.stderr
    assert "was never awaited" not in result.stderr


@pytest.mark.parametrize("portable_endpoint, known, output, start", [
    (LocalTarget, True, True, 0), (LoopbackSshTransport, True, True, 6),
    (LoopbackSshTransport, False, True, 0), (LocalTarget, False, False, 0),
], indirect=["portable_endpoint"])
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
    operation = Operation.for_backend(_OperationFixture, "public")
    assert operation.method == "public" and operation.function is _OperationFixture.public
    with pytest.raises(ValueError, match="static backend operation"):
        Operation.for_backend(_InheritedOperation, "public")

    class Nested:
        public = staticmethod(lambda: 42)

    with pytest.raises(TypeError, match="top-level class"):
        Operation.for_backend(Nested, "public")
