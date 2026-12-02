"""A backend operation has the same contract in both execution locations."""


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


@portable
async def portable_async_identity(value=None, *, stream=None):
    return value


def test_ordinary_and_binary_operations_do_not_execute_coroutines(portable_endpoint):
    target = portable_endpoint
    operation = Operation.standalone(portable_async_identity)
    with pytest.raises(TypeError, match="Native operation must be synchronous"):
        target.call(operation, 42)
    with pytest.raises(TypeError, match="Native operation must be synchronous"):
        asyncio.run(target.call_async(operation, 42))
    if not target.is_local:
        for direction in ("input", "output"):
            command = operation_command(operation, python=(sys.executable, "-I", "-S"), stream=direction)
            result = subprocess.run(command, input=json.dumps({"args": [], "kwargs": {}}) + "\n",
                                    text=True, capture_output=True)
            assert result.returncode != 0
            assert "Native operation must be synchronous" in result.stderr
            assert "was never awaited" not in result.stderr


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


def test_operation_requires_a_declared_public_static_method():
    operation = Operation.for_backend(_OperationFixture, "public")
    assert operation.method == "public" and operation.function is _OperationFixture.public
    for backend, name in ((*((_OperationFixture, name) for name in ("_private", "class_method", "instance_method", "missing", None)),
                           (_InheritedOperation, "public"))):
        with pytest.raises(ValueError, match="static backend operation"):
            Operation.for_backend(backend, name)

    class Nested:
        public = staticmethod(lambda: 42)

    with pytest.raises(TypeError, match="top-level class"):
        Operation.for_backend(Nested, "public")
