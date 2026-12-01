"""Backend operations are static methods, independently dispatchable via SSH."""

import pytest

from kkrunner.backends import backend_class
from kkrunner.targets.contracts import Operation
from kkrunner.targets.implementations.ssh.rpc import operation_command


@pytest.mark.parametrize("kind", ("kkrunner", "psij", "slurm"))
def test_status_operation_command_compiles(kind):
    backend = backend_class(kind)
    operation = Operation.for_backend(backend, "status")
    command = operation_command(operation)
    assert command[:2] == ("python3", "-c")
    compile(command[2], "<backend operation>", "exec")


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
