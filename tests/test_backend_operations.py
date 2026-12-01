"""Backend operations are static methods, independently dispatchable via SSH."""

import json
import subprocess
import sys

import pytest

from kkrunner.backends import backend_class
from kkrunner.targets.implementations.ssh.source import operation_bundle
from kkrunner.targets.contracts import Operation
from kkrunner.targets.implementations.ssh.rpc import operation_command

MANAGED_OPERATIONS = {"submit", "status", "cancel", "recover", "follow"}
SUPERVISED_OPERATIONS = {"submit_and_follow", "acknowledge", "acknowledge_submission"}


@pytest.mark.parametrize("kind", ("kkrunner", "psij", "slurm"))
def test_backend_imports_in_fresh_interpreter(kind):
    backend = backend_class(kind)
    script = ("import importlib,json,sys\n"
              "cls=getattr(importlib.import_module(sys.argv[1]),sys.argv[2])\n"
              "print(json.dumps(sorted(k for k,v in vars(cls).items() if isinstance(v,staticmethod))))\n")
    result = subprocess.run([sys.executable, "-c", script, backend.__module__, backend.__name__],
                            check=True, capture_output=True, text=True)
    expected = MANAGED_OPERATIONS
    if kind == "kkrunner":
        expected = expected | SUPERVISED_OPERATIONS
    elif kind == "psij":
        expected = expected - {"recover"}
    elif kind == "slurm":
        expected = expected - {"follow"}
    assert set(json.loads(result.stdout)) == expected


def test_direct_backend_exposes_its_own_operations():
    backend = backend_class("direct")
    assert {name for name, member in vars(backend).items()
            if isinstance(member, staticmethod) and not name.startswith("_")} == {
        "status", "cancel", "stream", "follow",
    }


@pytest.mark.parametrize("kind", ("kkrunner", "psij", "slurm"))
def test_ssh_helper_imports_one_backend_method(kind):
    backend = backend_class(kind)
    operation = Operation.for_backend(backend, "submit")
    symbol, definitions = operation_bundle(operation)
    assert operation_bundle(operation) == (symbol, definitions)
    (name, source), = definitions
    assert name == symbol
    assert source.startswith(f"def {symbol}(")
    compile(source, "<backend operation>", "exec")
    assert f"from {backend.__module__} import {backend.__name__}" in source
    assert f"return {backend.__name__}.submit(*args, **kwargs)" in source
    assert source.count("def ") == 1


@pytest.mark.parametrize("kind", ("kkrunner", "psij", "slurm"))
def test_operation_command_dispatches_static_method(kind):
    backend = backend_class(kind)
    operation = Operation.for_backend(backend, "status")
    command = operation_command(operation)
    assert command[:2] == ("python3", "-c")
    compile(command[2], "<backend operation>", "exec")
    assert f"return {backend.__name__}.status" in command[2]


@pytest.mark.parametrize("kind", ("direct", "kkrunner", "psij", "slurm"))
def test_backend_operation_reference_is_well_formed(kind):
    backend = backend_class(kind)
    method = "status" if kind == "slurm" else "follow"
    operation = Operation.for_backend(backend, method)
    assert operation.backend is backend
    assert operation.method == method
    assert operation.function is None


def test_portable_direct_stream_is_self_contained():
    backend = backend_class("direct")
    command = operation_command(Operation.for_backend(backend, "stream"), submitting=True)
    code = command[-1]
    compile(code, "<portable direct stream>", "exec")
    from kkrunner.targets.implementations.ssh.source import portable_bundle
    symbol, _ = portable_bundle(backend.stream)
    assert f"async def {symbol}(request" in code
    assert "from kkrunner" not in code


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
