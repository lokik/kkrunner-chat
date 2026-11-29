"""Backend operations are static methods, independently dispatchable via SSH."""

import json
import subprocess
import sys

import pytest

from kkrunner.backends import backend_class
from kkrunner.backends.support.class_helper import static_methods
from kkrunner.targets.implementations.ssh.helpers import ssh_function
from kkrunner.client.contracts import Operation
from kkrunner.targets.implementations.ssh.rpc import operation_command

MANAGED_OPERATIONS = {"submit", "status", "cancel", "recover", "follow",
                      "acknowledge", "acknowledge_submission"}


@pytest.mark.parametrize("kind", ("kkrunner", "psij"))
def test_managed_backend_exposes_static_operations(kind):
    expected = MANAGED_OPERATIONS | ({"submit_and_follow"} if kind == "kkrunner" else set())
    assert set(static_methods(backend_class(kind))) == expected


@pytest.mark.parametrize("kind", ("kkrunner", "psij"))
def test_backend_imports_in_fresh_interpreter(kind):
    backend = backend_class(kind)
    script = ("import importlib,json,sys\n"
              "cls=getattr(importlib.import_module(sys.argv[1]),sys.argv[2])\n"
              "print(json.dumps(sorted(k for k,v in vars(cls).items() if isinstance(v,staticmethod))))\n")
    result = subprocess.run([sys.executable, "-c", script, backend.__module__, backend.__name__],
                            check=True, capture_output=True, text=True)
    expected = MANAGED_OPERATIONS | ({"submit_and_follow"} if kind == "kkrunner" else set())
    assert set(json.loads(result.stdout)) == expected


def test_direct_backend_exposes_its_own_operations():
    assert set(static_methods(backend_class("direct"))) == {"prepare_mpi", "prepare_target_outputs", "status", "cancel", "stream", "follow"}


@pytest.mark.parametrize("kind", ("kkrunner", "psij"))
def test_ssh_helper_imports_one_backend_method(kind):
    backend = backend_class(kind)
    operation = Operation.for_backend(backend, "submit")
    helper = ssh_function(operation)
    assert ssh_function(operation) is helper
    source = helper.__source__
    assert f"from {backend.__module__} import {backend.__name__}" in source
    assert f"return {backend.__name__}.submit(*args, **kwargs)" in source
    assert source.count("def ") == 1


@pytest.mark.parametrize("kind", ("kkrunner", "psij"))
def test_operation_command_dispatches_static_method(kind):
    backend = backend_class(kind)
    operation = Operation.for_backend(backend, "status")
    command = operation_command(operation)
    assert command[:2] == ("python3", "-c")
    compile(command[2], "<backend operation>", "exec")
    assert f"return {backend.__name__}.status" in command[2]


@pytest.mark.parametrize("kind", ("direct", "kkrunner", "psij"))
def test_backend_operation_reference_is_well_formed(kind):
    backend = backend_class(kind)
    method = "stream" if kind == "direct" else "follow"
    operation = Operation.for_backend(backend, method)
    assert operation.backend is backend
    assert operation.method == method
    assert operation.function is None


@pytest.mark.parametrize("kind", ("kkrunner", "psij"))
def test_managed_backend_has_no_stream_operation(kind):
    backend = backend_class(kind)
    assert not hasattr(backend, "stream")
    with pytest.raises(ValueError, match="not a static backend operation"):
        Operation.for_backend(backend, "stream")


def test_portable_direct_stream_is_self_contained():
    backend = backend_class("direct")
    command = operation_command(Operation.for_backend(backend, "stream"), framed="execute")
    code = command[-1]
    compile(code, "<portable direct stream>", "exec")
    assert "async def stream(request" in code
    assert "from kkrunner" not in code
