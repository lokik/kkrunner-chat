"""The one-source native services must run without an installed kkrunner."""

import json
import subprocess
import sys

import pytest

from kkrunner.backends.support.process import prepare_mpi
from kkrunner.targets.contracts import Operation
from kkrunner.targets.implementations.ssh.rpc import operation_command
from tests.transfer_helpers import LoopbackSshTransport
from kkrunner.files.availability import prepare_target_outputs
from kkrunner.support.decorators import portable


def test_portable_mpi_preparation_matches_local_execution(tmp_path):
    # The explicit executable exists on both sides; no installed MPI is needed.
    request = {
        "argv": [sys.executable], "mpi_argv": [sys.executable, "input.inp"],
        "mpi_uses_stdin": True,
        "directory": str(tmp_path),
        "mpi": {"required": True, "launcher": [sys.executable, "--bind"], "process_count": 3},
    }
    native = prepare_mpi(request)
    isolated = LoopbackSshTransport(isolated=True).call(Operation.standalone(prepare_mpi), request)
    assert native == ([sys.executable, "--bind", "-np", "3", *request["mpi_argv"]], True, None)
    assert isolated == list(native)


@portable
async def async_binary_operation(*, stream):
    return None


@pytest.mark.parametrize("direction", ("input", "output"))
def test_binary_bootstrap_requires_synchronous_native_operation(direction):
    command = operation_command(
        Operation.standalone(async_binary_operation), python=(sys.executable, "-I", "-S"),
        stream=direction,
    )
    result = subprocess.run(
        command, input=json.dumps({"args": [], "kwargs": {}}) + "\n",
        text=True, capture_output=True,
    )
    assert result.returncode != 0
    assert "Native operation must be synchronous" in result.stderr
    assert "was never awaited" not in result.stderr


