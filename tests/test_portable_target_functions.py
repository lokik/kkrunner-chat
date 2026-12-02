"""The one-source native services must run without an installed kkrunner."""

import json
import subprocess
import sys

import pytest

from kkrunner.targets.contracts import Operation
from kkrunner.targets.implementations.ssh.rpc import operation_command
from tests.transfer_helpers import LoopbackSshTransport
from kkrunner.files.availability import prepare_target_outputs
from kkrunner.support.decorators import portable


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


