"""Source dependencies work without an installed target package."""

import subprocess
import sys

import pytest

from kkrunner.targets.contracts import Operation
from kkrunner.targets.implementations.ssh.rpc import operation_command
from kkrunner.targets.rpc import operation_payload, operation_result
from kkrunner.targets.implementations.ssh.source import portable_bundle
from kkrunner.support.decorators import depends_on, portable


@portable
def increment(value):
    return value + 1


@depends_on(increment)
@portable
def twice_increment(value):
    return increment(increment(value))


@portable
@depends_on(increment, twice_increment)
def dependent_operation(value):
    return increment(twice_increment(value))


def test_portable_dependency_graph_runs_in_isolated_python(tmp_path):
    command = operation_command(
        Operation.standalone(dependent_operation), python=(sys.executable, "-I", "-S"),
    )
    reply = subprocess.run(command, input=operation_payload((39,), {}),
                           text=True, capture_output=True, check=True, cwd=tmp_path, timeout=5)
    assert operation_result(reply.stdout) == 42


def test_conflicting_dependency_names_are_rejected():
    @portable
    def helper(value):
        return value + 1

    @portable
    @depends_on(helper)
    def first(value):
        return helper(value)

    @portable
    def helper(value):
        return value + 2

    @portable
    @depends_on(helper)
    def second(value):
        return helper(value)

    @portable
    @depends_on(first, second)
    def combined(value):
        return first(value) + second(value)

    with pytest.raises(TypeError, match="Conflicting"):
        portable_bundle(combined)


def test_portable_output_notifications_wake_without_polling(tmp_path):
    from kkrunner.support.growing_file_tail import output_notifications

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
        await asyncio.wait_for(changed(), 2)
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
