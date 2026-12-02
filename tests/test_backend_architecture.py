"""Behavioral checks for backend/location independence and portable direct I/O."""

from tests._helpers import capture_stream


import asyncio
import os
import signal
import subprocess
import sys
import threading
import time

import psutil
import pytest

from kkrunner.backends import DirectBackend
from kkrunner.targets.contracts import Operation
from kkrunner.targets.implementations.ssh.rpc import live_payload, operation_command


def _alive(pid):
    try:
        return psutil.Process(pid).status() not in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD)
    except psutil.NoSuchProcess:
        return False


@pytest.mark.skipif(os.name != "posix", reason="Direct process groups and pipe readiness require POSIX")
@pytest.mark.parametrize("descriptor", (1, 2))
def test_cancel_stops_calculation_while_remote_output_is_blocked(tmp_path, descriptor):
    """No output consumer may prevent the independent control reader running."""
    code = (
        "import os; from pathlib import Path; Path('pid').write_text(str(os.getpid()));\n"
        f"while True: os.write({descriptor}, b'x' * 65536)"
    )
    command = operation_command(
        Operation.for_backend(DirectBackend, "stream"),
        python=(sys.executable, "-I"),
    )
    payload = live_payload(({
        "argv": [sys.executable, "-u", "-c", code], "directory": str(tmp_path), "detached": False,
    },), {})
    process = subprocess.Popen(command, stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    child_pid = None
    readers = []
    try:
        process.stdin.write(payload)
        process.stdin.flush()
        deadline = time.monotonic() + 5
        pid_file = tmp_path / "pid"
        while child_pid is None:
            try:
                child_pid = int(pid_file.read_text())
            except (FileNotFoundError, ValueError):
                assert time.monotonic() < deadline, "Calculation did not start"
                time.sleep(.01)
        time.sleep(.2)  # Let the finite pipe capacity apply backpressure.
        process.stdin.write(b"cancel\n")
        process.stdin.flush()
        deadline = time.monotonic() + 3
        while _alive(child_pid) and time.monotonic() < deadline:
            time.sleep(.01)
        assert not _alive(child_pid), "Blocked output stalled the cancellation control reader"

        def discard(source):
            while source.read(65536):
                pass

        # Pending output is still delivered; cancellation does not discard it.
        for source in (process.stdout, process.stderr):
            reader = threading.Thread(target=discard, args=(source,), daemon=True)
            reader.start()
            readers.append(reader)
        # The subprocess is the SSH operation wrapper, not the calculation.
        # Cancellation kills the calculation but the wrapper completes normally.
        assert process.wait(timeout=5) == 0
    finally:
        if process.poll() is None:
            process.kill()
        if child_pid is not None:
            try:
                os.killpg(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait()
        process.stdin.close()
        for reader in readers:
            reader.join(timeout=2)
        process.stdout.close()
        process.stderr.close()


def test_local_direct_preserves_client_streams_and_working_directory(tmp_path):
    from io import BytesIO

    before = (os.getcwd(), sys.stdout, sys.stderr, os.get_blocking(1), os.get_blocking(2))
    output, error = BytesIO(), BytesIO()

    async def execute():
        return await capture_stream(DirectBackend.stream,
            {"argv": [sys.executable, "-c", "print('local')"], "directory": str(tmp_path), "detached": False},
            stdout=output, stderr=error, control=asyncio.StreamReader(),
        )

    assert asyncio.run(execute())["state"] == "finished"
    assert output.getvalue() == b"local\n"
    assert (os.getcwd(), sys.stdout, sys.stderr, os.get_blocking(1), os.get_blocking(2)) == before


def test_local_history_metadata_does_not_load_ssh_implementation():
    code = """
import sys
from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
from kkrunner.targets import LocalTarget, target_from_dict, require_persistable_target

ssh = "kkrunner.targets.implementations.ssh.target"
assert ssh not in sys.modules
target = LocalTarget()
execution = ExecutionMetadata(target, WorkingDirectory("."))
assert execution.submitted("local-job").target is target
assert target.to_dict() == {"kind": "local"}
assert require_persistable_target(target_from_dict(target.to_dict())) == target
old = target_from_dict({"kind": "old-transport", "host": "old"})
assert require_persistable_target(old) is old
assert ssh not in sys.modules

# Preserve exact-class validation, including for custom local subclasses.
class Custom(LocalTarget):
    pass
try:
    require_persistable_target(Custom())
except TypeError:
    pass
else:
    raise AssertionError("Custom targets must not become persistable")
"""
    subprocess.run((sys.executable, "-c", code), check=True)
