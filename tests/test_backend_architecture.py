"""Behavioral checks for backend/location independence and portable direct I/O."""

from tests._helpers import execution_configuration, configured_run
from kkrunner.client.backend_execution import status_executions

from kkrunner import FilePlan
import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
from kkrunner.runs.records import RunRecord

import psutil
import pytest

from kkrunner import ExecutionSpec, Run
from kkrunner.backends import DirectBackend, PsijBackend, SupervisedBackend, SlurmBackend
from kkrunner.targets import LocalTarget, SshTarget
from kkrunner.files import FileManifest, FileMapping
from kkrunner.backends.config import BackendConfig
from kkrunner.targets.contracts import Operation
from kkrunner.targets.implementations.ssh.rpc import operation_command
from kkrunner.targets.rpc import operation_payload


class LoopbackSshTransport(SshTarget):
    """Execute the actual SSH payload locally, without replacing its protocol."""

    def __init__(self):
        super().__init__("loopback", python_command=(sys.executable,))

    def _command(self, argv, cwd=None):
        assert cwd is None
        return argv


@pytest.mark.parametrize("backend, options", [
    (DirectBackend, {}), (SupervisedBackend, {}), (SlurmBackend, {}),
    (PsijBackend, {}), (PsijBackend, {"executor_name": "SLURM"}),
    (PsijBackend, {"executor_name": "pbs"}),
    (PsijBackend, {"executor_name": "slurm", "url": "remote://pbs"}),
])
@pytest.mark.parametrize("location", ("local", "ssh"))
def test_backend_and_location_round_trip_independently(tmp_path, backend, options, location):
    target = LocalTarget() if location == "local" else SshTarget("example")
    config = BackendConfig(backend.name, options)
    record = RunRecord.new(directory=tmp_path, target=target, backend=config,
                           remote_directory=None if target.is_local else "/work",
                           files=FileManifest(mapping=None if target.is_local else FileMapping(tmp_path, "/work")))
    restored = RunRecord.from_dict(json.loads(json.dumps(record.to_dict()))).execution
    assert restored.backend == config
    assert restored.backend.implementation is backend
    assert restored.target == target


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("backend", [None, SupervisedBackend])
def test_process_backend_selection_is_explicit(tmp_path, monkeypatch, tracked, backend):
    from kkrunner import RunManager, MemoryRunStore

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    manager = RunManager(MemoryRunStore()) if tracked else False
    spec = ExecutionSpec((sys.executable, "-c", "print('ok')"),
                         file_plan=FilePlan(directory=tmp_path, output_file="stdout"))
    run = Run.create(spec, tracked=manager, backend=backend)
    expected = DirectBackend if backend is None else SupervisedBackend
    assert run.record.execution.backend == BackendConfig(expected.name)
    assert run.record.execution.target == LocalTarget()
    assert run.run().return_code == 0
    assert (tmp_path / "stdout").read_text().strip() == "ok"
    assert run.record.execution.backend.implementation is expected
    if tracked:
        assert manager.store.get(run.id).execution.backend.implementation is expected


@pytest.mark.parametrize("backend", (DirectBackend, SupervisedBackend))
def test_same_ssh_endpoint_runs_selected_backend(tmp_path, monkeypatch, backend):
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    local, remote = tmp_path / "client", tmp_path / "target"
    local.mkdir()

    client = execution_configuration(backend, target=LoopbackSshTransport())
    spec = ExecutionSpec(
        (sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr)"),
        file_plan=FilePlan(
        directory=str(local),
        output_file="stdout",
        error_file="stderr",
        mapping=FileMapping(local_root=str(local), remote_root=str(remote)),
    ),
    )
    run = configured_run(client, spec, tracked=False)
    assert run.run().return_code == 0
    assert (local / "stdout").read_bytes() == (remote / "stdout").read_bytes() == b"out\n"
    assert (local / "stderr").read_bytes() == (remote / "stderr").read_bytes() == b"err\n"
    # Even direct execution has an opaque live-session identity; it is not a
    # durable reattachment guarantee.
    assert run.backend_id is not None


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
        python=(sys.executable, "-I"), submitting=True,
    )
    payload = operation_payload(({
        "argv": [sys.executable, "-u", "-c", code], "directory": str(tmp_path),
    },), {})
    process = subprocess.Popen((*command, payload), stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    child_pid = None
    readers = []
    try:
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


def test_native_scheduler_status_contains_only_execution_facts(monkeypatch):
    from kkrunner.backends.implementations.slurm import scheduler

    name = scheduler.submission_marker("run-42")
    monkeypatch.setattr(scheduler, "_scheduler_output",
                        lambda argv: f"42|{name}|COMPLETED|7:0|2026-01-01T00:00:00\n" if argv[0] == "sacct" else "")
    status = scheduler.statuses([("42", name)])[("42", name)]
    assert status["state"] == "failed"
    assert status["return_code"] == 7
    assert "files" not in status
    assert "execution" not in status
    assert "backend_id" not in status


def test_local_direct_preserves_client_streams_and_working_directory(tmp_path):
    from io import BytesIO

    before = (os.getcwd(), sys.stdout, sys.stderr, os.get_blocking(1), os.get_blocking(2))
    output, error = BytesIO(), BytesIO()

    async def execute():
        return await DirectBackend.stream(
            {"argv": [sys.executable, "-c", "print('local')"], "directory": str(tmp_path)},
            stdout=output, stderr=error, control=asyncio.StreamReader(),
        )

    assert asyncio.run(execute())["state"] == "finished"
    assert output.getvalue() == b"local\n"
    assert (os.getcwd(), sys.stdout, sys.stderr, os.get_blocking(1), os.get_blocking(2)) == before


def test_native_psij_status_contains_only_execution_facts(monkeypatch):
    from types import SimpleNamespace
    from kkrunner.remote.handles import encode_handle

    native_status = SimpleNamespace(state=SimpleNamespace(name="COMPLETED"), exit_code=7, message="native")
    from kkrunner.backends.implementations.psij import backend as psij_backend
    monkeypatch.setattr(psij_backend, "_attach_job", lambda identity: SimpleNamespace(status=native_status))
    remote_id = encode_handle({"kind": "psij", "executor_name": "pbs", "url": None, "native_id": "42"})
    facts = PsijBackend.status([remote_id])[0]
    assert facts["state"] == "failed"
    assert facts["return_code"] == 7
    assert facts["error"] == "native"
    assert "files" not in facts
    assert "execution" not in facts


def test_status_batches_native_identities_independently_of_submission_options(tmp_path, monkeypatch):
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory

    client = execution_configuration(PsijBackend, backend_options={"executor_name": "pbs"})
    directory = WorkingDirectory(str(tmp_path))
    matching = ExecutionMetadata(
        client.target, directory, backend_id="job-1",
        backend=BackendConfig("psij", {"executor_name": "pbs"}),
    )
    different = ExecutionMetadata(
        client.target, directory, backend_id="job-2",
        backend=BackendConfig("psij", {"executor_name": "slurm"}),
    )
    calls = []

    def invoke(self, operation, tokens):
        calls.append((operation.method, tokens))
        return [{"state": "running"} for _ in tokens]

    def validate(*args, **kwargs):
        pytest.fail("Already validated backend options must not be revalidated")

    monkeypatch.setattr(type(client.target), "call", invoke)
    monkeypatch.setattr(PsijBackend, "validate_options", classmethod(validate))

    from dataclasses import replace
    incompatible = replace(different, backend=BackendConfig("direct"))
    with pytest.raises(ValueError, match="different transport or backend"):
        status_executions(matching, incompatible)
    assert calls == []
    first, second = status_executions(matching, different)
    assert first.state.value == second.state.value == "running"
    assert matching.backend_id == "job-1"
    assert not hasattr(first, "backend_id")
    assert calls == [("status", ["job-1", "job-2"])]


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


@pytest.mark.parametrize("reply", [{}, {"remote_id": "job"}, None])
def test_native_status_requires_explicit_state(tmp_path, monkeypatch, reply):
    from kkrunner.backends.contracts import decode_job_status
    from kkrunner.execution import RunState
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory

    client = execution_configuration(DirectBackend)
    execution = ExecutionMetadata(client.target, WorkingDirectory(str(tmp_path)),
                                  backend=client.backend, backend_id="job")
    monkeypatch.setattr(type(client.target), "call", lambda *args: [reply])
    with pytest.raises(ValueError, match="Invalid backend status reply"):
        decode_job_status(reply)
    with pytest.raises(ValueError, match="Invalid backend status reply"):
        status_executions(execution)
    assert decode_job_status({"state": "unknown"}).state == RunState.UNKNOWN
    with pytest.raises(ValueError):
        decode_job_status({"state": "collecting"})

