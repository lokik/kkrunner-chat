import kkrunner.client.file_session as file_session_module
"""Local projects and SSH use the same detached supervisor and submission ticket."""

from tests._helpers import named_outputs, ordinary_outputs
from tests._helpers import execution_configuration
from kkrunner.client.backend_execution import status_executions, recover_submission as recover_native_submission, acknowledge_native

from tests._helpers import native_run, drive_native

import asyncio

import sys
import time
from dataclasses import replace

import pytest

from kkrunner import RunFileState
from kkrunner.runs import ExecutionMetadata, RunRecord, WorkingDirectory
from kkrunner import ExecutionSpec, Run, RunState
from kkrunner.backends import SupervisedBackend
from kkrunner.backends.contracts import SubmissionNotStarted
from kkrunner.execution import ExecutionStatus
from kkrunner.files import FileEntry, FileManifest, OutputFiles
from kkrunner.files.availability import discover_result_files
from kkrunner.backends.implementations.supervised.mailbox import recover_submission
from kkrunner.remote.handles import encode_handle
from kkrunner.support.process_identity import ProcessIdentity
from kkrunner.runs.base import FailurePhase
from kkrunner.execution import ExecutionStatus
from kkrunner.targets import LocalTarget
from kkrunner.files import FileMapping
from kkrunner.backends.config import BackendConfig

RUN_ID = "b" * 32
pytestmark = pytest.mark.skipif(
    __import__("os").name != "posix", reason="The shared supervisor requires POSIX process groups and Unix sockets"
)


@pytest.fixture(autouse=True)
def private_backend_state(tmp_path, monkeypatch):
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "backend-state"))


def _spec(tmp_path, command=None, *, out="out.txt", err="err.txt", **files):
    return ExecutionSpec.from_declarations(
        argv=command or (sys.executable, "-c", "print('output', flush=True)"),
        input_file=None,
        output_file=None if out is None else str(tmp_path / out),
        error_file=None if err is None else str(tmp_path / err),
        directory=str(tmp_path), **files,
    )


def _record(tmp_path, backend_id, *, stdout=True, stderr=True):
    return RunRecord(
        id=f"20261013-{RUN_ID}",
        state=RunState.RUNNING, file_state=RunFileState.WAITING,
        created_at="2026-10-13T08:00:00+00:00",
        updated_at="2026-10-13T08:00:00+00:00",
        execution=ExecutionMetadata(LocalTarget(), WorkingDirectory(str(tmp_path)), backend_id, submission_key=RUN_ID, backend=BackendConfig("kkrunner")),
        files=FileManifest(
            outputs=named_outputs(stdout=FileEntry(local_path=str(tmp_path / "out.txt")) if stdout else None, stderr=FileEntry(local_path=str(tmp_path / "err.txt")) if stderr else None)),
        metadata={"test": {"task": "DOS"}},
        processing_required=True,
    )


def _managed_job(spec, *, submission_key=RUN_ID, backend=SupervisedBackend, backend_options=None):
    """Prepare a native-only test with the actual staged file evidence."""
    client = execution_configuration(backend, backend_options=backend_options)
    run = native_run(client=client, spec=spec, submission_key=submission_key, detached=True)
    record = run.record
    request, staged = file_session_module.prepare_submission(
        record, spec=spec,
    )
    run._record = record.update_files(files=staged, file_state=RunFileState.PREPROCESSING)
    return run, request


def test_project_launch_reconnect_and_shared_ticket(tmp_path, monkeypatch):
    assert recover_native_submission(_record(tmp_path, None).execution) is None
    runner, request = _managed_job(_spec(tmp_path), submission_key=RUN_ID)
    drive_native(runner, request=request, submit_only=True)
    handle = runner.backend_id
    assert handle.startswith("kkrunner:")
    assert recover_submission(RUN_ID) == {"remote_id": handle}
    assert drive_native(runner).return_code == 0
    assert runner.state == RunState.FINISHED
    assert (tmp_path / "out.txt").read_text() == "output\n"
    assert status_executions(_record(tmp_path, handle).execution)[0].state == RunState.FINISHED
    with monkeypatch.context() as patch:
        def unexpected_status(*args, **kwargs):
            pytest.fail("Recovering a submission receipt must not observe the process")

        patch.setattr(SupervisedBackend, "status", staticmethod(unexpected_status))
        # Recovery establishes only native identity; the record owns paths.
        recovered = recover_native_submission(_record(tmp_path, None).execution)
        assert recovered == {"remote_id": handle}
    acknowledge_native(_record(tmp_path, handle).execution, "acknowledge_submission")
    assert recover_submission(RUN_ID) is None
    assert status_executions(_record(tmp_path, handle).execution)[0].state == RunState.FINISHED
    seen = []
    record = replace(_record(tmp_path, handle), detached=True)
    attached = Run(record=record, output_listener=lambda text, kind: seen.append((text, kind)))
    assert drive_native(attached).return_code == 0
    assert seen == [("output\n", "out")]
    acknowledge_native(_record(tmp_path, handle).execution, "acknowledge")
    assert runner.state == RunState.FINISHED
    assert runner.record.return_code == 0


def test_project_file_handles_are_flushed_once_and_not_serialized(tmp_path):
    import json

    class NamedFile:
        def __init__(self, path):
            self.name = str(path)
            self.flush_count = 0

        def flush(self):
            self.flush_count += 1

    output = NamedFile(tmp_path / "supplement.out")
    inp = NamedFile(tmp_path / "supplement.in")
    cache = NamedFile(tmp_path / "restart.pot")
    for path in (inp.name, cache.name):
        from pathlib import Path
        Path(path).touch()
    spec = _spec(tmp_path, output_files=(output,), input_files=(inp, inp), cache_files=(cache,))
    runner, request = _managed_job(spec, submission_key=RUN_ID)
    assert request["output_declarations"] == [[output.name, "file"]]
    assert request["protected_declarations"] == [[name, "file"] for name in (inp.name, cache.name)]
    assert (output.flush_count, inp.flush_count, cache.flush_count) == (1, 1, 1)
    assert json.loads(json.dumps(request)) == request
    drive_native(runner, request=request, submit_only=True)
    assert drive_native(runner).return_code == 0


def test_cancel_is_supervisor_owned_and_nonblocking(tmp_path):
    runner, request = _managed_job(
        _spec(tmp_path, (sys.executable, "-c", "import time; print('started', flush=True); time.sleep(30)")),
        submission_key=RUN_ID,
    )
    drive_native(runner, request=request, submit_only=True)
    started = time.monotonic()
    runner.cancel()
    assert time.monotonic() - started < 2
    drive_native(runner)
    assert runner.state == RunState.CANCELLED
    assert SupervisedBackend.status([runner.backend_id])[0]["state"] == "cancelled"


def test_untracked_supervised_run_acknowledges_backend_outcome_without_submission_ticket(tmp_path, monkeypatch):
    state = tmp_path / "backend-state"
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(state))
    from kkrunner import ExecutionSpec, Run

    job = Run.create(
        ExecutionSpec.from_declarations([sys.executable, "-c", "print(42)"],directory=tmp_path, output_file="untracked.out"),
        backend="kkrunner",
    )
    job.submit()
    assert job.id == job.record.id
    assert job.record.store is None
    assert job.wait().return_code == 0
    assert not list((state / "remote-submissions").glob("*.json"))
    # The completed Run owns the confirmed result; its backend receipt is retired.
    assert job.record.return_code == 0
    assert SupervisedBackend.status([job.backend_id])[0]["return_code"] is None
    assert not list((state / "remote-outcomes").glob("*.json"))


def _attached_job(tmp_path, *, state="running", return_code=None):
    """Build a managed Run with real backend identity and cached facts."""
    return native_run(client=execution_configuration("kkrunner"), backend_id="opaque-target-id", initial_status=ExecutionStatus(state, return_code=return_code), detached=True)


def test_terminal_local_runner_never_regresses_to_running(tmp_path, monkeypatch):
    runner = _attached_job(tmp_path, state="finished", return_code=0)

    def forbidden_status(backend_id):
        pytest.fail("Reading cached terminal state must not query the backend")

    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", forbidden_status)
    assert runner.state is RunState.FINISHED
    assert runner.record.return_code == 0


def test_local_project_invalid_output_is_known_non_submission(tmp_path):
    """Output/cache collisions fail preflight without destroying existing files."""
    from kkrunner.runs.base import SubmissionNotStarted

    existing = tmp_path / "out.txt"
    extra = tmp_path / "other.out"
    existing.write_text("restart cache")
    extra.write_text("old output")
    with pytest.raises(ValueError, match="Duplicate file declaration: cache"):
        _spec(tmp_path, cache_files=(existing,), output_files=(extra,))
    assert existing.read_text() == "restart cache"
    assert extra.read_text() == "old output"
    assert recover_submission(RUN_ID) is None


def test_local_follow_uses_psij_backend_with_original_job_identity(tmp_path, monkeypatch):
    import asyncio
    from kkrunner.backends import PsijBackend
    from kkrunner.targets.contracts import Operation
    from kkrunner.remote.handles import encode_handle

    calls = []

    async def follow(job_ref, *, emit, control, **options):
        assert isinstance(control, asyncio.StreamReader)
        calls.append((job_ref, options))
        await emit("terminal", {"state": "running", "return_code": None})

    monkeypatch.setattr(PsijBackend, "follow", staticmethod(follow))
    client = execution_configuration(PsijBackend, backend_options={"executor_name": "pbs", "url": "local"})
    identity = encode_handle("psij", {"executor_name": "pbs", "url": "local", "native_id": "native-id"})
    result = asyncio.run(client.target.follow(
        Operation.for_backend(PsijBackend, "follow"), identity, lambda *_: None,
        stdout_offset=4, stderr_offset=None, stdout_path=str(tmp_path / "run.out"),
        stderr_path=None,
    ))
    assert result["state"] == "running"
    assert calls == [(identity, {
        "stdout_offset": 4, "stderr_offset": None,
        "stdout_path": str(tmp_path / "run.out"), "stderr_path": None,
    })]


def test_remove_last_listener_only_unsubscribes_output(tmp_path, monkeypatch):
    import asyncio
    from kkrunner.execution import ExecutionStatus

    job = _attached_job(tmp_path)
    received = []

    def listener(text, kind):
        received.append(text)
        job.remove_output_listener(listener)

    job.add_output_listener(listener)

    async def observe(record, *, follow_options=None):
        subscription = job._output_observers
        assert subscription.enabled
        subscription.emit_bytes(b"first", "out")
        await asyncio.wait_for(subscription.wait_for_change(True), 1)
        assert not subscription.enabled
        assert not job.state.is_terminal
        subscription.emit_bytes(b"already in flight", "out")
        job.add_output_listener(listener)
        await asyncio.wait_for(subscription.wait_for_change(False), 1)
        subscription.emit_bytes(b"second", "out")
        return ExecutionStatus(RunState.FINISHED, return_code=0), None, None

    monkeypatch.setattr(job, "_observe_native", observe)
    drive_native(job)
    assert job.state is RunState.FINISHED
    assert job.record.observed_status().return_code == 0
    assert job.exception is None
    assert received == ["first", "second"]


@pytest.mark.parametrize("failure", ["missing", "spawn", "exit"])
def test_supervised_failure_certainty_depends_on_submission_boundary(tmp_path, monkeypatch, failure):
    from kkrunner.backends.implementations.supervised import backend as process_operations
    from kkrunner.runs import FailurePhase

    out = tmp_path / "out.txt"
    out.write_bytes(b"previous")
    command = (str(tmp_path / "missing-program"),) if failure == "missing" else (
        sys.executable, "-c", "import sys; sys.exit(7)")
    runner, request = _managed_job(_spec(tmp_path, command), submission_key=RUN_ID)
    if failure == "spawn":
        def failed_launch(*args, **kwargs):
            raise OSError("cannot spawn supervisor")
        monkeypatch.setattr(process_operations.subprocess, "Popen", failed_launch)
    if failure == "exit":
        drive_native(runner, request=request, submit_only=True)
        assert drive_native(runner).return_code == 7
        assert runner.backend_id
        assert runner.record.failure_phase == FailurePhase.EXECUTION
        assert out.read_bytes() == b""
    else:
        match = "Executable not found" if failure == "missing" else "cannot spawn supervisor"
        with pytest.raises(SubmissionNotStarted, match=match):
            drive_native(runner, request=request, submit_only=True)
        assert runner.backend_id is None
        assert not recover_submission(RUN_ID)
        if failure == "missing":
            assert out.read_bytes() == b"previous"
        else:
            assert runner.record.failure_phase == FailurePhase.SUBMISSION
    assert runner.state == RunState.FAILED


@pytest.mark.parametrize("backend", ["kkrunner", "psij"])
@pytest.mark.parametrize("failure", [None, "output", "protocol", "unavailable"])
def test_monitor_preserves_native_outcome_and_observation_diagnostics(tmp_path, monkeypatch, caplog, backend, failure):
    from kkrunner.remote.stream import StreamProtocolError

    job = native_run(client=execution_configuration(backend, target=LocalTarget()),
                     backend_id="opaque-target-id", initial_status=ExecutionStatus(RunState.RUNNING),
                     detached=True)
    calls = []

    async def follow(self, operation, identity, on_output, **options):
        assert identity == job.backend_id
        if failure in ("protocol", "unavailable"):
            raise StreamProtocolError("Unknown stream protocol")
        facts = {"state": "finished", "return_code": 0}
        if failure == "output":
            facts["output_error"] = "cannot read stdout"
        return facts

    def status(execution):
        assert execution.backend_id == job.backend_id
        calls.append(execution)
        if failure == "protocol":
            return (ExecutionStatus(RunState.FINISHED, return_code=0),)
        if failure == "unavailable":
            raise ValueError("status parsing failed")
        pytest.fail("FOLLOW already supplied authoritative terminal facts")

    monkeypatch.setattr(LocalTarget, "follow", follow)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", status)
    drive_native(job)
    observed = job.record.observed_status()
    assert observed.failure_phase is None
    if failure == "unavailable":
        assert job.state == RunState.UNKNOWN
        assert observed.return_code is None
        assert observed.message == "Unknown stream protocol"
    else:
        assert job.state == RunState.FINISHED
        assert observed.return_code == 0 and observed.message is None
        assert job.exception is None
    if failure == "output":
        assert "Output delivery failed: cannot read stdout" in caplog.text
    if failure == "protocol":
        assert "Unknown stream protocol" in caplog.text
    assert len(calls) == int(failure in ("protocol", "unavailable"))


@pytest.mark.parametrize("exit_mode", ["normal", "abrupt", "observer_crash"])
def test_new_client_process_reopens_store_and_reconnects_to_running_calculation(tmp_path, exit_mode):
    import subprocess

    submit = """
import os, sys
from pathlib import Path
from kkrunner import ExecutionSpec, Run, RunManager, RunStore
root, mode = Path(sys.argv[1]), sys.argv[2]
manager = RunManager(RunStore(root / 'runs'))
command = '''
import time
from pathlib import Path
print('started', flush=True)
deadline = time.monotonic() + 40
while not Path('resume').exists():
    if time.monotonic() > deadline:
        raise SystemExit(99)
    time.sleep(0.01)
Path('answer.txt').write_text('42')
print('finished')
'''
run = Run.create(
    ExecutionSpec.from_declarations([sys.executable, '-u', '-c', command],
                                    directory=root, output_file='run.out',
                                    output_files=(root / 'answer.txt',)),
    backend='kkrunner', tracked=manager, detached=True,
)
(root / 'run-id').write_text(run.id)
if mode == 'observer_crash':
    def crash(text, kind):
        if 'started' in text:
            os._exit(17)
    run.add_output_listener(crash)
    run.run()
else:
    run.submit()
    if mode == 'abrupt':
        os._exit(0)
"""
    reconnect = """
import sys
from pathlib import Path
from kkrunner import RunManager, RunState, RunStore
root = Path(sys.argv[1])
manager = RunManager(RunStore(root / 'runs'))
record = manager.store.get((root / 'run-id').read_text())
assert record.execution.backend_id is not None
assert manager.refresh([record])[0].state == RunState.RUNNING
run = manager.attach(record.id)
(root / 'resume').touch()
assert run.wait().return_code == 0
completed = manager.store.get(record.id)
assert completed.state == RunState.FINISHED
assert completed.execution.backend_id == record.execution.backend_id
assert completed.files.outputs.captured_at is not None
assert (root / 'run.out').read_text().splitlines() == ['started', 'finished']
assert (root / 'answer.txt').read_text() == '42'
"""
    try:
        submitted = subprocess.run(
            [sys.executable, "-c", submit, str(tmp_path), exit_mode],
            capture_output=True, text=True, timeout=20,
        )
        assert submitted.returncode == (17 if exit_mode == "observer_crash" else 0), submitted.stderr
        from kkrunner.runs.records import validate_run_id
        validate_run_id((tmp_path / "run-id").read_text())
        subprocess.run([sys.executable, "-c", reconnect, str(tmp_path)], check=True, timeout=25)
    finally:
        (tmp_path / "resume").touch()
