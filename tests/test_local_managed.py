import kkrunner.client.file_session as file_session_module
"""Local projects and SSH use the same detached supervisor and submission ticket."""

from tests._helpers import named_outputs, ordinary_outputs
from tests._helpers import execution_configuration
from kkrunner.client.backend_execution import recover_submission as recover_native_submission, acknowledge_native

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
from kkrunner.runs.base import FailurePhase
from kkrunner.execution import ExecutionStatus
from kkrunner.targets import LocalTarget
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


@pytest.mark.parametrize("cancel", [False, True])
def test_project_launch_reconnect_and_shared_receipt(tmp_path, monkeypatch, cancel):
    spec = _spec(tmp_path, (sys.executable, "-c", "import time; print('started', flush=True); time.sleep(30)")) if cancel else _spec(tmp_path)
    runner, request = _managed_job(spec, submission_key=RUN_ID)
    drive_native(runner, request=request, submit_only=True)
    handle = runner.backend_id
    assert handle.startswith("kkrunner:")
    if cancel:
        runner.cancel()
    result = drive_native(runner)
    if cancel:
        assert runner.state == RunState.CANCELLED
        assert SupervisedBackend.status([handle])[0]["state"] == "cancelled"
    else:
        assert result.return_code == 0
    with monkeypatch.context() as patch:
        def unexpected_status(*args, **kwargs):
            pytest.fail("Recovering a submission receipt must not observe the process")

        patch.setattr(SupervisedBackend, "status", staticmethod(unexpected_status))
        # Recovery establishes only native identity; the record owns paths.
        recovered = recover_native_submission(_record(tmp_path, None).execution)
        assert recovered == {"remote_id": handle}
    acknowledge_native(_record(tmp_path, handle).execution)
    assert SupervisedBackend.recover(RUN_ID, {}) is None


def test_project_request_flushes_buffered_input(tmp_path):
    path = tmp_path / "input"
    with path.open("w") as stream:
        stream.write("calculation input")
        _managed_job(_spec(tmp_path, input_files=(stream,)))
        assert path.read_text() == "calculation input"


def test_supervised_spawn_failure_is_definite_rejection(tmp_path, monkeypatch):
    from kkrunner.backends.implementations.supervised import backend as process_operations
    from kkrunner.runs import FailurePhase

    runner, request = _managed_job(_spec(tmp_path), submission_key=RUN_ID)

    def failed_launch(*args, **kwargs):
        raise OSError("cannot spawn supervisor")

    monkeypatch.setattr(process_operations.subprocess, "Popen", failed_launch)
    with pytest.raises(SubmissionNotStarted, match="cannot spawn supervisor"):
        drive_native(runner, request=request, submit_only=True)
    assert runner.backend_id is None
    assert SupervisedBackend.recover(RUN_ID, {}) is None
    assert runner.state == RunState.FAILED
    assert runner.record.failure_phase == FailurePhase.SUBMISSION


def test_monitor_preserves_protocol_diagnostic_when_status_fails(monkeypatch):
    from kkrunner.remote.stream import StreamProtocolError

    job = native_run(client=execution_configuration("psij", target=LocalTarget()),
                     backend_id="opaque-target-id", initial_status=ExecutionStatus(RunState.RUNNING),
                     detached=True)
    calls = []

    async def follow(self, operation, identity, on_output, **options):
        assert identity == job.backend_id
        raise StreamProtocolError("Unknown stream protocol")

    def status(execution):
        calls.append(execution.backend_id)
        raise ValueError("status parsing failed")

    monkeypatch.setattr(LocalTarget, "follow", follow)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", status)
    drive_native(job)
    observed = job.record.observed_status()
    assert observed.failure_phase is None
    assert (observed.state, observed.return_code, observed.message) == (
        RunState.UNKNOWN, None, "Unknown stream protocol")
    assert calls == ["opaque-target-id"]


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
