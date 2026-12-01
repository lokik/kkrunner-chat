"""Local projects and SSH use the same detached supervisor and submission ticket."""

from tests._helpers import named_outputs, ordinary_outputs
from tests._helpers import execution_configuration
from kkrunner.client.backend_execution import status_executions, recover_submission as recover_native_submission, acknowledge_native

from tests._helpers import native_run, drive_native, stage_request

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
    request, staged = stage_request(
        record.execution.target, record.files, record.execution.directory, spec=spec,
        backend=record.execution.backend, detached=record.detached,
        submission_key=record.execution.submission_key,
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


def test_project_file_objects_are_not_serialized(tmp_path):
    spec = _spec(tmp_path)
    with (tmp_path / "extra.out").open("w+b") as extra, (tmp_path / "cache.pot").open("w+b") as cache:
        spec = _spec(tmp_path, output_files=(extra,), cache_files=(cache,))
        runner, request = _managed_job(spec, submission_key=RUN_ID)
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


def test_wildcards_track_concrete_file_availability(tmp_path):
    (tmp_path / "one.dat").write_text("x")
    files = FileManifest(outputs=OutputFiles(declarations=(FileEntry(local_path=str(tmp_path / "*.dat"), kind="pattern", availability_state="pending"),)))
    status = ExecutionStatus(RunState.FINISHED)
    updated = discover_result_files(files, require_outputs=False)
    member, = ordinary_outputs(updated.outputs)
    assert member.local_path == str(tmp_path / "one.dat")
    assert member.kind == "file"
    assert member.availability_state == "available"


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


def test_project_request_flushes_each_declared_file_once(tmp_path):

    class NamedFile:
        def __init__(self, name):
            self.name = str(tmp_path / name)
            self.flush_count = 0

        def flush(self):
            self.flush_count += 1

    output = NamedFile("supplement.out")
    inp = NamedFile("supplement.in")
    cache = NamedFile("restart.pot")
    spec = _spec(tmp_path, output_files=(output, "a.dat"),
                 input_files=(inp, "b.inp"), cache_files=(cache,))
    _, request = _managed_job(spec, submission_key=RUN_ID)
    assert request["output_declarations"] == [[output.name, "file"], [str(tmp_path / "a.dat"), "file"]]
    assert request["protected_files"] == [inp.name, str(tmp_path / "b.inp"), cache.name]
    assert request["protected_patterns"] == []
    assert (output.flush_count, inp.flush_count, cache.flush_count) == (1, 1, 1)


def test_submission_cleanup_uses_parsed_manifest_and_protects_caches(tmp_path):
    from kkrunner.files.availability import prepare_target_outputs

    for name in ("stale.dat", "input.dat", "stdin.dat", "cache.dat", "sync-cache.dat"):
        (tmp_path / name).write_text(name)
    request = {
        "directory": str(tmp_path),
        "argv": [sys.executable, "-c", "pass"],
        "stdin": str(tmp_path / "stdin.dat"),
        "output_declarations": [[str(tmp_path / "*.dat"), "pattern"]],
        "protected_files": [str(tmp_path / name) for name in ("input.dat", "cache.dat", "sync-cache.dat")],
    }
    prepare_target_outputs(request)
    assert not (tmp_path / "stale.dat").exists()
    for name in ("input.dat", "stdin.dat", "cache.dat", "sync-cache.dat"):
        assert (tmp_path / name).read_text() == name


def test_local_project_request_uses_common_command_fields(tmp_path):
    from kkrunner.execution import MpiSpec
    spec = replace(
        _spec(tmp_path), mpi_argv=("mpi-program", "input.inp"), mpi_uses_stdin=False, mpi=MpiSpec.from_value(3)
    )
    _, request = _managed_job(spec, submission_key=RUN_ID)
    assert request["argv"] == list(spec.argv)
    assert request["mpi"] == spec.mpi.to_dict()
    assert request["directory"] == str(tmp_path)
    assert request["mpi_uses_stdin"] is False
    assert request["mpi_argv"] == list(spec.mpi_argv)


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


def test_unnameable_file_declared_for_local_managed_is_known_prelaunch_error(tmp_path):
    from kkrunner.runs.base import SubmissionNotStarted

    with pytest.raises(ValueError, match="named file"):
        _spec(tmp_path, output_files=(object(),))


def test_local_follow_uses_psij_backend_with_original_job_identity(tmp_path, monkeypatch):
    import asyncio
    from kkrunner.backends import PsijBackend
    from kkrunner.targets.contracts import Operation
    from kkrunner.remote.handles import encode_handle

    calls = []

    async def follow(job_ref, stdout, stderr, *, control, **options):
        assert isinstance(control, asyncio.StreamReader)
        calls.append((job_ref, options))
        return {"state": "running", "return_code": None}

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


@pytest.mark.parametrize("named", [False, True])
def test_initial_supervised_streams_are_delivered_once(tmp_path, monkeypatch, named):
    async def unexpected_follow(self, *args, **kwargs):
        pytest.fail("New supervised submission must not need a separate FOLLOW call")

    monkeypatch.setattr(LocalTarget, "follow", unexpected_follow)
    spec = _spec(tmp_path, (sys.executable, "-c",
                           "import sys; print('out'); print('err', file=sys.stderr)"),
                 out="out.txt" if named else None, err="err.txt" if named else None)
    runner, request = _managed_job(spec)
    seen = {"out": [], "err": []}
    runner.add_output_listener(lambda text, kind: seen[kind].append(text))
    assert drive_native(runner, request=request).return_code == 0
    assert {kind: "".join(chunks) for kind, chunks in seen.items()} == {"out": "out\n", "err": "err\n"}
    for kind, path in (("stdout", tmp_path / "out.txt"), ("stderr", tmp_path / "err.txt")):
        assert path.exists() is named
        assert (getattr(runner.record.files.outputs, kind) is not None) is named
        if named:
            assert path.read_text() == path.stem + "\n"
    assert status_executions(runner.record.execution)[0].state == RunState.FINISHED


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
