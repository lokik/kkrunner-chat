"""Local projects and SSH use the same detached supervisor and submission ticket."""

import kkrunner.client.file_session as file_session_module
from kkrunner import FilePlan
from tests._helpers import create_native_run_parts, native_run, prepare_native_submission, drive_native

import asyncio
from tests._helpers import open_native_run

import sys
import time
from dataclasses import replace

import pytest

from kkrunner import RunFileState
from kkrunner.runs import ExecutionMetadata, RunRecord, WorkingDirectory
from kkrunner import ExecutionSpec, RunState
from kkrunner.backends import SupervisedBackend
from kkrunner.backends.contracts import SubmissionNotStarted
from kkrunner.execution import ExecutionStatus
from kkrunner.files import FileEntry, FileManifest, OutputDeclarations
from kkrunner.files.availability import local_manifest
from kkrunner.backends.implementations.supervised.mailbox import recover_submission
from kkrunner.remote.handles import decode_handle, encode_handle
from kkrunner.support.process_identity import ProcessIdentity
from kkrunner.runs.base import FailurePhase
from kkrunner.execution import ExecutionStatus
from kkrunner.client import ExecutionClient, LocalTarget
from kkrunner.files import FileMapping
from kkrunner.backends.config import BackendConfig

RUN_ID = "b" * 32
pytestmark = pytest.mark.skipif(
    __import__("os").name != "posix", reason="The shared supervisor requires POSIX process groups and Unix sockets"
)


@pytest.fixture(autouse=True)
def private_backend_state(tmp_path, monkeypatch):
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "backend-state"))


def _spec(tmp_path, command=None, *, out="out.txt", err="err.txt"):
    return ExecutionSpec(
        argv=command or (sys.executable, "-c", "print('output', flush=True)"),
        file_plan=FilePlan(
        input_file=None,
        output_file=None if out is None else str(tmp_path / out),
        error_file=None if err is None else str(tmp_path / err),
        directory=str(tmp_path),
    ),
    )


def _record(tmp_path, backend_id, *, stdout=True, stderr=True):
    return RunRecord(
        id=f"20261013-{RUN_ID}",
        state=RunState.RUNNING, file_state=RunFileState.WAITING,
        created_at="2026-10-13T08:00:00+00:00",
        updated_at="2026-10-13T08:00:00+00:00",
        execution=ExecutionMetadata(LocalTarget(), WorkingDirectory(str(tmp_path)), backend_id, submission_key=RUN_ID, backend=BackendConfig("kkrunner")),
        files=FileManifest(
            outputs=OutputDeclarations(stdout=FileEntry(local_path=str(tmp_path / "out.txt")) if stdout else None, stderr=FileEntry(local_path=str(tmp_path / "err.txt")) if stderr else None),
        ),
        metadata={"test": {"task": "DOS"}},
        processing_required=True,
    )


def _managed_parts(spec, *, submission_key=RUN_ID, backend=SupervisedBackend, backend_options=None):
    """Prepare one client session without introducing an alternate Run implementation."""
    client = ExecutionClient(backend, backend_options=backend_options)
    part_job, part_files = create_native_run_parts(client, spec, submission_key=submission_key)
    request, staged_files = file_session_module.prepare_submission(part_files.target, part_files.files, part_job.execution.directory, spec=spec)
    prepare_native_submission(part_job, request)
    return part_job, staged_files, request


def _managed_job(spec, *, submission_key=RUN_ID, backend=SupervisedBackend, backend_options=None):
    job, _, request = _managed_parts(spec, submission_key=submission_key,
                                    backend=backend, backend_options=backend_options)
    return job, request


def test_project_launch_reconnect_and_shared_ticket(tmp_path, monkeypatch):
    executor = ExecutionClient(SupervisedBackend)
    runner, request = _managed_job(_spec(tmp_path), submission_key=RUN_ID)
    drive_native(runner, request=request, submit_only=True)
    handle = runner.backend_id
    assert decode_handle(handle)["kind"] == "kkrunner"
    assert recover_submission(RUN_ID) == {"remote_id": handle}
    assert drive_native(runner).return_code == 0
    assert runner.state == RunState.FINISHED
    assert not ProcessIdentity.from_dict({"pid": 1, "start_time": 0, "time_basis": "epoch"}).is_running()
    assert (tmp_path / "out.txt").read_text() == "output\n"
    assert executor.status(_record(tmp_path, handle).execution)[0].state == RunState.FINISHED
    with monkeypatch.context() as patch:
        def unexpected_status(*args, **kwargs):
            pytest.fail("Recovering a submission receipt must not observe the process")

        patch.setattr(SupervisedBackend, "status", staticmethod(unexpected_status))
        # Recovery establishes only native identity; the record owns paths.
        recovered = executor.recover_submission(_record(tmp_path, None).execution)
        assert recovered == {"remote_id": handle}
    executor.acknowledge_submission(_record(tmp_path, handle).execution)
    assert recover_submission(RUN_ID) is None
    assert executor.status(_record(tmp_path, handle).execution)[0].state == RunState.FINISHED
    seen = []
    attached = open_native_run(executor, _record(tmp_path, handle), output_listener=lambda text, kind: seen.append((text, kind)))
    assert not hasattr(attached, "_file_session")
    assert drive_native(attached).return_code == 0
    assert seen == [("output\n", "out")]
    executor.acknowledge(_record(tmp_path, handle).execution)
    assert runner.state == RunState.FINISHED
    assert runner.return_code == 0


def test_project_file_objects_are_not_serialized(tmp_path):
    spec = _spec(tmp_path)
    with (tmp_path / "extra.out").open("w+b") as extra, (tmp_path / "cache.pot").open("w+b") as cache:
        spec = replace(spec, file_plan=replace(spec.file_plan, output_files=(extra,), cache_files=(cache,)))
        runner, request = _managed_job(spec, submission_key=RUN_ID)
        drive_native(runner, request=request, submit_only=True)
        assert drive_native(runner).return_code == 0


def test_process_failure_preserves_execution_phase(tmp_path):
    runner, request = _managed_job(
        _spec(tmp_path, (sys.executable, "-c", "import sys; sys.exit(7)")), submission_key=RUN_ID
    )
    drive_native(runner, request=request, submit_only=True)
    assert drive_native(runner).return_code == 7
    assert runner.state == RunState.FAILED
    assert runner.failure_phase == FailurePhase.EXECUTION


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


def test_missing_ticket_keeps_submission_uncertain(tmp_path):
    assert ExecutionClient(SupervisedBackend).recover_submission(
        _record(tmp_path, None).execution
    ) is None


def test_missing_supervisor_outcome_is_unknown(tmp_path, monkeypatch):
    identity = ProcessIdentity(
        12345, 0, "linux-ticks", "00000000-0000-0000-0000-000000000001",
    ) if sys.platform.startswith("linux") else ProcessIdentity(12345, 0, "epoch")
    monkeypatch.setattr(ProcessIdentity, "read", classmethod(lambda cls, pid: None))
    handle = encode_handle({
        "kind": "kkrunner",
        "identity": identity.to_dict(),
        "receipt_id": "a" * 32,
        "socket_path": str(tmp_path / "socket"),
    })
    assert ExecutionClient(SupervisedBackend).status(_record(tmp_path, handle).execution)[0].state == RunState.UNKNOWN


def test_wildcards_track_concrete_file_availability(tmp_path):
    (tmp_path / "one.dat").write_text("x")
    files = FileManifest(outputs=OutputDeclarations((FileEntry(local_path=str(tmp_path / "*.dat"), kind="pattern", availability_state="pending"),)))
    status = ExecutionStatus(RunState.FINISHED)
    updated = local_manifest(files, status)
    member, = updated.outputs
    assert member.local_path == str(tmp_path / "one.dat")
    assert member.kind == "file"
    assert member.availability_state == "available"


def test_missing_executable_does_not_modify_existing_stdout(tmp_path):
    out = tmp_path / "out.txt"
    out.write_bytes(b"previous")
    runner, request = _managed_job(_spec(tmp_path, (str(tmp_path / "missing-program"),)), submission_key=RUN_ID)
    with pytest.raises(SubmissionNotStarted, match="Executable not found"):
        drive_native(runner, request=request, submit_only=True)
    # Failed pre-launch validation does not initiate a calculation or touch files.
    assert out.read_bytes() == b"previous"


def test_failed_execution_replaces_stale_stdout(tmp_path):
    out = tmp_path / "out.txt"
    out.write_bytes(b"previous")
    runner, request = _managed_job(
        _spec(tmp_path, (sys.executable, "-c", "import sys; sys.exit(7)")), submission_key=RUN_ID
    )
    drive_native(runner, request=request, submit_only=True)
    drive_native(runner)
    assert runner.state == RunState.FAILED
    assert runner.failure_phase == FailurePhase.EXECUTION
    assert out.read_bytes() == b""


def test_none_stream_paths_are_live_only(tmp_path, monkeypatch):
    async def unexpected_follow(self, *args, **kwargs):
        pytest.fail("New supervised submission must not need a separate FOLLOW call")

    monkeypatch.setattr(LocalTarget, "follow", unexpected_follow)
    spec = _spec(tmp_path, (sys.executable, "-c",
                "from pathlib import Path; Path('started').touch(); print('output')"),
                out=None, err=None)
    runner, request = _managed_job(spec, submission_key=RUN_ID)
    seen = []
    runner.add_output_listener(lambda text, kind: seen.append((text, kind)))
    assert drive_native(runner, request=request).return_code == 0
    assert "".join(text for text, kind in seen if kind == "out") == "output\n"
    assert not (tmp_path / "out.txt").exists()
    assert not (tmp_path / "err.txt").exists()
    attached = open_native_run(ExecutionClient(SupervisedBackend), _record(tmp_path, runner.backend_id, stdout=False, stderr=False))
    assert attached.backend_id == runner.backend_id
    assert attached.files.stdout is None
    assert attached.files.stderr is None
    assert attached.state == RunState.FINISHED


def test_untracked_supervised_run_acknowledges_backend_outcome_without_submission_ticket(tmp_path, monkeypatch):
    state = tmp_path / "backend-state"
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(state))
    from kkrunner import ExecutionSpec, FilePlan, Run

    job = Run.create(
        ExecutionSpec([sys.executable, "-c", "print(42)"],
                      file_plan=FilePlan(directory=tmp_path, output_file="untracked.out")),
        backend="kkrunner",
    )
    job.submit()
    assert job.id == job.record.id
    assert job.record.store is None
    assert job.wait().return_code == 0
    assert not list((state / "remote-submissions").glob("*.json"))
    # The completed Run owns the confirmed result; its backend receipt is retired.
    assert job.return_code == 0
    assert SupervisedBackend.status([job.backend_id])[0]["return_code"] is None
    assert not list((state / "remote-outcomes").glob("*.json"))


def test_terminal_without_ticket_is_still_accessible_by_handle(tmp_path):
    runner, request = _managed_job(_spec(tmp_path), submission_key=RUN_ID)
    drive_native(runner, request=request, submit_only=True)
    drive_native(runner)
    assert SupervisedBackend.acknowledge_submission(RUN_ID)
    assert ExecutionClient(SupervisedBackend).status(
        _record(tmp_path, runner.backend_id).execution
    )[0].state == RunState.FINISHED


def test_local_prelaunch_error_is_known_submission_failure(tmp_path, monkeypatch):
    from kkrunner.runs import FailurePhase
    from kkrunner.backends.implementations.supervised import backend as process_operations
    from kkrunner.runs.base import SubmissionNotStarted

    def failed_launch(*args, **kwargs):
        raise OSError("cannot spawn supervisor")

    monkeypatch.setattr(process_operations.subprocess, "Popen", failed_launch)
    runner, request = _managed_job(_spec(tmp_path), submission_key=RUN_ID)
    with pytest.raises(SubmissionNotStarted, match="cannot spawn supervisor"):
        drive_native(runner, request=request, submit_only=True)
    assert runner.backend_id is None
    assert runner.state == RunState.FAILED
    assert runner.failure_phase == FailurePhase.SUBMISSION
    assert not recover_submission(RUN_ID)


def test_cancelled_run_preserves_partial_stream_availability(tmp_path):
    out = tmp_path / "out.txt"
    out.write_bytes(b"partial output\n")
    files = FileManifest(outputs=OutputDeclarations(stdout=FileEntry(local_path=str(out), availability_state="pending")))
    manifest = local_manifest(files, ExecutionStatus(RunState.CANCELLED))
    assert manifest.stdout.availability_state == "available"
    assert out.read_bytes() == b"partial output\n"


def _attached_job(tmp_path, *, state="running", return_code=None):
    """Build a managed Run with real backend identity and cached facts."""
    from kkrunner.client.backend_execution import ExecutionBinding

    binding = ExecutionBinding(
        BackendConfig("kkrunner"), LocalTarget(),
    )
    return native_run(binding, backend_id="opaque-target-id", initial_status=ExecutionStatus(state, return_code=return_code), detached=True)


def test_terminal_local_runner_never_regresses_to_running(tmp_path, monkeypatch):
    runner = _attached_job(tmp_path, state="finished", return_code=0)

    def forbidden_status(backend_id):
        pytest.fail("Reading cached terminal state must not query the backend")

    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", forbidden_status)
    assert runner.state is RunState.FINISHED
    assert runner.return_code == 0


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
    spec = _spec(tmp_path)
    spec = replace(spec, file_plan=replace(
        spec.file_plan,
        output_files=(None, output, "a.dat"),
        input_files=(None, inp, "b.inp"),
        cache_files=(None, cache),
    ))
    part_job, part_files, request = _managed_parts(spec, submission_key=RUN_ID)
    assert request["output_declarations"] == [[output.name, "file"], [str(tmp_path / "a.dat"), "file"]]
    assert request["protected_files"] == [inp.name, str(tmp_path / "b.inp"), cache.name]
    assert request["protected_patterns"] == []
    assert (output.flush_count, inp.flush_count, cache.flush_count) == (1, 1, 1)


def test_submission_cleanup_uses_parsed_manifest_and_protects_caches(tmp_path):
    from kkrunner.files.availability import prepare_target_outputs
    from kkrunner.backends.support.messages import normalize_request

    for name in ("stale.dat", "input.dat", "stdin.dat", "cache.dat", "sync-cache.dat"):
        (tmp_path / name).write_text(name)
    request = {
        "directory": str(tmp_path),
        "argv": [sys.executable, "-c", "pass"],
        "input_file": "input.dat",
        "stdin": "stdin.dat",
        "output_declarations": [["*.dat", "pattern"]],
        "protected_files": ["cache.dat", "sync-cache.dat"],
    }
    prepare_target_outputs(normalize_request(request))
    assert not (tmp_path / "stale.dat").exists()
    for name in ("input.dat", "stdin.dat", "cache.dat", "sync-cache.dat"):
        assert (tmp_path / name).read_text() == name


def test_local_project_request_uses_common_command_fields(tmp_path):
    from kkrunner.execution import MpiSpec
    spec = replace(
        _spec(tmp_path), mpi_argv=("mpi-program", "input.inp"), mpi_uses_stdin=False, mpi=MpiSpec.from_value(3)
    )
    _, _, request = _managed_parts(spec, submission_key=RUN_ID)
    assert request["argv"] == list(spec.argv)
    assert request["mpi"] == spec.mpi.to_dict()
    assert request["directory"] == str(tmp_path)
    assert request["mpi_uses_stdin"] is False
    assert request["mpi_argv"] == list(spec.mpi_argv)


def test_terminal_project_runner_does_not_query_backend(monkeypatch, tmp_path):
    runner = _attached_job(tmp_path, state="finished", return_code=0)

    def forbidden_status(backend_id):
        pytest.fail("Terminal Run must not query the backend on state access")

    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", forbidden_status)
    assert runner.state is RunState.FINISHED
    assert runner.return_code == 0


def test_local_project_invalid_output_is_known_non_submission(tmp_path):
    """Output/cache collisions fail preflight without destroying existing files."""
    from kkrunner.runs.base import SubmissionNotStarted

    existing = tmp_path / "out.txt"
    extra = tmp_path / "other.out"
    existing.write_text("restart cache")
    extra.write_text("old output")
    spec = _spec(tmp_path)
    spec = replace(spec, file_plan=replace(spec.file_plan, cache_files=(str(existing),),
                                          output_files=(str(extra),)))
    client = ExecutionClient(SupervisedBackend)
    with pytest.raises(ValueError, match="Duplicate file declaration: cache"):
        create_native_run_parts(client, spec, submission_key=RUN_ID)
    assert existing.read_text() == "restart cache"
    assert extra.read_text() == "old output"
    assert recover_submission(RUN_ID) is None


@pytest.mark.parametrize("abrupt_exit", [False, True], ids=["normal-exit", "abrupt-exit"])
def test_new_client_process_reopens_store_and_reconnects_to_running_calculation(tmp_path, abrupt_exit):
    import subprocess

    submit = """
import os, sys
from pathlib import Path
from kkrunner import ExecutionSpec, FilePlan, Run, RunManager, RunStore
root = Path(sys.argv[1])
manager = RunManager(RunStore(root / 'runs'))
command = '''
import time
from pathlib import Path
deadline = time.monotonic() + 20
while not Path('resume').exists():
    if time.monotonic() > deadline:
        raise SystemExit(99)
    time.sleep(0.01)
print(42)
'''
run = Run.create(
    ExecutionSpec([sys.executable, '-c', command],
                  file_plan=FilePlan(directory=root, output_file='run.out')),
    backend='kkrunner', tracked=manager,
)
run.submit()
print(run.id, flush=True)
"""
    if abrupt_exit:
        # Simulate abrupt client termination without running monitor cleanup.
        submit += "os._exit(0)\n"
    reconnect = """
import sys
from pathlib import Path
from kkrunner import RunManager, RunState, RunStore
root = Path(sys.argv[1])
manager = RunManager(RunStore(root / 'runs'))
record = manager.store.get(sys.argv[2])
assert manager.refresh([record])[0].state == RunState.RUNNING
run = manager.attach(record.id)
(root / 'resume').touch()
assert run.wait().return_code == 0
assert manager.store.get(record.id).state == RunState.FINISHED
assert (root / 'run.out').read_text() == '42\\n'
"""
    try:
        submitted = subprocess.run(
            [sys.executable, "-c", submit, str(tmp_path)], capture_output=True, text=True, check=True, timeout=10
        )
        run_id = submitted.stdout.strip()
        from kkrunner.runs.records import validate_run_id
        validate_run_id(run_id)
        subprocess.run([sys.executable, "-c", reconnect, str(tmp_path), run_id], check=True, timeout=25)
    finally:
        (tmp_path / "resume").touch()


def test_managed_monitor_preserves_malformed_protocol_error(tmp_path, monkeypatch, caplog):
    """A terminal backend does not erase the local observation failure."""
    import asyncio
    from kkrunner.execution import ExecutionStatus
    from kkrunner.remote.stream import StreamProtocolError

    runner = _attached_job(tmp_path)

    async def follow(backend_id, _on_output, *, output_requested=None, follow_options=None, detached=None):
        raise StreamProtocolError("Unknown supervisor stream protocol")

    def status(execution):
        assert execution.backend_id == runner.backend_id
        return (ExecutionStatus(RunState.FINISHED, return_code=0),)

    monkeypatch.setattr(runner._binding, "_observe", follow)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", status)
    drive_native(runner)
    assert runner.state is RunState.FINISHED
    assert any("Unknown supervisor stream protocol" in message for message in caplog.messages)


def test_unnameable_file_declared_for_local_managed_is_known_prelaunch_error(tmp_path):
    from kkrunner.runs.base import SubmissionNotStarted

    spec = _spec(tmp_path)
    spec = replace(spec, file_plan=replace(spec.file_plan, output_files=(object(),)))
    with pytest.raises(ValueError, match="named file"):
        _managed_job(spec, submission_key=RUN_ID)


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
    client = ExecutionClient(PsijBackend, backend_options={"executor_name": "pbs", "url": "local"})
    identity = encode_handle({"kind": "psij", "executor_name": "pbs", "url": "local", "native_id": "native-id"})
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


def test_local_monitor_uses_in_band_follow_terminal_before_scheduler_status(tmp_path, monkeypatch):
    import asyncio
    from kkrunner.execution import ExecutionStatus

    job = _attached_job(tmp_path)

    async def follow(backend_id, _on_output, *, output_requested=None, follow_options=None, detached=None):
        return ExecutionStatus(RunState.FINISHED, return_code=0), None

    def never_poll(backend_id):
        raise AssertionError("FOLLOW already supplied authoritative terminal facts")

    monkeypatch.setattr(job._binding, "_observe", follow)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", never_poll)
    drive_native(job)
    assert job.state is RunState.FINISHED
    assert job.record.observed_status().return_code == 0

def test_initial_supervised_named_streams_are_not_delivered_twice(tmp_path):
    spec = _spec(tmp_path, (sys.executable, "-c",
                           "import sys; print('out'); print('err', file=sys.stderr)"))
    runner, request = _managed_job(spec)
    seen = {"out": [], "err": []}
    runner.add_output_listener(lambda text, kind: seen[kind].append(text))
    assert drive_native(runner, request=request).return_code == 0
    assert {kind: "".join(chunks) for kind, chunks in seen.items()} == {"out": "out\n", "err": "err\n"}
    assert (tmp_path / "out.txt").read_text() == "out\n"
    assert (tmp_path / "err.txt").read_text() == "err\n"


def test_remove_last_listener_only_unsubscribes_output(tmp_path, monkeypatch):
    import asyncio
    from kkrunner.execution import ExecutionStatus

    job = _attached_job(tmp_path)
    received = []

    def listener(text, kind):
        received.append(text)
        job.remove_output_listener(listener)

    job.add_output_listener(listener)

    async def observe(backend_id, on_output, *, output_requested=None, follow_options=None, detached=None):
        assert output_requested.enabled
        on_output(b"first", "out")
        await asyncio.wait_for(output_requested.wait_for_change(True), 1)
        assert not output_requested.enabled
        assert not job.state.is_terminal
        on_output(b"already in flight", "out")
        job.add_output_listener(listener)
        await asyncio.wait_for(output_requested.wait_for_change(False), 1)
        on_output(b"second", "out")
        return ExecutionStatus(RunState.FINISHED, return_code=0), None

    monkeypatch.setattr(job._binding, "_observe", observe)
    drive_native(job)
    assert job.state is RunState.FINISHED
    assert job.record.observed_status().return_code == 0
    assert job.exception is None
    assert received == ["first", "second"]


def test_native_terminal_reply_with_output_error_needs_no_status_query(tmp_path, monkeypatch, caplog):
    import asyncio

    job = _attached_job(tmp_path)

    async def follow(self, operation, identity, on_output, **options):
        return {"state": "finished", "return_code": 0, "output_error": "cannot read stdout"}

    def forbidden_status(backend_id):
        pytest.fail("Native terminal reply already supplied the outcome")

    monkeypatch.setattr(LocalTarget, "follow", follow)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", forbidden_status)
    drive_native(job)
    assert job.state is RunState.FINISHED
    assert job.record.observed_status().return_code == 0
    assert job.record.observed_status().failure_phase is None
    assert job.record.observed_status().message is None
    assert job.exception is None
    assert any("Output delivery failed: cannot read stdout" in message for message in caplog.messages)
