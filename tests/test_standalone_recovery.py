"""Behavioral contracts introduced by the extraction, without application imports."""

from kkrunner import FilePlan
from ._helpers import use_test_native

from ._helpers import save_snapshot

from kkrunner.files.availability import capture_result_files
from kkrunner import RunFileState
from kkrunner.client import ExecutionClient
from kkrunner.files import FileMapping, OutputDeclarations
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread

from unittest.mock import AsyncMock, Mock

import pytest

from kkrunner.runs import CorruptRunRecord
from kkrunner import ExecutionOutcome, ExecutionSpec, RunState, RunStore
from kkrunner.files import FileEntry, FileManifest
from kkrunner.backends import SupervisedBackend
from kkrunner.runs.manager import RunManager
from kkrunner.runs.processing import ProcessingPending


def pending(manager, directory):
    output = directory / "stdout.txt"
    output.write_text("answer")
    record = manager.store.save(manager.new_record(
        directory=directory,
        processing_required=True,
        files=FileManifest(outputs=OutputDeclarations(stdout=FileEntry(local_path=str(output)))),
        metadata={"example": {"label": "answer", "tags": ["one"]}},
    ))
    return save_snapshot(
        record,
        state=RunState.FINISHED,
        file_state=RunFileState.POSTPROCESSING,
        return_code=0,
        execution=record.execution.submitted("test-backend"),
        files=capture_result_files(record.files),
    )



@pytest.mark.parametrize("fails", [False, True])
def test_refresh_reads_current_postprocessing_outcome_without_backend(tmp_path, monkeypatch, fails):
    manager = RunManager(RunStore(tmp_path / "runs"))
    stale = pending(manager, tmp_path)
    assert stale.execution.backend_id is not None

    def process(outcome):
        if fails:
            raise ValueError("parser failed")
        return Path(outcome.output_file).read_text()

    if fails:
        with pytest.raises(ValueError, match="parser failed"):
            manager.retry_postprocessing(stale, process)
    else:
        assert manager.retry_postprocessing(stale, process) == "answer"
    completed = manager.store.get(stale.id)
    assert completed.state == RunState.FINISHED
    assert completed.file_state == (RunFileState.FAILED if fails else RunFileState.POSTPROCESSED)

    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", lambda _: pytest.fail("Postprocessing is not backend state"))
    assert manager.refresh((stale,)) == (completed,)


def test_opaque_metadata_is_json_and_recursively_immutable(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = pending(manager, tmp_path)
    with pytest.raises(TypeError):
        record.metadata["example"]["label"] = "changed"
    with pytest.raises(ValueError, match="identity or metadata"):
        manager.store.update(record, lambda current: replace(current, metadata={"other": {}}))
    assert manager.store.get(record.id) == record
    with pytest.raises(ValueError, match="Backend identity"):
        manager.store.update(
            record,
            lambda current: replace(
                current,
                execution=replace(current.execution, backend_id="different"),
            ),
        )
    with pytest.raises(TypeError):
        manager.new_record(directory=tmp_path, metadata={"example": object()})
    with pytest.raises(ValueError):
        manager.new_record(directory=tmp_path, metadata={"example": float("nan")})


def test_corrupt_record_is_not_hidden_during_enumeration(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = pending(manager, tmp_path)
    path = manager.store._path(record)
    data = json.loads(path.read_text())
    data["schema_version"] = 99
    path.write_text(json.dumps(data))
    with pytest.raises(CorruptRunRecord):
        manager.store.runs()


@pytest.mark.parametrize("by_id", [False, True])
def test_processing_claim_excludes_other_clients(tmp_path, monkeypatch, by_id):
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = pending(manager, tmp_path)
    entered, release = Event(), Event()
    results = []

    def callback(outcome):
        entered.set()
        assert release.wait(5)
        return 42

    thread = Thread(target=lambda: results.append(manager.retry_postprocessing(record.id, callback)))
    thread.start()
    assert entered.wait(5)
    try:
        other = RunManager(RunStore(store.directory))
        with monkeypatch.context() as patch:
            if not by_id:
                patch.setattr(record.store, "get",
                              lambda _: pytest.fail("An owned bound record needs no preliminary read"))
            with pytest.raises(ProcessingPending):
                other.retry_postprocessing(record.id if by_id else record,
                                           lambda outcome: pytest.fail("duplicate callback"))
    finally:
        release.set()
        thread.join(5)
    assert results == [42]
    assert store.get(record.id).state == RunState.FINISHED


def test_process_death_releases_processing_claim(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = pending(manager, tmp_path)
    script = """
import os, sys
from kkrunner.runs.manager import RunManager
from kkrunner.runs.records import RunStore
manager = RunManager(RunStore(sys.argv[1]))
manager.retry_postprocessing(sys.argv[2], lambda outcome: os._exit(17))
"""
    child = subprocess.run([sys.executable, "-c", script, str(manager.store.directory), record.id], timeout=15)
    assert child.returncode == 17
    interrupted = manager.store.get(record.id)
    assert interrupted.state == RunState.FINISHED
    assert interrupted.file_state == RunFileState.POSTPROCESSING
    assert manager.retry_postprocessing(record.id, lambda outcome: Path(outcome.output_file).read_text()) == "answer"
    completed = manager.store.get(record.id)
    assert completed.state == RunState.FINISHED



def test_retry_uses_current_processing_eligibility_not_supplied_snapshot(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    current = pending(manager, tmp_path)
    stale = replace(current, state=RunState.RUNNING, return_code=None)
    assert manager.retry_postprocessing(stale, lambda outcome: "parsed") == "parsed"
    completed = manager.store.get(current.id)
    assert completed.state == RunState.FINISHED
    with pytest.raises(ValueError, match="Only ready, failed or interrupted postprocessing"):
        manager.retry_postprocessing(current, lambda outcome: pytest.fail("Already processed"))
    assert manager.store.get(current.id) == completed


def test_modified_artifacts_are_not_reprocessed(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = pending(manager, tmp_path)
    Path(record.files.output_file).write_text("different")
    with pytest.raises(ValueError, match="unchanged captured artifacts"):
        manager.retry_postprocessing(record.id, lambda outcome: pytest.fail("unverified callback"))
    assert manager.store.get(record.id).file_state == RunFileState.POSTPROCESSING


def test_managed_execution_needs_no_result_processor(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    manager = RunManager(RunStore(tmp_path / "runs"))
    run = ExecutionClient(SupervisedBackend).create_run(
        ExecutionSpec(
            [sys.executable, "-c", "print(42)"],
            file_plan=FilePlan(directory=tmp_path, output_file=tmp_path / "stdout.txt"),
        ), tracked=manager,
    )
    assert isinstance(run.run(), ExecutionOutcome)
    record = manager.store.get(run.id)
    assert record.state == RunState.FINISHED
    assert record.files.captured_at is not None


def test_required_processing_can_be_supplied_after_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    manager = RunManager(RunStore(tmp_path / "runs"))
    run = ExecutionClient(SupervisedBackend).create_run(
        ExecutionSpec(
            [sys.executable, "-c", "print(42)"],
            file_plan=FilePlan(directory=tmp_path, output_file=tmp_path / "stdout.txt"),
        ), tracked=manager,
        processing_required=True,
    )
    with pytest.raises(ProcessingPending):
        run.run()
    assert manager.store.get(run.id).file_state == RunFileState.READY
    other = RunManager(RunStore(manager.store.directory))
    def unexpected_backend(*args, **kwargs):
        pytest.fail("Prepared local files must not require an execution client")

    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", unexpected_backend)
    assert other.retry_postprocessing(
        run.id, lambda outcome: int(Path(outcome.output_file).read_text())
    ) == 42
    assert other.store.get(run.id).state == RunState.FINISHED


def test_local_observation_detaches_without_stopping_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    manager = RunManager(RunStore(tmp_path / "runs"))
    run = ExecutionClient(SupervisedBackend).create_run(
        ExecutionSpec(
            [sys.executable, "-c", "import time; time.sleep(.4); print(42)"],
            file_plan=FilePlan(directory=tmp_path, output_file=tmp_path / "stdout.txt"),
        ), tracked=manager,
    )
    run.submit()
    identity = run.backend_id
    run.stop_observation()
    run.wait()
    assert manager.store.get(run.id).state == RunState.UNKNOWN
    other = RunManager(RunStore(manager.store.directory))
    attached = other.attach(run.id)
    assert attached.wait().return_code == 0
    assert attached.backend_id == identity
    assert other.store.get(run.id).state == RunState.FINISHED



@pytest.mark.skipif(sys.platform == "win32", reason="The supervisor requires POSIX")
def test_tracked_execution_survives_observer_process_death(tmp_path, monkeypatch):
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "backend-state"))
    store = tmp_path / "runs"
    release = tmp_path / "release"
    script = """
import os, sys
from pathlib import Path
from kkrunner import ExecutionSpec, FilePlan, RunStore
from kkrunner.backends import SupervisedBackend
from kkrunner.client import ExecutionClient
from kkrunner.runs.manager import RunManager

root = Path(sys.argv[1])
manager = RunManager(RunStore(root / "runs"))
run = ExecutionClient(SupervisedBackend).create_run(
    ExecutionSpec(
        (sys.executable, "-u", "-c", sys.argv[2]),
        file_plan=FilePlan(directory=root, output_file=root / "stdout.txt", output_files=(root / "answer.txt",)),
    ),
    tracked=manager, detached=True,
)
(root / "run-id").write_text(run.id)

def crash(text, kind):
    if "started" in text:
        os._exit(17)

run.add_output_listener(crash)
run.run()
"""
    calculation = (
        "import time; from pathlib import Path\n"
        "print('started', flush=True)\n"
        "deadline = time.monotonic() + 40\n"
        "while not Path('release').exists():\n"
        "    if time.monotonic() >= deadline: raise TimeoutError('not released')\n"
        "    time.sleep(.05)\n"
        "Path('answer.txt').write_text('42')\n"
        "print('finished', flush=True)\n"
    )
    try:
        child = subprocess.run(
            [sys.executable, "-c", script, str(tmp_path), calculation], timeout=20,
        )
        assert child.returncode == 17
        run_id = (tmp_path / "run-id").read_text()
        other = RunManager(RunStore(store))
        record = other.store.get(run_id)
        assert not record.state.is_terminal
        assert record.execution.backend_id is not None
        attached = other.attach(run_id)
    finally:
        release.touch()
    assert attached.wait().return_code == 0
    completed = other.store.get(run_id)
    assert completed.state == RunState.FINISHED
    assert completed.execution.backend_id == record.execution.backend_id
    assert completed.files.captured_at is not None
    assert (tmp_path / "stdout.txt").read_text().splitlines() == ["started", "finished"]
    assert (tmp_path / "answer.txt").read_text() == "42"


def test_refresh_captures_artifacts_without_result_processor(tmp_path, monkeypatch):
    from kkrunner.execution import ExecutionStatus
    from kkrunner.backends import DirectBackend

    manager = RunManager(RunStore(tmp_path / "runs"))
    client = ExecutionClient(DirectBackend)
    use_test_native(monkeypatch, client)
    output = tmp_path / "stdout.txt"
    output.write_text("42")
    record = manager.store.save(manager.new_record(
        directory=tmp_path, backend=client.backend,
        files=FileManifest(outputs=OutputDeclarations(stdout=FileEntry(local_path=str(output)))),
    ))
    record = save_snapshot(record, state=RunState.RUNNING,
                                execution=record.execution.submitted("job-1"))
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    pending = record.update_native(status)
    assert pending.state == RunState.FINISHED
    assert pending.file_state == RunFileState.DISCOVERING
    assert pending.files.captured_at is None
    monkeypatch.setattr(client, "status", Mock(side_effect=lambda *runs: (status,)))
    (completed,) = manager.refresh((pending,))
    assert completed.state == RunState.FINISHED
    assert completed.files.captured_at is not None
    assert completed.files.stdout.version.is_current()
    output.write_text("changed")
    assert not completed.files.stdout.version.is_current()


@pytest.mark.parametrize(
    "field,value",
    [
        ("execution", "not an execution"),
        ("files", None),
        ("created_at", "yesterday"),
        ("id", "../another-record"),
        ("return_code", "0"),
        ("message", {}),
    ],
)
def test_current_schema_rejects_invalid_field_types(tmp_path, field, value):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = pending(manager, tmp_path)
    path = manager.store._path(record)
    data = json.loads(path.read_text())
    assert data["schema_version"] == record.to_dict()["schema_version"]
    data[field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(CorruptRunRecord) as error:
        manager.store.get(record.id)
    assert str(path) in str(error.value)


def test_failed_download_can_resume_without_job(tmp_path, monkeypatch):
    from kkrunner.runs import FailurePhase
    from kkrunner.backends import SupervisedBackend
    from kkrunner.client import SshTarget

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()

    # Use a reconstructable, supported SSH transport even though the test
    # executes its remote shell locally. Custom transport subclasses cannot be
    # reattached from durable RunRecords.
    ssh_stub = tmp_path / "ssh-loopback"
    ssh_stub.write_text('#!/bin/sh\nshift\nexec /bin/sh -c "$1"\n')
    ssh_stub.chmod(0o755)
    transport = SshTarget(host="loopback", ssh=str(ssh_stub), python_command=(sys.executable,))
    from kkrunner.files import transport as file_transport

    original_get_files = file_transport.get_files
    fail_download = True

    def get_files(target, files, *args, **kwargs):
        if fail_download and any(str(source).endswith("answer.txt") for source, _ in files):
            raise OSError("interrupted download")
        return original_get_files(target, files, *args, **kwargs)

    monkeypatch.setattr(file_transport, "get_files", get_files)
    executor = ExecutionClient(SupervisedBackend, target=transport)
    manager = RunManager(RunStore(tmp_path / "runs"))
    run = executor.create_run(
        ExecutionSpec(
            [sys.executable, "-c", "from pathlib import Path; Path('answer.txt').write_text('42'); print('done')"],
            file_plan=FilePlan(
            directory=local,
            output_file=local / "stdout",
            output_files=(local / "answer.txt",),
            mapping=FileMapping(local_root=local, remote_root=remote),
        ),
        ), tracked=manager,
    )
    with pytest.raises(OSError, match="interrupted download"):
        run.run()
    failed = manager.store.get(run.id)
    assert failed.state == RunState.FINISHED
    assert failed.file_failure_phase == FailurePhase.DOWNLOAD
    assert failed.return_code == 0
    fail_download = False
    def unexpected_job(*args, **kwargs):
        pytest.fail("File collection must not construct a native execution binding")

    from kkrunner.client.backend_execution import ExecutionBinding
    monkeypatch.setattr(ExecutionBinding, "__init__", unexpected_job)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", unexpected_job)
    completed = manager.collect_files(failed)
    assert completed.return_code == 0
    assert completed.file_state == RunFileState.DONE
    assert manager.store.get(run.id).state == RunState.FINISHED
    assert (local / "answer.txt").read_text() == "42"


@pytest.mark.parametrize("memory", [False, True])
def test_download_reactivation_preserves_completed_members_and_native_outcome(tmp_path, memory, monkeypatch):
    from kkrunner import MemoryRunStore
    from kkrunner.execution import FailurePhase, ExecutionStatus
    from kkrunner.files import OutputFiles

    manager = RunManager(MemoryRunStore() if memory else RunStore(tmp_path / "runs"))
    files = FileManifest(
        outputs=OutputFiles((FileEntry(local_path=str(tmp_path / "answer"), availability_state="failed",
                           availability_message="interrupted"),), stdout=FileEntry(local_path=str(tmp_path / "stdout"), availability_state="skipped")),
    )
    record = manager.store.save(manager.new_record(directory=tmp_path, files=files))
    ended = record.update_native(ExecutionStatus(RunState.FINISHED))
    failed = ended.update_files(file_state=RunFileState.FAILED,
                                file_failure_phase=FailurePhase.DOWNLOAD,
                                file_message="interrupted")
    reserve = manager._reactivate_file_reservation

    def refine(candidate, activate, **kwargs):
        failed.update_native(ExecutionStatus(RunState.FAILED, return_code=7))
        return reserve(candidate, activate, **kwargs)

    monkeypatch.setattr(manager, "_reactivate_file_reservation", refine)
    with manager._try_file_ownership(failed, required=True) as (current, owned):
        assert owned
        reopened = manager._reopen_download_owned(current)
    assert reopened.file_state == RunFileState.COLLECTING
    assert reopened.finished_at is None
    assert reopened.file_failure_phase is None
    assert reopened.file_message is None
    assert reopened.state == RunState.FAILED
    assert reopened.return_code == 7
    assert reopened.files.stdout == files.stdout
    assert reopened.files.outputs.entries[0].availability_state == "pending"
    assert reopened.files.outputs.entries[0].availability_message is None
    assert manager.store.get(failed.id) == reopened


@pytest.mark.parametrize("processing", [False, True])
def test_failed_file_retry_does_not_change_history_on_conflict(tmp_path, monkeypatch, processing):
    from kkrunner import MemoryRunStore
    from kkrunner.execution import FailurePhase, ExecutionStatus
    from kkrunner.runs import DuplicateSubmissionError

    store = MemoryRunStore()
    manager = RunManager(store)
    output = tmp_path / "answer"
    output.write_text("answer")
    manifest = FileManifest(outputs=OutputDeclarations(stdout=FileEntry(
        local_path=str(output), availability_state="available" if processing else "failed",
    )))
    if processing:
        manifest = capture_result_files(manifest)
    record = store.save(manager.new_record(
        directory=tmp_path, files=manifest, processing_required=processing,
    ))
    ended = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    failed = ended.update_files(file_state=RunFileState.FAILED,
                                file_failure_phase=(FailurePhase.POSTPROCESSING if processing
                                                    else FailurePhase.DOWNLOAD),
                                file_message="interrupted")
    writer = manager.new_record(directory=tmp_path, files=FileManifest(outputs=OutputDeclarations(stdout=FileEntry(str(output)))))
    competing = manager.reserve(writer, preprocessing=True)
    monkeypatch.setattr(manager, "refresh", lambda *_: pytest.fail("Retry must not refresh conflicts"))
    with pytest.raises(DuplicateSubmissionError) as error:
        if processing:
            manager.retry_postprocessing(failed, lambda _: pytest.fail("unexpected processor"))
        else:
            manager.collect_files(failed)
    assert error.value.conflicts == (competing,)
    assert store.get(failed.id) == failed
    assert store.get(competing.id) == competing
