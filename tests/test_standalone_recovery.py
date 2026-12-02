"""Behavioral contracts introduced by the extraction, without application imports."""

from kkrunner.runs.records import RunRecord
from tests._helpers import named_outputs, ordinary_outputs
from tests._helpers import execution_configuration, configured_run


from ._helpers import save_snapshot

from tests._helpers import capture_output_fixture
from kkrunner import RunFileState

from kkrunner.files import FileMapping, OutputFiles
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread

from unittest.mock import AsyncMock, Mock

import pytest

from kkrunner import ExecutionOutcome, ExecutionSpec, RunState, RunStore
from kkrunner.files import FileEntry, FileManifest
from kkrunner.backends import SupervisedBackend
from kkrunner.runs.manager import RunManager
from kkrunner.runs.processing import ProcessingPending


def pending(manager, directory):
    output = directory / "stdout.txt"
    output.write_text("answer")
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=directory,
        processing_required=True,
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(local_path=str(output)),), stdout_index=0)),
        metadata={"example": {"label": "answer", "tags": ["one"]}},
    ))
    return save_snapshot(
        record,
        state=RunState.FINISHED,
        file_state=RunFileState.POSTPROCESSING,
        return_code=0,
        execution=record.execution.submitted("test-backend"),
        files=capture_output_fixture(record.files),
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

    old = replace(stale, state=RunState.RUNNING, return_code=None)
    if fails:
        with pytest.raises(ValueError, match="parser failed"):
            manager.retry_postprocessing(old, process)
    else:
        assert manager.retry_postprocessing(old, process) == "answer"
    completed = manager.store.get(stale.id)
    assert completed.state == RunState.FINISHED
    assert completed.file_state == (RunFileState.FAILED if fails else RunFileState.POSTPROCESSED)

    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", lambda _: pytest.fail("Postprocessing is not backend state"))
    assert manager.refresh((stale,)) == (completed,)
    if not fails:
        with pytest.raises(ValueError, match="Only ready, failed or interrupted postprocessing"):
            manager.retry_postprocessing(stale, lambda _: pytest.fail("Already processed"))
        assert manager.store.get(stale.id) == completed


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


@pytest.mark.parametrize("when, change", [("before", "overwrite"), ("before", "remove"),
                                          ("during", "overwrite"), ("during", "remove")])
def test_modified_artifacts_are_not_reprocessed(tmp_path, when, change):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = pending(manager, tmp_path)
    path = Path(record.files.outputs.stdout.local_path)

    def modify():
        if change == "remove":
            path.unlink()
        else:
            path.write_text("different")

    def parse(outcome):
        assert when == "during"
        assert outcome.output_file == str(path)
        modify()
        return 42

    if when == "before":
        modify()
    error, message = ((ValueError, "unchanged captured artifacts") if when == "before" else
                      (RuntimeError, "changed during postprocessing"))
    with pytest.raises(error, match=message):
        manager.retry_postprocessing(record.id, parse)
    saved = manager.store.get(record.id)
    assert saved.state == RunState.FINISHED
    assert saved.file_state == (RunFileState.POSTPROCESSING if when == "before" else RunFileState.FAILED)


def test_required_processing_can_be_supplied_after_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    manager = RunManager(RunStore(tmp_path / "runs"))
    run = configured_run(execution_configuration(SupervisedBackend), 
        ExecutionSpec.from_declarations(
            [sys.executable, "-c", "print(42)"],directory=tmp_path, output_file=tmp_path / "stdout.txt"), tracked=manager,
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
    run = configured_run(execution_configuration(SupervisedBackend), 
        ExecutionSpec.from_declarations(
            [sys.executable, "-c", "import time; time.sleep(.4); print(42)"],directory=tmp_path, output_file=tmp_path / "stdout.txt"), tracked=manager,
    )
    run.submit()
    identity = run.backend_id
    run.stop_observation()
    run.wait()
    assert manager.store.get(run.id).state == RunState.UNKNOWN
    other = RunManager(RunStore(manager.store.directory))

    def unexpected_status(*args, **kwargs):
        pytest.fail("Reattachment and successful follow do not require a separate status query")

    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", unexpected_status)
    attached = other.attach(run.id)
    assert attached.state == RunState.UNKNOWN
    assert attached.wait().return_code == 0
    assert attached.backend_id == identity
    assert other.store.get(run.id).state == RunState.FINISHED


def test_failed_download_can_resume_without_job(tmp_path, monkeypatch):
    from kkrunner.runs import FailurePhase
    from kkrunner.backends import SupervisedBackend
    from kkrunner.targets import SshTarget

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
        files = tuple(files)
        if fail_download and any(str(source).endswith("answer.txt") for source, _, _ in files):
            raise OSError("interrupted download")
        return original_get_files(target, files, *args, **kwargs)

    monkeypatch.setattr(file_transport, "get_files", get_files)
    executor = execution_configuration(SupervisedBackend, target=transport)
    manager = RunManager(RunStore(tmp_path / "runs"))
    run = configured_run(executor, 
        ExecutionSpec.from_declarations(
            [sys.executable, "-c", "from pathlib import Path; Path('answer.txt').write_text('42'); print('done')"],
            directory=local,
            output_file=local / "stdout",
            output_files=(local / "answer.txt",),
            mapping=FileMapping(local_root=local, remote_root=remote),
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

    from kkrunner import Run
    monkeypatch.setattr(Run, "__init__", unexpected_job)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", unexpected_job)
    completed = manager.collect_files(failed)
    assert completed.return_code == 0
    assert completed.file_state == RunFileState.DONE
    assert manager.store.get(run.id).state == RunState.FINISHED
    assert (local / "answer.txt").read_text() == "42"


@pytest.mark.parametrize("processing", [False, True])
def test_failed_file_retry_does_not_change_history_on_conflict(tmp_path, monkeypatch, processing):
    from kkrunner import MemoryRunStore
    from kkrunner.execution import FailurePhase, ExecutionStatus
    from kkrunner.runs import DuplicateSubmissionError

    store = MemoryRunStore()
    manager = RunManager(store)
    output = tmp_path / "answer"
    output.write_text("answer")
    manifest = FileManifest(outputs=named_outputs(stdout=FileEntry(
        local_path=str(output), availability_state="available" if processing else "failed",
    )))
    if processing:
        manifest = capture_output_fixture(manifest)
    record = store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, files=manifest, processing_required=processing,
    ))
    ended = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    failed = ended.update_files(file_state=RunFileState.FAILED,
                                file_failure_phase=(FailurePhase.POSTPROCESSING if processing
                                                    else FailurePhase.DOWNLOAD),
                                file_message="interrupted")
    writer = RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest(outputs=named_outputs(stdout=FileEntry(str(output)))))
    competing = manager.reserve(writer)
    monkeypatch.setattr(manager, "refresh", lambda *_: pytest.fail("Retry must not refresh conflicts"))
    with pytest.raises(DuplicateSubmissionError) as error:
        if processing:
            manager.retry_postprocessing(failed, lambda _: pytest.fail("unexpected processor"))
        else:
            manager.collect_files(failed)
    assert error.value.conflicts == (competing,)
    assert store.get(failed.id) == failed
    assert store.get(competing.id) == competing
