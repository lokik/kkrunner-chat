from tests._helpers import selected_outputs
"""Execution outcome and file availability are independent persisted facts."""

from kkrunner.runs.records import RunRecord
from tests._helpers import named_outputs, ordinary_outputs
from tests._helpers import execution_configuration


from unittest.mock import AsyncMock, Mock

import pytest

from kkrunner.client import file_session as file_session_module

from ._helpers import save_snapshot

from kkrunner.execution import ExecutionStatus
from kkrunner import RunFileState
from kkrunner.files import FileAvailabilityState, FileEntry, FileManifest, FileMapping, OutputFiles
from kkrunner.runs import FailurePhase
from kkrunner import RunState, RunStore
from kkrunner.runs.manager import RunManager
from kkrunner.targets import LocalTarget, SshTarget


def _record(tmp_path, *, local=False):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        remote_directory=None if local else "/remote",
        target=LocalTarget() if local else SshTarget("cluster"),
        directory=tmp_path,
        files=FileManifest(
            outputs=named_outputs(stdout=FileEntry(local_path=str(tmp_path / "run.out"),
                             remote_path=None if local else "/remote/run.out",
                             availability_state="pending")),
            mapping=None if local else FileMapping(str(tmp_path), "/remote")),
        metadata={"test": {"task": "DOS"}},
        processing_required=False,
    ))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING)
    return (manager, record)


@pytest.mark.parametrize("state,code,phase", [
    (RunState.FINISHED, 0, None),
    (RunState.FAILED, 17, FailurePhase.EXECUTION),
    (RunState.CANCELLED, None, None),
])
def test_backend_outcome_and_transfer_availability_are_independent(tmp_path, state, code, phase):
    manager, record = _record(tmp_path)
    failed_files = record.files.with_outputs(record.files.outputs.publish_results({str(tmp_path / "run.out"): {"availability": ("failed", "SFTP connection lost")}}))
    record = save_snapshot(record, files=failed_files)
    saved = manager.collect_files(record.update_native(ExecutionStatus(state, return_code=code, failure_phase=phase, message="native outcome")))
    assert manager.store.get(record.id) == saved
    assert saved.state is state
    assert saved.failure_phase is phase
    assert saved.return_code == code
    assert saved.message == "native outcome"
    assert saved.file_state is RunFileState.FAILED
    assert saved.file_failure_phase is FailurePhase.DISCOVERY
    assert saved.file_message == "SFTP connection lost"
    assert saved.files.outputs.availability_state == FileAvailabilityState.FAILED
    assert saved.files.outputs.captured_at is None


def test_collect_files_rejects_run_with_unrelated_file_failure(tmp_path):
    manager, record = _record(tmp_path)
    bad = save_snapshot(
        record,
        state=RunState.FAILED,
        return_code=17,
        failure_phase=FailurePhase.EXECUTION,
        file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.FILES,
    )
    with pytest.raises(ValueError, match="Only failed downloads"):
        manager.collect_files(bad.id)

    # An invalid download retry must not attempt to recover or compete with
    # another calculation's legitimate reservation.
    competing = RunRecord.new(store=manager.store,
        directory=tmp_path, target=bad.execution.target,
        remote_directory=bad.execution.directory.remote, files=bad.files,
    )
    with manager.store.observation_lock(competing):
        reserved = manager.reserve(competing)
        with pytest.raises(ValueError, match="Only failed downloads"):
            manager.collect_files(bad.id)
        assert manager.store.get(reserved.id) == reserved
    assert manager.store.get(bad.id) == bad


@pytest.mark.parametrize("local", [False, True])
def test_retry_failed_download_keeps_available_members_and_native_outcome(tmp_path, monkeypatch, local):
    from kkrunner.files.availability import snapshot_result_files

    manager = RunManager(RunStore(tmp_path / "runs"))
    output, other = tmp_path / "stdout", tmp_path / "other"
    output.write_text("already available")
    other.write_text("partial")
    target = LocalTarget() if local else SshTarget("cluster")
    mapping = None if local else FileMapping(tmp_path, "/remote")
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, target=target, remote_directory=None if local else "/remote",
        files=FileManifest(
            outputs=named_outputs((FileEntry(
                str(other), None if local else "/remote/other",
                availability_state="failed", availability_message="interrupted transfer",
            ),), stdout=FileEntry(str(output), None if local else "/remote/stdout",
                                 availability_state="available")),
            mapping=mapping,
        ), processing_required=local,
    ))
    failed = save_snapshot(record, state=RunState.FINISHED, return_code=0,
        file_state=RunFileState.FAILED, file_failure_phase=FailurePhase.DOWNLOAD,
        file_message="interrupted transfer",
        files=record.files.with_outputs(selected_outputs(record.files.outputs)),
        execution=record.execution.submitted("existing-backend"),
    )

    def collect(target, manifest, status=None, **kwargs):
        resumed = manager.store.get(record.id)
        assert manifest == resumed.files
        assert resumed.state == RunState.FINISHED
        assert resumed.file_state == RunFileState.COLLECTING
        assert resumed.execution == failed.execution
        assert resumed.finished_at is None and resumed.file_failure_phase is None
        assert resumed.files.outputs.stdout.availability_state == "available"
        pending, = ordinary_outputs(resumed.files.outputs)
        assert pending.availability_state == "pending" and pending.availability_message is None
        assert output.read_text() == "already available" and other.read_text() == "partial"
        with pytest.raises(RuntimeError, match="live client"):
            manager.collect_files(resumed)
        other.write_text("retrieved")
        return snapshot_result_files(manifest.with_outputs(manifest.outputs.publish_results({
            str(other): {"availability": ("available", None)},
        }))), None

    monkeypatch.setattr(file_session_module, "collect_results", collect)
    complete = manager.collect_files(record.id)
    assert complete.state == RunState.FINISHED and complete.return_code == 0
    assert complete.execution == failed.execution
    assert complete.file_state == (RunFileState.READY if local else RunFileState.DONE)
    assert complete.files.outputs.first_failed_file is None
    assert complete.files.outputs.captured_at is not None
    assert set(complete.files.outputs.versions_by_path()) == {str(output), str(other)}
    assert all(version.is_current(path) for path, version in complete.files.outputs.versions_by_path().items())
    assert output.read_text() == "already available" and other.read_text() == "retrieved"


@pytest.mark.parametrize("state, code, phase", [
    (RunState.FINISHED, 0, None),
    (RunState.FAILED, 17, FailurePhase.EXECUTION),
    (RunState.CANCELLED, None, None),
])
@pytest.mark.parametrize("route", ["refresh", "update", "sync_failure"])
def test_collection_captures_diagnostics_without_changing_native_outcome(tmp_path, monkeypatch, state, code, phase, route):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.files import availability

    sync_failure = route == "sync_failure"
    processing = route != "refresh"
    manager = RunManager(RunStore(tmp_path / "runs"))
    client = execution_configuration(SupervisedBackend)
    path = tmp_path / "run.out"
    path.write_text("diagnostic")
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, backend=client.backend, processing_required=processing,
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(local_path=str(path), availability_state="pending"),), stdout_index=0))))
    record = save_snapshot(record, state=RunState.RUNNING,
                           execution=record.execution.submitted("native-job"))
    status = ExecutionStatus(state, return_code=code, failure_phase=phase, message="native outcome")
    monkeypatch.setattr(SupervisedBackend, "acknowledge", staticmethod(lambda token: True))
    monkeypatch.setattr(SupervisedBackend, "acknowledge_submission", staticmethod(lambda token: True))
    if route == "refresh":
        monkeypatch.setattr(SupervisedBackend, "status", staticmethod(lambda tokens: [{
            "state": state.value, "return_code": code,
            "failure_phase": None if phase is None else phase.value, "error": "native outcome",
        } for _ in tokens]))
        (saved,) = manager.refresh((record,))
    else:
        pending = record.update_native(status)
        assert pending.file_state == RunFileState.DISCOVERING
        assert pending.files.outputs.captured_at is None
        assert pending in manager.store.runs(active=True)
        monkeypatch.setattr(SupervisedBackend, "status", staticmethod(lambda *_: pytest.fail("No new native observation")))
        if sync_failure:
            def fail_sync(path, fingerprint):
                raise OSError("cannot synchronize diagnostic")
            monkeypatch.setattr(availability, "sync_file_data", fail_sync)
            saved = manager.collect_files(pending)
        else:
            saved, = manager.refresh((pending,))
    assert saved.state is state
    assert saved.return_code == code
    assert saved.failure_phase is phase
    assert saved.message == "native outcome"
    assert saved.files.outputs.stdout.availability_state == "available"
    assert path.read_text() == "diagnostic"
    if sync_failure:
        assert saved.file_state == RunFileState.FAILED
        assert saved.file_failure_phase == FailurePhase.FILES
        assert "cannot synchronize diagnostic" in saved.file_message
        assert saved.files.outputs.captured_at is None
    else:
        expected = RunFileState.READY if processing and state != RunState.CANCELLED else RunFileState.DONE
        assert saved.file_state == expected
        assert saved.files.outputs.captured_at is not None
        (name, version), = saved.files.outputs.versions_by_path().items()
        assert version.is_current(name)
    assert (saved.finished_at is not None) == saved.file_state.is_terminal
    assert saved in manager.store.runs(active=not saved.file_state.is_terminal)
    assert manager.store.get(record.id) == saved


@pytest.mark.parametrize("operation", ("update", "refresh"))
def test_failed_launch_is_terminal_without_result_collection(tmp_path, monkeypatch, operation):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.targets import SshTarget
    from kkrunner.execution import ExecutionStatus

    manager = RunManager(RunStore(tmp_path / "runs"))
    client = execution_configuration(SupervisedBackend, target=SshTarget("cluster"))
    output = tmp_path / "stale.out"
    output.write_text("old output")
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, remote_directory="/remote",
        target=client.target, backend=client.backend,
        files=FileManifest(outputs=named_outputs(stdout=FileEntry(str(output), "/remote/stale.out", availability_state="pending")),
                           mapping=FileMapping(tmp_path, "/remote")),
    ))
    record = save_snapshot(record, state=RunState.RUNNING,
                                execution=record.execution.submitted("launch-failed"))
    status = ExecutionStatus(RunState.FAILED, return_code=127, failure_phase=FailurePhase.LAUNCH,
                       message="Executable not found")
    def call(target, operation, identity):
        if operation.method == "status":
            assert identity == ["launch-failed"]
            return [{"state": "failed", "return_code": 127, "failure_phase": "launch",
                     "error": "Executable not found"}]
        assert operation.method == "acknowledge" and identity == "launch-failed"
        return True

    monkeypatch.setattr(SshTarget, "call", call)
    monkeypatch.setattr(file_session_module, "discover_results",
                        lambda *args: pytest.fail("No execution files to discover"))
    monkeypatch.setattr(file_session_module, "collect_results",
                        lambda *args: pytest.fail("No execution files to retrieve"))
    saved = manager.collect_files(record.update_native(status)) if operation == "update" else manager.refresh((record,), retrieve_ended=True)[0]
    assert saved.state == RunState.FAILED
    assert saved.failure_phase == FailurePhase.LAUNCH
    assert saved.files.outputs.stdout.availability_state == "skipped"
    assert saved.files.outputs.captured_at is None
    assert not saved.files.outputs.versions_by_path()
    assert output.read_text() == "old output"
    output.unlink()
    from kkrunner.runs import files as run_files
    monkeypatch.setattr(run_files, "plan_result_downloads",
                        lambda *args: pytest.fail("No failed-launch output to restore"))
    assert manager.retrieve_result_files(saved) == saved


@pytest.mark.parametrize("mode, expected_phase", [
    ("local", FailurePhase.DISCOVERY),
    ("shared", FailurePhase.DISCOVERY),
    ("ssh", FailurePhase.DISCOVERY),
])
def test_completion_failure_phase_follows_file_transfer_capability(tmp_path, mode, expected_phase):
    from kkrunner.files.manifest import FileMapping

    manager = RunManager(RunStore(tmp_path / "runs"))
    target = LocalTarget() if mode == "local" else SshTarget("cluster")
    mapping = None if mode == "local" else FileMapping(
        str(tmp_path), "/work", shared_filesystem=mode == "shared",
    )
    files = FileManifest(
        outputs=OutputFiles(declarations=(FileEntry(str(tmp_path / "stdout"), availability_state="failed",
                         availability_message="output unavailable"),), stdout_index=0),
        mapping=mapping)
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, remote_directory=None if mode == "local" else "/work",
        target=target, files=files,
    ))
    saved = manager.collect_files(record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)))
    assert saved.state == RunState.FINISHED
    assert saved.file_state == RunFileState.FAILED
    assert saved.file_failure_phase == expected_phase
    assert saved.file_message == "output unavailable"
