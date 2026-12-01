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


def _record(tmp_path, *, local=False, shared=False):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        remote_directory=None if local else "/remote",
        target=LocalTarget() if local else SshTarget("cluster"),
        directory=tmp_path,
        files=FileManifest(
            outputs=named_outputs(stdout=FileEntry(local_path=str(tmp_path / "run.out"),
                             remote_path=None if local else "/remote/run.out",
                             availability_state="pending")),
            mapping=None if local else FileMapping(str(tmp_path), "/remote", shared_filesystem=shared)),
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
@pytest.mark.parametrize("mode", ["local", "shared", "ssh"])
def test_backend_outcome_and_transfer_availability_are_independent(tmp_path, state, code, phase, mode):
    manager, record = _record(tmp_path, local=mode == "local", shared=mode == "shared")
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
@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("refined", [False, True])
def test_retry_failed_download_preserves_members_native_facts_and_receipt(tmp_path, monkeypatch, local, memory, refined):
    from kkrunner import MemoryRunStore
    from kkrunner.backends import SupervisedBackend
    from kkrunner.files.availability import snapshot_result_files

    manager = RunManager(MemoryRunStore() if memory else RunStore(tmp_path / "runs"))
    output, other = tmp_path / "stdout", tmp_path / "other"
    output.write_text("already available")
    other.write_text("partial")
    target = LocalTarget() if local else SshTarget("cluster")
    mapping = None if local else FileMapping(tmp_path, "/remote")
    client = execution_configuration(SupervisedBackend, target=target)
    files = FileManifest(outputs=named_outputs((FileEntry(
        other, None if local else "/remote/other",
        availability_state="failed", availability_message="interrupted transfer"),),
        stdout=FileEntry(output, None if local else "/remote/stdout", availability_state="available"),
        concrete=True), mapping=mapping)
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path,
        target=target, backend=client.backend, remote_directory=None if local else "/remote",
        files=files, processing_required=local))
    failed = save_snapshot(record, state=RunState.FINISHED, return_code=None if refined else 0,
        file_state=RunFileState.FAILED, file_failure_phase=FailurePhase.DOWNLOAD,
        file_message="interrupted transfer", execution=record.execution.submitted("existing-backend"))
    acknowledgements = []

    def call(target, operation, identity):
        assert operation.method == "acknowledge" and identity == "existing-backend"
        saved = manager.store.get(record.id)
        assert saved.files.outputs.captured_at is not None
        acknowledgements.append(identity)
        return True

    monkeypatch.setattr(type(target), "call", call)
    assert manager.reconcile_acknowledgements(failed) is False
    if refined:
        # Another observer resolves the exit code while retry starts.
        reserve = manager._reactivate_file_reservation
        def refine(candidate, *args, **kwargs):
            failed.update_native(ExecutionStatus(RunState.FAILED, return_code=7))
            return reserve(candidate, *args, **kwargs)
        monkeypatch.setattr(manager, "_reactivate_file_reservation", refine)

    def collect(target, manifest, **kwargs):
        resumed = manager.store.get(record.id)
        assert manifest == resumed.files
        assert resumed.file_state == RunFileState.COLLECTING
        assert resumed.execution == failed.execution
        assert resumed.finished_at is None and resumed.file_failure_phase is None
        assert resumed.files.outputs.stdout.availability_state == "available"
        pending, = ordinary_outputs(resumed.files.outputs)
        assert pending.availability_state == "pending" and pending.availability_message is None
        assert output.read_text() == "already available" and other.read_text() == "partial"
        assert not acknowledgements
        with pytest.raises(RuntimeError, match="live client"):
            manager.collect_files(resumed)
        other.write_text("retrieved")
        return snapshot_result_files(manifest.with_outputs(manifest.outputs.publish_results({
            str(other): {"availability": ("available", None)},
        }))), None

    monkeypatch.setattr(file_session_module, "collect_results", collect)
    complete = manager.collect_files(failed.id)
    assert (complete.state, complete.return_code) == (
        (RunState.FAILED, 7) if refined else (RunState.FINISHED, 0))
    assert complete.execution == failed.execution
    assert complete.file_state == (RunFileState.READY if local else RunFileState.DONE)
    assert complete.files.outputs.first_failed_file is None
    assert complete.files.outputs.captured_at is not None
    assert set(complete.files.outputs.versions_by_path()) == {str(output), str(other)}
    assert all(version.is_current(path) for path, version in complete.files.outputs.versions_by_path().items())
    assert output.read_text() == "already available" and other.read_text() == "retrieved"
    assert acknowledgements == ["existing-backend"]
    assert manager.store.get(record.id) == complete


@pytest.mark.parametrize("state, code, phase", [
    (RunState.FINISHED, 0, None),
    (RunState.FAILED, 17, FailurePhase.EXECUTION),
    (RunState.CANCELLED, None, None),
    (RunState.FAILED, 127, FailurePhase.LAUNCH),
    (RunState.FAILED, 127, FailurePhase.SUBMISSION),
])
@pytest.mark.parametrize("route", ["refresh", "update", "sync_failure", "deferred_remote"])
def test_collection_captures_diagnostics_without_changing_native_outcome(tmp_path, monkeypatch, state, code, phase, route):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.files import availability
    from kkrunner.backends.support.messages import status_reply

    no_producer = phase in (FailurePhase.LAUNCH, FailurePhase.SUBMISSION)
    remote = route == "deferred_remote"
    processing = route != "refresh"
    sync_failure = route == "sync_failure" and not no_producer
    manager = RunManager(RunStore(tmp_path / "runs"))
    client = execution_configuration(SupervisedBackend, target=SshTarget("cluster") if remote else None)
    path = tmp_path / "run.out"
    path.write_text("diagnostic")
    files = FileManifest(outputs=named_outputs(stdout=FileEntry(
        path, "/remote/run.out" if remote else None, availability_state="pending")),
        mapping=FileMapping(tmp_path, "/remote") if remote else None)
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path,
        target=client.target, backend=client.backend, remote_directory="/remote" if remote else None,
        processing_required=processing, files=files))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                           execution=record.execution.submitted("native-job"))
    status = ExecutionStatus(state, return_code=code, failure_phase=phase, message="native outcome")
    calls = []

    def call(target, operation, identity):
        calls.append(operation.method)
        if operation.method == "status":
            assert route in ("refresh", "deferred_remote") and identity == ["native-job"]
            return [status_reply(state, code, failure_phase=phase, error="native outcome")]
        assert operation.method == "acknowledge" and identity == "native-job"
        return True

    monkeypatch.setattr(type(client.target), "call", call)
    if no_producer or remote:
        def unexpected(*args, **kwargs):
            pytest.fail("No file collection for a rejected or deferred execution")
        monkeypatch.setattr(file_session_module, "validate_collection", unexpected)
    if sync_failure:
        def fail_sync(path, fingerprint):
            raise OSError("cannot synchronize diagnostic")
        monkeypatch.setattr(availability, "sync_file_data", fail_sync)

    if route in ("refresh", "deferred_remote"):
        saved, = manager.refresh((record,))
        assert calls[0] == "status"
    else:
        pending = record.update_native(status)
        assert pending.file_state == RunFileState.DISCOVERING
        assert pending.files.outputs.captured_at is None
        saved = manager.collect_files(pending)
        assert "status" not in calls
    assert (saved.state, saved.return_code, saved.failure_phase, saved.message) == (
        state, code, phase, "native outcome")
    assert path.read_text() == "diagnostic"
    if no_producer:
        assert saved.file_state == RunFileState.DONE
        assert saved.files.outputs.stdout.availability_state == "skipped"
        assert saved.files.outputs.captured_at is None
        assert not saved.files.outputs.versions_by_path()
        path.unlink()
        assert manager.retrieve_result_files(saved) == saved
    elif remote:
        assert saved.file_state == RunFileState.DISCOVERING
        assert saved.files.outputs.captured_at is None
        assert "acknowledge" not in calls
    elif sync_failure:
        assert saved.file_state == RunFileState.FAILED
        assert saved.file_failure_phase == FailurePhase.FILES
        assert "cannot synchronize diagnostic" in saved.file_message
        assert saved.files.outputs.captured_at is None
    else:
        assert saved.file_state == (RunFileState.READY if processing and state != RunState.CANCELLED else RunFileState.DONE)
        assert saved.files.outputs.stdout.availability_state == "available"
        assert saved.files.outputs.captured_at is not None
        (name, version), = saved.files.outputs.versions_by_path().items()
        assert version.is_current(name)
    assert (saved.finished_at is not None) == saved.file_state.is_terminal
    assert saved in manager.store.runs(active=not saved.file_state.is_terminal)
    assert manager.store.get(record.id) == saved
