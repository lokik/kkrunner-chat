"""Execution outcome and file availability are independent persisted facts."""

from kkrunner.runs.records import RunRecord
from tests._helpers import named_outputs
from tests._helpers import execution_configuration


import pytest

from kkrunner.client import file_session as file_session_module

from ._helpers import save_snapshot

from kkrunner.execution import ExecutionStatus
from kkrunner import RunFileState
from kkrunner.files import FileEntry, FileManifest, FileMapping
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


@pytest.mark.parametrize("state, code, phase, route", [
    (RunState.FINISHED, 0, None, "refresh"),
    (RunState.FAILED, 17, FailurePhase.EXECUTION, "update"),
    (RunState.CANCELLED, None, None, "update"),
    (RunState.FAILED, 17, FailurePhase.EXECUTION, "sync_failure"),
    (RunState.FINISHED, 0, None, "deferred_remote"),
    (RunState.CANCELLED, None, None, "declared_failure_local"),
    (RunState.FAILED, 17, FailurePhase.EXECUTION, "declared_failure_shared"),
    (RunState.FINISHED, 0, None, "declared_failure_remote"),
    (RunState.FAILED, 127, FailurePhase.LAUNCH, "refresh"),
    (RunState.FAILED, 127, FailurePhase.SUBMISSION, "deferred_remote"),
])
def test_collection_captures_diagnostics_without_changing_native_outcome(tmp_path, monkeypatch, state, code, phase, route):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.files import availability
    from kkrunner.backends.support.messages import status_reply

    no_producer = phase in (FailurePhase.LAUNCH, FailurePhase.SUBMISSION)
    declaration_failed = route.startswith("declared_failure")
    shared = route == "declared_failure_shared"
    remote = route in ("deferred_remote", "declared_failure_remote", "declared_failure_shared")
    processing = route != "refresh" and not declaration_failed
    sync_failure = route == "sync_failure" and not no_producer
    manager = RunManager(RunStore(tmp_path / "runs"))
    client = execution_configuration(SupervisedBackend, target=SshTarget("cluster") if remote else None)
    path = tmp_path / "run.out"
    path.write_text("diagnostic")
    files = FileManifest(outputs=named_outputs(stdout=FileEntry(
        path, "/remote/run.out" if remote else None, availability_state="pending")),
        mapping=FileMapping(tmp_path, "/remote", shared_filesystem=shared) if remote else None)
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path,
        target=client.target, backend=client.backend, remote_directory="/remote" if remote else None,
        processing_required=processing, files=files))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                           execution=record.execution.submitted("native-job"))
    if declaration_failed:
        files = files.with_outputs(files.outputs.publish_results({
            str(path): {"availability": ("failed", "file observation failed")},
        }))
        record = save_snapshot(record, files=files)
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
    if no_producer or route == "deferred_remote":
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
    elif declaration_failed:
        assert saved.file_state is RunFileState.FAILED
        assert saved.file_failure_phase is FailurePhase.DISCOVERY
        assert saved.file_message == "file observation failed"
        assert saved.files.outputs.stdout.availability_state == "failed"
        assert saved.files.outputs.captured_at is None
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

