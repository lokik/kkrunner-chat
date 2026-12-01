from kkrunner.runs import observation as run_observation
from tests._helpers import named_outputs
from kkrunner.files import FileManifest, FileMapping
from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from kkrunner.files import OutputFiles
from dataclasses import replace

import pytest
from ._helpers import input_versions
from ._helpers import save_snapshot

from kkrunner.execution import ExecutionStatus
from kkrunner import RunFileState
from kkrunner.targets import LocalTarget
from kkrunner import RunState, RunStore
from kkrunner.runs.manager import RunManager


def _record(manager, tmp_path):
    return manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, target=LocalTarget(), metadata={"test": {"task": "DOS"}}, processing_required=True
    ))


def test_stale_observation_cannot_regress_newer_lifecycle_state(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    original = _record(manager, tmp_path)
    submitting = save_snapshot(original, state=RunState.SUBMITTING)
    running = submitting.update_native(ExecutionStatus(RunState.RUNNING), backend_id="123")
    merged = submitting.update_native(ExecutionStatus(RunState.QUEUED))
    assert merged.state == RunState.RUNNING
    assert merged.execution.backend_id == "123"
    assert manager.store.get(original.id) == merged
    assert running.execution.backend_id == "123"


def test_none_does_not_erase_known_completion_metadata(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    original = _record(manager, tmp_path)
    stale = save_snapshot(original, state=RunState.RUNNING)
    finished = stale.update_native(ExecutionStatus(RunState.FINISHED, return_code=0, message="complete"))
    merged = stale.update_native(ExecutionStatus(RunState.RUNNING))
    assert merged.state == RunState.FINISHED
    assert merged.return_code == 0
    assert merged.message == "complete"
    assert manager.store.get(original.id) == merged
    assert finished.state == RunState.FINISHED


def test_late_conflicting_final_state_does_not_replace_known_final_outcome(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    original = _record(manager, tmp_path)
    running = save_snapshot(original, state=RunState.RUNNING)
    running.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    merged = running.update_native(ExecutionStatus(RunState.FAILED, return_code=1))
    assert merged.state == RunState.FINISHED
    assert merged.return_code == 0


@pytest.mark.parametrize("initial, observed, expected", [
    (RunState.FINISHED, RunState.FAILED, RunState.FAILED),
    (RunState.CANCELLED, RunState.FAILED, RunState.CANCELLED),
    (RunState.FINISHED, RunState.CANCELLED, RunState.CANCELLED),
])
def test_late_exit_code_refines_native_outcome(tmp_path, initial, observed, expected):
    manager = RunManager(RunStore(tmp_path / "runs"))
    running = save_snapshot(_record(manager, tmp_path), state=RunState.RUNNING)
    ended = running.update_native(ExecutionStatus(initial))
    assert ended.return_code is None

    refined = running.update_native(ExecutionStatus(observed, return_code=1))
    assert (refined.state, refined.return_code) == (expected, 1)
    assert manager.store.get(running.id) == refined
    assert running.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)) == refined


@pytest.mark.parametrize("memory", [False, True])
def test_owned_collection_preserves_materialized_inputs_and_native_facts(tmp_path, memory):
    from kkrunner import MemoryRunStore
    from kkrunner.files import FileEntry, FileManifest, FileVersion
    from kkrunner.files.availability import capture_result_files

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    peer = RunManager(store)
    source = tmp_path / "input"
    source.write_text("submitted input")
    baseline = FileVersion.capture(source)
    output = tmp_path / "out"
    output.write_text("result")
    manifest = FileManifest(
        input_path=source, inputs_materialized=True, inputs=(FileEntry(source, version=baseline),),
        outputs=OutputFiles((FileEntry(output),)),
    )
    record = store.save(RunRecord.new(store=manager.store, directory=tmp_path, files=manifest))
    record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DISCOVERING)

    with store.observation_lock(record):
        owned = store.get(record.id)
        source.write_text("new input")
        captured = capture_result_files(owned.files)
        # Another client can refine native facts but cannot collect files.
        native = owned.update_native(ExecutionStatus(RunState.FINISHED, return_code=7))
        assert native.return_code == 7
        published = owned.update_files(files=captured, file_state=RunFileState.DONE)
        assert published.return_code == 7
        assert published.files == captured
        assert input_versions(published.files)[0].fingerprint == baseline.fingerprint
        assert input_versions(published.files)[0].digest == baseline.digest
    assert store.get(record.id).files.inputs[0].version.fingerprint == baseline.fingerprint


def test_late_uncaptured_manifest_cannot_destroy_historical_snapshot(tmp_path):
    from kkrunner.files import FileEntry, FileManifest

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "out"
    output.write_bytes(b"historical contents")
    original = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles((FileEntry(local_path=str(output)),), stdout_index=0)),
        metadata={"test": {"task": "DOS"}},
        processing_required=True,
    ))
    running = save_snapshot(original, state=RunState.RUNNING)
    completed = manager.collect_files(running.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)))
    assert completed.files.outputs.captured_at is not None
    assert len(completed.files.outputs.versions_by_path()) == 1
    late = running.update_native(ExecutionStatus(RunState.RUNNING))
    assert late.files == completed.files
    assert late.files.outputs.versions_by_path() == completed.files.outputs.versions_by_path()
    assert manager.store.get(running.id).files == completed.files


def test_late_progress_cannot_publish_exit_code_before_completion(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    running = save_snapshot(_record(manager, tmp_path), state=RunState.RUNNING)
    finished = running.update_native(ExecutionStatus(RunState.FINISHED))
    assert finished.return_code is None

    progress = running.update_native(ExecutionStatus(RunState.FINISHED))
    assert progress.file_state == RunFileState.DISCOVERING
    assert progress.state == finished.state
    assert progress.return_code is None

    completed = running.update_native(ExecutionStatus(RunState.FAILED, return_code=7))
    assert completed.state == RunState.FAILED
    assert completed.return_code == 7


def test_record_decodes_native_and_file_failure_phases_at_history_boundary(tmp_path):
    from kkrunner.execution import FailurePhase

    manager = RunManager(RunStore(tmp_path / "runs"))
    original = _record(manager, tmp_path)
    waiting = save_snapshot(original, state=RunState.RUNNING,
                                 file_state=RunFileState.WAITING)
    failed = waiting.update_native(ExecutionStatus(RunState.FAILED, failure_phase="execution"))
    assert failed.failure_phase is FailurePhase.EXECUTION
    with pytest.raises(TypeError, match="typed failure phases"):
        save_snapshot(failed, file_state=RunFileState.FAILED,
                      file_failure_phase="download")
    assert manager.store.get(failed.id) == failed

    files_failed = save_snapshot(failed, file_state=RunFileState.FAILED,
                                 file_failure_phase=FailurePhase.DOWNLOAD)
    restored = manager.store.get(files_failed.id)
    assert restored.file_failure_phase is FailurePhase.DOWNLOAD
    assert restored.failure_phase is FailurePhase.EXECUTION
    assert restored.state is RunState.FAILED
    assert restored.file_state is RunFileState.FAILED


def test_file_failure_preserves_recorded_execution_facts(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    original = _record(manager, tmp_path)
    waiting = save_snapshot(
        original, state=RunState.RUNNING, file_state=RunFileState.WAITING,
        execution=original.execution.submitted("native"),
    )
    collecting = save_snapshot(
        waiting, state=RunState.FINISHED, return_code=0,
        message="complete", file_state=RunFileState.DISCOVERING,
    )
    with manager.store.observation_lock(collecting):
        failed = collecting.update_files(file_state=RunFileState.FAILED,
                                         file_message="download failed")
    assert failed.file_state == RunFileState.FAILED
    assert failed.state == collecting.state == RunState.FINISHED
    assert failed.return_code == collecting.return_code == 0
    assert failed.message == collecting.message == "complete"
    assert failed.failure_phase == collecting.failure_phase is None
    assert failed.file_message == "download failed"


@pytest.mark.parametrize("repeat_identity", [False, True])
def test_stale_status_cannot_replace_reserved_working_directory(tmp_path, repeat_identity):
    from dataclasses import replace
    from kkrunner.runs import WorkingDirectory
    from kkrunner.execution import ExecutionStatus
    from kkrunner.targets import SshTarget

    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, target=SshTarget("cluster"),
                                remote_directory="/home/user/work",
                                files=FileManifest(mapping=FileMapping(tmp_path, "/home/user/work"))))
    stale = save_snapshot(record, state=RunState.SUBMITTING,
                               execution=record.execution.submitted("native"))
    recovered = save_snapshot(stale, state=RunState.RUNNING)
    stale = replace(stale, execution=replace(stale.execution,
        directory=WorkingDirectory(str(tmp_path), "~/work")))
    status = ExecutionStatus(RunState.RUNNING)
    if repeat_identity:
        result = stale.update_native(status, backend_id="native")
    else:
        result = stale.update_native(status)
    assert result.execution == recovered.execution


def test_submission_acceptance_binds_identity_without_replacing_configuration(tmp_path):
    from kkrunner.execution import ExecutionStatus
    from kkrunner.targets import SshTarget

    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, target=SshTarget("cluster"), remote_directory="/remote/work",
        files=FileManifest(mapping=FileMapping(tmp_path, "/remote/work")),
    ))
    submitting = save_snapshot(record, state=RunState.SUBMITTING)
    status = ExecutionStatus(RunState.RUNNING)
    running = submitting.update_native(status, backend_id="native")
    assert running.execution == submitting.execution.submitted("native")
    assert running.execution.submitted("native") is running.execution
    for invalid in ("different", "", None):
        with pytest.raises(ValueError, match="assigned backend identity"):
            running.execution.submitted(invalid)
    numeric = submitting.execution.submitted(42)
    assert numeric.backend_id == "42"
    assert numeric.submitted(42) is numeric
    assert running.update_native(status) == running
    with pytest.raises(ValueError, match="assigned backend identity"):
        running.update_native(status, backend_id="different")
    with pytest.raises(ValueError, match="assigned backend identity"):
        submitting.update_native(status, backend_id="different")
    assert manager.store.get(running.id) == running


def test_stale_publication_error_cannot_fail_confirmed_collection(tmp_path):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.execution import ExecutionStatus

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = str(tmp_path / "out")
    stale = save_snapshot(manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path,
        files=FileManifest(outputs=OutputFiles((FileEntry(output),), stdout_index=0)))), state=RunState.RUNNING,
        file_state=RunFileState.WAITING)
    current = stale.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    assert stale.update_native(ExecutionStatus(RunState.FINISHED, return_code=0, file_error="old reply")) == current


def test_completion_uses_confirmed_success_to_require_outputs(tmp_path):
    from kkrunner.files import FileEntry, FileManifest
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest(
        outputs=OutputFiles((FileEntry(str(tmp_path / "missing")),)),
    )))
    collecting = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                                    file_state=RunFileState.DISCOVERING)
    saved = manager.collect_files(collecting.update_native(ExecutionStatus(RunState.FAILED, return_code=7)))
    assert saved.state == RunState.FINISHED
    assert saved.return_code == 0
    assert saved.file_state == RunFileState.FAILED
    assert saved.files.outputs.captured_at is None


def test_late_completion_refines_native_outcome_without_reopening_files(tmp_path, monkeypatch):
    import pytest
    manager = RunManager(RunStore(tmp_path / "runs"))
    waiting = save_snapshot(_record(manager, tmp_path), state=RunState.RUNNING,
                                 file_state=RunFileState.WAITING)
    with manager.store.observation_lock(waiting):
        released = waiting.update_files(file_state=RunFileState.FAILED,
                                        file_message="collection failed")
    monkeypatch.setattr(run_observation, "finish_observed_files", lambda *a, **k: pytest.fail("capture after release"))
    ended = waiting.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    assert manager.refresh((ended,)) == (ended,)
    assert ended.state == RunState.FINISHED
    assert ended.return_code == 0
    assert ended.file_state == released.file_state == RunFileState.FAILED
    assert ended.file_message == released.file_message
    assert ended.finished_at == released.finished_at


def test_public_file_changes_cannot_bypass_live_owner(tmp_path):
    import pytest
    from kkrunner import MemoryRunStore
    from kkrunner.execution import ExecutionStatus

    for store in (MemoryRunStore(), RunStore(tmp_path / "runs")):
        owner = RunManager(store)
        peer = RunManager(store)
        record = reserve_submitting(owner, RunRecord.new(store=owner.store, directory=tmp_path))
        with store.observation_lock(record):
            with pytest.raises(RuntimeError, match="live client"):
                peer.forget(record, force=True)
            ended = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
            assert ended.state == RunState.FINISHED
            assert ended.file_state == RunFileState.DISCOVERING
            assert ended.is_active
            assert ended.files == record.files
            assert ended.finished_at is None
        assert peer.collect_files(ended).file_state == RunFileState.DONE


def test_historical_retrieval_cannot_change_active_collection(tmp_path):
    import pytest
    from kkrunner.files import FileEntry, FileManifest
    manager = RunManager(RunStore(tmp_path / "runs"))
    path = tmp_path / "out"
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest(outputs=named_outputs(stdout=FileEntry(path)))))
    record = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                                file_state=RunFileState.DISCOVERING)
    with pytest.raises(RuntimeError, match="not finished"):
        manager.retrieve_result_files(record)
    assert manager.store.get(record.id) == record


def test_released_reservation_does_not_allow_historical_retrieval_of_running_job(tmp_path):
    import pytest
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = save_snapshot(_record(manager, tmp_path), state=RunState.RUNNING,
                                file_state=RunFileState.WAITING)
    with manager.store.observation_lock(record):
        released = record.update_files(file_state=RunFileState.FAILED,
                                       file_message="file lifecycle failed")
    assert released.state == RunState.RUNNING
    assert not released.is_active
    with pytest.raises(RuntimeError, match="not finished"):
        manager.retrieve_result_files(released)


@pytest.mark.parametrize("file_only_change", [False, True])
def test_scheduler_requeue_preserves_newer_file_progress_and_rejects_stale_native_replies(
    tmp_path, file_only_change,
):
    manager = RunManager(RunStore(tmp_path / "runs"))
    peer = RunManager(RunStore(manager.store.directory))
    running = save_snapshot(_record(manager, tmp_path), state=RunState.RUNNING,
                            file_state=RunFileState.WAITING)
    peer_running = peer.store.get(running.id)
    if file_only_change:
        with manager.store.observation_lock(running):
            released = running.update_files(file_state=RunFileState.FAILED,
                                            file_message="file lifecycle failed")
    else:
        released = running
    queued = peer_running.update_native(ExecutionStatus(RunState.QUEUED))
    assert queued.state == RunState.QUEUED
    assert queued.file_state == released.file_state
    assert queued.file_message == released.file_message
    assert running.update_native(ExecutionStatus(RunState.RUNNING)) == queued
    assert running.update_native(ExecutionStatus(RunState.UNKNOWN, message="connection lost")) == queued
    resumed = queued.update_native(ExecutionStatus(RunState.RUNNING))
    assert resumed.state == RunState.RUNNING
    assert manager.store.get(running.id) == resumed


def test_stale_same_state_reply_does_not_replace_native_diagnostic(tmp_path):
    from kkrunner.execution import ExecutionStatus

    manager = RunManager(RunStore(tmp_path / "runs"))
    running = save_snapshot(_record(manager, tmp_path), state=RunState.RUNNING)
    lost = running.update_native(ExecutionStatus(RunState.UNKNOWN, message="connection lost"))
    current = lost.update_native(ExecutionStatus(RunState.UNKNOWN, message="scheduler unavailable"))
    assert lost.update_native(ExecutionStatus(RunState.UNKNOWN, message="old error")) == current


def test_completion_does_not_relabel_conflicting_native_evidence(tmp_path):
    from kkrunner.runs import FailurePhase

    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    failed = save_snapshot(record, state=RunState.FAILED, failure_phase=FailurePhase.EXECUTION,
                                file_state=RunFileState.DISCOVERING, message="known failure")
    saved = manager.collect_files(failed.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)))
    assert saved.state == RunState.FAILED
    assert saved.return_code is None
    assert saved.message == "known failure"
    assert saved.file_state == RunFileState.DONE


def test_file_mutation_conflicts_with_active_readers_and_writers(tmp_path):
    import pytest
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.runs import DuplicateSubmissionError

    store = RunStore(tmp_path / "history")
    manager = RunManager(store)
    peer = RunManager(RunStore(store.directory))
    directory = tmp_path / "tree"
    active = reserve_submitting(manager, RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest(
        inputs=(FileEntry(directory / "input"),),
    )))
    with pytest.raises(DuplicateSubmissionError):
        with peer.file_mutation((FileEntry(directory, kind="directory"),)):
            pytest.fail("Cannot delete an active input's parent")
    with peer.file_mutation((FileEntry(tmp_path / "unrelated"),)):
        pass
    assert store.runs() == (active,)


def test_remote_file_mutation_only_conflicts_in_target_namespace(tmp_path):
    import pytest
    from kkrunner.files import FileEntry, FileManifest, FileMapping
    from kkrunner.runs import DuplicateSubmissionError
    from kkrunner.targets import SshTarget

    manager = RunManager(RunStore(tmp_path / "history"))
    mapping = FileMapping(tmp_path, "/work", filesystem_id="cluster-disk")
    path = "/work/tree/input"
    active = reserve_submitting(manager, RunRecord.new(store=manager.store,
        directory=tmp_path, remote_directory="/work", target=SshTarget("cluster"),
        files=FileManifest(inputs=(FileEntry(remote_path=path),), mapping=mapping),
    ))
    historical = RunRecord.new(store=manager.store,
        directory=tmp_path, remote_directory="/work", target=SshTarget("alias"),
        files=FileManifest(mapping=mapping),
    )
    with pytest.raises(DuplicateSubmissionError):
        with manager.file_mutation((FileEntry(remote_path="/work/tree", kind="directory"),),
                                   remote_of=historical):
            pytest.fail("Aliased target namespace must be protected")
    with manager.file_mutation((FileEntry(tmp_path / "tree", kind="directory"),)):
        pass
    assert manager.store.runs() == (active,)

    # The cleanup's own scope is not an extra saved run referencing its files.
    unrelated = FileEntry(remote_path="/work/other")
    peer = RunManager(manager.store)
    proposed = RunRecord.new(store=peer.store,
        directory=tmp_path, remote_directory="/work", target=SshTarget("cluster"),
        files=FileManifest(outputs=OutputFiles((unrelated,)), mapping=mapping),
    )
    with manager.file_mutation((unrelated,), remote_of=historical):
        assert peer.file_reference_records() == (active,)
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(peer, proposed)
    assert peer.conflicts(proposed) == ()


@pytest.mark.parametrize("fails", [False, True])
def test_file_mutation_reserves_only_selected_files_until_scope_ends(tmp_path, fails):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.runs import DuplicateSubmissionError

    store = RunStore(tmp_path / "history")
    manager = RunManager(store)
    peer = RunManager(RunStore(store.directory))
    path = tmp_path / "out"
    proposed = RunRecord.new(store=peer.store, directory=tmp_path, files=FileManifest(outputs=OutputFiles((FileEntry(path),))))
    unrelated = RunRecord.new(store=peer.store, directory=tmp_path, files=FileManifest(
        outputs=OutputFiles((FileEntry(tmp_path / "unrelated"),)),
    ))

    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(OSError, match="mutation failed") if fails else nullcontext():
            with manager.file_mutation((FileEntry(path),)):
                # Neither the disk submission lock nor the global in-memory
                # lock may remain held while a file operation is running.
                assert pool.submit(peer.reserve, unrelated).result(timeout=5).id == unrelated.id
                with pytest.raises(DuplicateSubmissionError):
                    pool.submit(peer.reserve, proposed).result(timeout=5)
                assert store.runs() == (peer.store.get(unrelated.id),)
                assert peer.file_reference_records() == store.runs()
                if fails:
                    raise OSError("mutation failed")
        assert pool.submit(peer.reserve, proposed).result(timeout=5).id == proposed.id
    assert {record.id for record in store.runs()} == {unrelated.id, proposed.id}


def test_captured_result_without_processor_cannot_enter_processing(tmp_path):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.availability import capture_result_files

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "result"
    output.write_text("answer")
    original = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, files=FileManifest(outputs=OutputFiles((FileEntry(output),), stdout_index=0)),
        processing_required=False,
    ))
    collecting = save_snapshot(original, state=RunState.FINISHED, return_code=0,
                                file_state=RunFileState.DISCOVERING)
    captured = capture_result_files(collecting.files)
    assert captured.outputs.captured_at is not None
    completed = save_snapshot(collecting, files=captured, file_state=RunFileState.DONE)
    with pytest.raises(ValueError, match="declared processor"):
        manager.retry_postprocessing(completed, lambda _: pytest.fail("unexpected processor"))
    assert manager.store.get(completed.id) == completed


@pytest.mark.parametrize("memory", [False, True])
def test_file_failure_preserves_native_update_during_file_transaction(tmp_path, monkeypatch, memory):
    from kkrunner import MemoryRunStore
    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = reserve_submitting(manager, RunRecord.new(store=manager.store, directory=tmp_path))
    running = record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="native")
    original = store.update

    def concurrent(reference, updater):
        monkeypatch.setattr(store, "update", original)
        running.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
        return original(reference, updater)

    monkeypatch.setattr(store, "update", concurrent)
    with store.observation_lock(running):
        released = running.update_files(file_state=RunFileState.FAILED,
                                        file_message="collection failed")
    assert released.state == RunState.FINISHED
    assert released.return_code == 0
    assert released.file_state == RunFileState.FAILED
    assert released.file_failure_phase is None
    assert released.file_message == "collection failed"
    assert released.finished_at is not None
    assert store.get(running.id) == released


def test_file_progress_uses_record_owner_not_manager_default(tmp_path):
    from kkrunner import MemoryRunStore
    from kkrunner.runs.records import RunRecord
    from kkrunner.execution import FailurePhase

    first = MemoryRunStore()
    second = MemoryRunStore()
    record = first.save(RunRecord.new(directory=tmp_path))
    other = second.save(record)
    with first.observation_lock(record):
        latest = first.update(record, lambda current: replace(current, state=RunState.FINISHED,
                                                               return_code=7))
        completed = record.update_files(file_state=RunFileState.DONE)
    assert completed.state == latest.state
    assert completed.return_code == 7
    assert completed.finished_at is not None
    assert first.get(record.id) == completed
    assert second.get(record.id) == other

    local = RunRecord.new(directory=tmp_path)
    completed = local.update_files(file_state=RunFileState.FAILED,
                                   file_failure_phase=FailurePhase.PREPROCESSING,
                                   file_message="invalid input")
    assert completed.store is None
    assert completed.state == RunState.NEW
    assert completed.file_failure_phase == FailurePhase.PREPROCESSING
    assert completed.file_message == "invalid input"
    assert completed.finished_at is not None


@pytest.mark.parametrize("storage", ["local", "memory", "disk"])
def test_file_progress_reactivation_clears_completion_without_changing_native_outcome(tmp_path, storage):
    from kkrunner import MemoryRunStore
    from kkrunner.runs.records import RunRecord
    from kkrunner.execution import FailurePhase
    from kkrunner.files.availability import capture_result_files

    record = RunRecord.new(directory=tmp_path, processing_required=True)
    if storage != "local":
        store = MemoryRunStore() if storage == "memory" else RunStore(tmp_path / "runs")
        record = store.save(record)
    ended = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    ready = ended.update_files(files=capture_result_files(ended.files), file_state=RunFileState.READY)
    failed = ready.update_files(file_state=RunFileState.FAILED,
                                file_failure_phase=FailurePhase.POSTPROCESSING,
                                file_message="parser error")
    assert failed.finished_at is not None
    processing = failed.update_files(file_state=RunFileState.POSTPROCESSING)
    assert processing.finished_at is None
    assert processing.file_failure_phase is None
    assert processing.file_message is None
    assert processing.state == ended.state
    assert processing.return_code == ended.return_code
    completed = processing.update_files(file_state=RunFileState.POSTPROCESSED)
    assert completed.finished_at is not None
    assert completed.update_files(file_state=RunFileState.POSTPROCESSED) == completed
    if storage != "local":
        assert store.get(record.id) == completed


@pytest.mark.parametrize("storage", ["local", "memory", "disk"])
def test_record_transition_validation_is_independent_of_storage(tmp_path, storage):
    from kkrunner import MemoryRunStore
    from kkrunner.runs.records import RunRecord

    record = RunRecord.new(directory=tmp_path)
    if storage != "local":
        store = MemoryRunStore() if storage == "memory" else RunStore(tmp_path / "runs")
        record = store.save(record)
    seen = []

    def invalid(latest):
        seen.append(latest)
        return replace(latest, project_id="unapproved")

    with pytest.raises(ValueError, match="persistent identity or metadata"):
        record.update(invalid)
    assert seen == [record]
    if storage != "local":
        assert store.get(record.id) == record

    def unchanged(latest):
        seen.append(latest)
        return latest

    assert record.update(unchanged) == record
    assert seen == [record, record]
    if storage != "local":
        assert store.get(record.id) == record


@pytest.mark.parametrize("storage", ["memory", "disk"])
@pytest.mark.parametrize("error", [None, "publisher disconnected"])
def test_producer_decision_survives_owner_exit_without_requery(tmp_path, storage, error, monkeypatch):
    from kkrunner import MemoryRunStore
    from kkrunner.execution import FailurePhase

    store = MemoryRunStore() if storage == "memory" else RunStore(tmp_path / "runs")
    first, second = RunManager(store), RunManager(store)
    record = reserve_submitting(first, RunRecord.new(store=first.store, directory=tmp_path))
    running = record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="native")
    with store.observation_lock(running):
        pending = running.update_native(ExecutionStatus(RunState.FINISHED, return_code=0, output_pending=True))
        assert pending.file_state == RunFileState.WAITING
        decided = pending.update_native(ExecutionStatus(RunState.FINISHED, return_code=0, file_error=error))
        assert decided.file_state == RunFileState.DISCOVERING
        assert decided.is_active and decided.finished_at is None
        assert decided.files == running.files
        assert decided.file_message == error
        assert decided.file_failure_phase == (FailurePhase.OUTPUT if error else None)
        assert not decided.native_observation_pending
        assert pending.update_native(ExecutionStatus(RunState.FINISHED, output_pending=True)) == decided
        # A late contrary publication decision must not replace the first final decision.
        assert pending.update_native(ExecutionStatus(RunState.FINISHED, file_error=None if error else "late error")) == decided

    def no_native_query(*args, **kwargs):
        pytest.fail("Recorded producer decision needs no backend query")

    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", no_native_query)
    final = second.collect_files(decided)
    assert final.state == RunState.FINISHED and final.return_code == 0
    assert final.file_state == (RunFileState.DONE if error is None else RunFileState.FAILED)
    assert final.file_failure_phase == (None if error is None else FailurePhase.OUTPUT)
    assert final.file_message == error
    assert final.finished_at is not None


@pytest.mark.parametrize("memory", [False, True])
def test_restored_availability_timestamps_only_actual_changes(tmp_path, monkeypatch, memory):
    from kkrunner import MemoryRunStore
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.availability import capture_result_files
    from kkrunner.runs import records
    from kkrunner.runs.files import _update_file_availabilities

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    output = tmp_path / "out"
    output.write_text("answer")
    record = store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, files=FileManifest(outputs=OutputFiles((FileEntry(str(output)),), stdout_index=0)),
    ))
    completed = save_snapshot(
        record, state=RunState.FINISHED, return_code=0,
        file_state=RunFileState.DONE, files=capture_result_files(record.files),
    )
    stamps = []

    def now():
        stamps.append("2099-01-01T00:00:00+00:00")
        return stamps[-1]

    monkeypatch.setattr(records, "_now", now)
    unchanged = _update_file_availabilities(completed, {str(output): ("available", None)})
    assert unchanged == completed
    assert stamps == []
    updates = {str(output): ("failed", "unavailable")}
    failed = _update_file_availabilities(completed, updates)
    assert failed.updated_at == stamps[0]
    assert len(stamps) == 1
    assert failed.files.outputs.stdout.availability_state == "failed"
    assert failed.files.outputs.versions_by_path() == completed.files.outputs.versions_by_path()
    assert failed.finished_at == completed.finished_at
    assert failed.state == completed.state
    assert failed.file_state == completed.file_state
    assert _update_file_availabilities(completed, updates) == failed
    assert len(stamps) == 1
    assert store.get(record.id) == failed



@pytest.mark.parametrize("storage", ["local", "memory", "disk"])
def test_file_progress_publishes_refreshed_fingerprint(tmp_path, storage, monkeypatch):
    from kkrunner import MemoryRunStore
    from kkrunner.files import FileEntry, FileManifest, FileVersion
    from kkrunner.runs import RunRecord

    path = tmp_path / "out"
    path.write_text("unchanged")
    version = FileVersion.capture(path)
    updated = replace(version, fingerprint=version.fingerprint._replace(
        mtime_ns=version.fingerprint.mtime_ns + 1,
    ))
    files = FileManifest(outputs=OutputFiles((FileEntry(path, availability_state="available", version=version),), stdout_index=0))
    requested = files.with_outputs(files.outputs.publish_results({str(path): {"version": updated}}))
    assert requested == files
    record = RunRecord.new(directory=tmp_path, files=files)
    store = None
    if storage != "local":
        store = MemoryRunStore() if storage == "memory" else RunStore(tmp_path / "runs")
        record = store.save(record)

    def unexpected(*args):
        pytest.fail("File progress must not compare content identities")

    monkeypatch.setattr(FileVersion, "__eq__", unexpected)
    refreshed = record.update_files(files=requested)
    assert refreshed.files.outputs.stdout.version.fingerprint == updated.fingerprint
    if store is not None:
        assert store.get(record.id).files.outputs.stdout.version.fingerprint == updated.fingerprint
    if storage != "disk":
        assert refreshed.update_files(files=refreshed.files) is refreshed

    # Final capture stays immutable, including on a later stale publication.
    files_to_capture = refreshed.files.with_outputs(refreshed.files.outputs.freeze())
    captured = refreshed.update_files(files=replace(
        files_to_capture, outputs=replace(files_to_capture.outputs, captured_at="2026-01-01T00:00:00+00:00"),
    ))
    late = captured.update_files(files=files)
    assert late.updated_at == captured.updated_at
    assert late.files.outputs.stdout.version.fingerprint == updated.fingerprint



@pytest.mark.parametrize("memory", [False, True])
def test_collection_publication_uses_record_change_predicate(tmp_path, memory, monkeypatch):
    from kkrunner import MemoryRunStore
    from kkrunner.files import FileEntry, FileManifest, FileVersion
    from kkrunner.runs.processing import collection_fields, publish_file_fields

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    path = tmp_path / "out"
    path.write_text("unchanged")
    version = FileVersion.capture(path)
    updated = replace(version, fingerprint=version.fingerprint._replace(
        mtime_ns=version.fingerprint.mtime_ns + 1,
    ))
    files = FileManifest(outputs=OutputFiles((FileEntry(path, availability_state="available", version=version),), stdout_index=0))
    record = store.save(RunRecord.new(store=manager.store, directory=tmp_path, files=files))
    record = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                           file_state=RunFileState.COLLECTING)
    fields = collection_fields(record)
    writes = []
    original = store.update

    def update(*args, **kwargs):
        writes.append(True)
        return original(*args, **kwargs)

    def unexpected(*args):
        pytest.fail("Collection publication must not compare content identities")

    monkeypatch.setattr(store, "update", update)
    monkeypatch.setattr(FileVersion, "__eq__", unexpected)
    assert publish_file_fields(record, fields) is record
    assert writes == []
    fields["files"] = files.with_outputs(files.outputs.publish_results({str(path): {"version": updated}}))
    refreshed = publish_file_fields(record, fields)
    assert writes == [True]
    assert refreshed.files.outputs.stdout.version.fingerprint == updated.fingerprint
    assert store.get(record.id).files.outputs.stdout.version.fingerprint == updated.fingerprint


@pytest.mark.parametrize("memory", [False, True])
def test_first_native_acceptance_preserves_current_working_directory(tmp_path, memory):
    from dataclasses import replace
    from kkrunner import MemoryRunStore
    from kkrunner.runs import WorkingDirectory
    from kkrunner.targets import SshTarget

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, target=SshTarget("cluster"), remote_directory="/home/user/work",
        files=FileManifest(mapping=FileMapping(tmp_path, "/home/user/work")),
    ))
    current = save_snapshot(record, state=RunState.SUBMITTING)
    stale = replace(current, execution=replace(
        current.execution, directory=WorkingDirectory(str(tmp_path), "~/work"),
    ))
    status = ExecutionStatus(RunState.RUNNING)
    accepted = stale.update_native(status, backend_id=42)
    assert accepted.execution == current.execution.submitted("42")
    assert accepted.state == RunState.RUNNING
    # Repeated acceptance must compare the normalized native identity, not
    # replace the current execution configuration with the caller's snapshot.
    assert stale.update_native(status, backend_id=42) == accepted
    assert store.get(record.id) == accepted


@pytest.mark.parametrize("memory", [False, True])
def test_record_transactions_keep_the_callers_target(tmp_path, memory):
    from kkrunner import MemoryRunStore
    from kkrunner.runs.stores import resolve_record
    from kkrunner.targets import SshTarget

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    target = SshTarget("cluster")
    initial = store.save(RunRecord.new(store=store, directory=tmp_path, target=target,
                                      remote_directory="/work",
                                      files=FileManifest(mapping=FileMapping(tmp_path, "/work"))))
    caller = SshTarget("cluster")
    marker = object()
    caller.runtime_cache["marker"] = marker
    reference = replace(initial, execution=replace(initial.execution, target=caller))

    # Concurrent writes supply the facts, not a replacement runtime target.
    peer = initial.update(lambda latest: replace(latest, message="peer"))
    resolved = resolve_record(reference, store)
    assert resolved.message == peer.message
    assert resolved.execution.target is caller

    def change(latest):
        assert latest.execution.target is caller
        assert latest.message == "peer"
        return replace(latest, message="updated")

    updated = reference.update(change)
    assert updated.execution.target is caller
    assert updated.execution.target.runtime_cache["marker"] is marker
    assert updated.update(lambda latest: latest).execution.target is caller
    assert store.get(initial.id).message == "updated"

    # A stale/incorrect configuration never replaces the authoritative one.
    wrong = replace(reference, execution=replace(reference.execution, target=SshTarget("other")))
    assert resolve_record(wrong, store).execution.target == target
    assert wrong.update(lambda latest: latest).execution.target == target
    if not memory:
        assert "marker" not in store.get(initial.id).execution.target.runtime_cache


@pytest.mark.parametrize("memory", [False, True])
def test_reserved_namespace_cannot_be_changed_by_record_update(tmp_path, memory):
    from kkrunner import MemoryRunStore
    from kkrunner.files import FileMapping, FileManifest
    from kkrunner.runs import WorkingDirectory
    from kkrunner.targets import SshTarget

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = manager.reserve(RunRecord.new(
        directory=tmp_path, remote_directory="/work", target=SshTarget("cluster"),
        files=FileManifest(mapping=FileMapping(tmp_path, "/work", filesystem_id="fs")),
    ))
    changes = (
        dict(execution=replace(record.execution, directory=WorkingDirectory(tmp_path, "/other"))),
        dict(files=replace(record.files, mapping=replace(record.files.mapping, filesystem_id="other"))),
        dict(files=replace(record.files, mapping=replace(record.files.mapping, remote_root="/other"))),
        dict(files=replace(record.files, input_sync="never")),
        dict(files=replace(record.files, output_sync="never")),
    )
    for change in changes:
        with pytest.raises(ValueError, match="Reserved filesystem namespace"):
            record.update(lambda current: replace(current, **change))
        assert store.get(record.id) == record
