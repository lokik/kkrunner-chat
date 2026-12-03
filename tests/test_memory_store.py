"""Memory and disk stores share identity rules, not persistence."""
from tests._helpers import reserve_submitting

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest

from ._helpers import save_snapshot, dated_id

from kkrunner.execution import ExecutionStatus
from kkrunner import RunFileState
from kkrunner import MemoryRunStore, RunManager, RunState, RunStore
from kkrunner.files import FileEntry, FileManifest, OutputFiles
from kkrunner.runs import DuplicateSubmissionError, RunRecord


def test_disk_store_updates_do_not_lock_unrelated_records(tmp_path, monkeypatch):
    from threading import Event
    from kkrunner.support.file_locks import FileLock
    import os
    from pathlib import Path

    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    first, second = (store.save(RunRecord.new(store=manager.store, directory=tmp_path)) for _ in range(2))
    path = store._run_lock_path(first.id)
    owner, contender = FileLock(path), FileLock(path)
    opened = []
    original_open = Path.open

    def track_open(self, *args, **kwargs):
        file = original_open(self, *args, **kwargs)
        if self == path:
            opened.append(file)
        return file

    def fail(*args):
        raise OSError("lock operation failed")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", track_open)
        if os.name == "nt":
            import msvcrt
            patch.setattr(msvcrt, "locking", fail)
        else:
            import fcntl
            patch.setattr(fcntl, "flock", fail)
        with pytest.raises(OSError, match="lock operation failed"):
            owner.acquire()
        assert len(opened) == 1 and opened[0].closed
    with owner:
        assert not contender.acquire(blocking=False)
        contender.release()
        assert not contender.acquire(blocking=False)
        with pytest.raises(RuntimeError, match="already acquired"):
            owner.acquire(blocking=False)
    assert contender.acquire(blocking=False)
    assert not owner.acquire(blocking=False)
    contender.release()
    entered, release = Event(), Event()

    def hold_update(current):
        entered.set()
        assert release.wait(10)
        return replace(current, message="first update")

    with ThreadPoolExecutor(max_workers=2) as pool:
        held = pool.submit(store._update, first, hold_update)
        try:
            assert entered.wait(5)
            # The transaction must still exclude a second writer of this ID.
            assert not contender.acquire(blocking=False)
            with store.submission_lock():
                independent = pool.submit(store._update, second,
                                          lambda current: replace(current, message="second update"))
                updated = independent.result(timeout=5)
            assert updated.message == "second update"
            assert store.get(second.id) == updated
        finally:
            release.set()
        assert held.result(timeout=5).message == "first update"
    with owner:
        assert not contender.acquire(blocking=False)


def test_atomic_conflicts_between_stores(tmp_path):
    disk, memory = RunStore(tmp_path / "runs"), MemoryRunStore()
    a = RunManager(disk, conflict_stores=[memory])
    b = RunManager(memory, conflict_stores=[disk])
    files = FileManifest(outputs=OutputFiles(declarations=(FileEntry(str(tmp_path / "out")),), stdout_index=0))
    barrier = Barrier(2)

    def reserve(manager):
        record = RunRecord.new(store=manager.store, directory=tmp_path, files=files)
        barrier.wait(timeout=5)
        try:
            return reserve_submitting(manager, record)
        except DuplicateSubmissionError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(reserve, (a, b)))
    assert sum(r is not None for r in results) == 1
    assert len(disk.runs(active=True)) + len(memory.runs(active=True)) == 1


@pytest.fixture(params=["disk", "memory"])
def store(request, tmp_path):
    return RunStore(tmp_path / "store") if request.param == "disk" else MemoryRunStore()


def test_only_save_creates_record_and_forget_never_deletes_files(store, tmp_path, monkeypatch):
    from kkrunner.runs import ActiveRunDeletionError

    manager = RunManager(store)
    path = tmp_path / "answer.out"
    path.write_text("keep")
    from kkrunner.runs import records

    with monkeypatch.context() as patch:
        patch.setattr(records, "_now", lambda: "2028-02-29T23:59:59+00:00")
        record = RunRecord.new(store=store, directory=tmp_path,
            files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(path),))))
        assert record.id.startswith("20280229-") and len(record.id) == 41
        assert RunRecord.new(directory=tmp_path).id != record.id
        assert RunRecord.new(directory=tmp_path, run_id="20280229-custom").id == "20280229-custom"
        for invalid in ("20280228-wrong-day", "20280230-invalid", "legacy", ""):
            with pytest.raises(ValueError):
                RunRecord.new(directory=tmp_path, run_id=invalid)

    for bad_id in ("", "..", "a/b", "a\\b", "legacy-id", "20260230-invalid", "20260101-"):
        for operation in (store.get, store.observation_lock, store.forget):
            with pytest.raises(ValueError):
                operation(bad_id)

    def absent(*, collect=True):
        operations = [lambda: store.get(record.id),
                      lambda: record.update_native(ExecutionStatus(RunState.RUNNING)),
                      lambda: store.forget(record.id, force=True)]
        if collect:
            operations.append(lambda: manager.collect_files(record))
        for operation in operations:
            with pytest.raises(FileNotFoundError):
                operation()
        assert store.runs() == ()

    absent(collect=False)
    if store.durable:
        assert not store.directory.exists()
        store.directory.mkdir()
        assert not tuple(store.active_records()) and not store._layout_marker.exists()
    with pytest.raises(FileNotFoundError):
        manager.collect_files(record)
    if store.durable:
        peer = RunStore(store.directory)
        save = store.save

        def create_before_save(candidate, **kwargs):
            peer.save(replace(record, state=RunState.FAILED, file_state=RunFileState.DONE))
            return save(candidate, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(store, "save", create_before_save)
            with pytest.raises(ValueError, match="already exists"):
                manager.reserve(record)
        published = peer.get(record.id)
        assert published.state == RunState.FAILED
        peer.forget(published)
    saved = store.save(record)
    from kkrunner.backends.contracts import SubmissionNotStarted
    from kkrunner import ExecutionSpec, Run
    with pytest.raises(SubmissionNotStarted, match="observation-only"):
        Run(record=saved, spec=ExecutionSpec.from_declarations(("unused",), directory=tmp_path)).run()
    assert store.get(saved.id) == saved
    with pytest.raises(ValueError, match="already exists"):
        store.save(saved)
    with pytest.raises(ActiveRunDeletionError, match="Use force=True"):
        store.forget(saved)
    with pytest.raises(TypeError, match="force must be a bool"):
        store.forget(saved.id, force=1)
    unknown = saved.update_native(ExecutionStatus(RunState.UNKNOWN), backend_id="job")
    with pytest.raises(ActiveRunDeletionError, match="force=True"):
        manager.forget(unknown.id)
    assert store.get(record.id) == unknown
    proposed = RunRecord.new(directory=tmp_path, files=record.files)
    with store.observation_lock(unknown):
        assert manager.conflicts(proposed) == (unknown,)
        assert manager.forget(unknown.id, force=True) == unknown
        assert not manager.conflicts(proposed)
        with pytest.raises(FileNotFoundError):
            record.update_native(ExecutionStatus(RunState.RUNNING))
        replacement = manager.reserve(proposed)
    manager.forget(replacement, force=True)
    absent()
    # Reusing a deleted identity must not permit the old snapshot to update the replacement.
    stale = store.save(replace(RunRecord.new(directory=tmp_path, files=record.files, run_id=record.id),
                               created_at=record.created_at[:10] + "T00:00:00+00:00"))
    for operation in (lambda: store._update(record, lambda _: pytest.fail("Stale record reached updater")),
                      lambda: manager.collect_files(record), lambda: store.forget(record, force=True)):
        with pytest.raises(ValueError, match="different persistent identity"):
            operation()
    with monkeypatch.context() as patch:
        patch.setattr(store, "get", lambda *_: pytest.fail("Validate identities before reading"))
        patch.setattr("kkrunner.client.backend_execution.status_executions", lambda *_: pytest.fail("No backend query"))
        with pytest.raises(ValueError, match="different persistent identity"):
            manager.refresh((record, stale))
    assert store.get(stale.id) == stale
    terminal = save_snapshot(stale, state=RunState.FINISHED, file_state=RunFileState.DONE, return_code=0)

    def unexpected(*args, **kwargs):
        pytest.fail("Local completed history requires neither backend nor transfer")

    monkeypatch.setattr("kkrunner.support.client_loop._client_loop", unexpected)
    monkeypatch.setattr("kkrunner.targets.implementations.ssh.target.SshTarget.call_stream", unexpected)
    with store.observation_lock(stale):
        for operation, reference in ((manager.collect_files, stale), (manager.collect_files, stale.id),
                                     (manager.forget, stale.id)):
            with pytest.raises(RuntimeError, match="live client"):
                operation(reference)
        assert store.get(stale.id) == terminal
    assert manager.collect_files(stale) == manager.collect_files(stale.id) == terminal
    assert manager.forget(terminal.id) == terminal
    assert path.read_text() == "keep"


@pytest.mark.parametrize("memory", [False, True])
def test_history_order_filters_and_limits_with_timestamp_ties(tmp_path, memory):
    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    records = []
    for day, hour, running in ((3, 0, True), (1, 0, False), (2, 17, True), (2, 12, False),
                               (2, 12, True), (2, 12, False), (3, 0, False), (1, 8, True),
                               (1, 12, False), (3, 12, False)):
        timestamp = f"2026-01-{day:02d}T{hour:02d}:00:00+00:00"
        identity = dated_id(created_at=timestamp)
        record = store.save(replace(RunRecord.new(store=store, directory=tmp_path,
            files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(tmp_path / identity),)))),
            id=identity, created_at=timestamp))
        if not running:
            record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE, return_code=0)
        records.append(record)
    assert sorted(store.iter_records(), key=lambda record: record.id) == sorted(records, key=lambda record: record.id)
    for active in (None, True, False):
        selected = [record for record in records if active is None or record.is_active == active]
        for newest in (False, True):
            expected = store.runs(active=active, newest=newest)
            assert {record.id: record for record in expected} == {record.id: record for record in selected}
            assert [record.created_at for record in expected] == sorted(
                (record.created_at for record in selected), reverse=newest,
            )
            for limit in (0, 2, 20):
                assert store.runs(active=active, newest=newest, limit=limit) == expected[:limit]
    with pytest.raises(ValueError):
        store.runs(limit=-1)
    if not memory:
        from kkrunner.runs import CorruptRunRecord

        running = next(record for record in records if record.is_active)
        for newest in (False, True):
            history = store.runs(active=False, newest=newest)
            good, bad, *_, skipped = history
            bad_path, skipped_path = store._path(bad), store._path(skipped)
            original = {path: path.read_bytes() for path in (bad_path, skipped_path)}
            try:
                skipped_path.write_text("invalid json")
                assert good in store.runs(active=False, newest=newest, limit=2)
                assert running in store.runs(active=True)
                running = store._update(running, lambda current: replace(current, message=str(newest)))
                proposed = RunRecord.new(directory=tmp_path, files=running.files)
                assert RunManager(store).conflicts(proposed) == (running,)
                bad_path.write_text("invalid json")
                with pytest.raises(CorruptRunRecord):
                    store.runs(active=False, newest=newest, limit=1)
                errors = []
                assert store.runs(active=False, newest=newest, limit=1, on_error=errors.append) == (good,)
                assert [error.path for error in errors] == [bad_path]
            finally:
                for path, data in original.items():
                    path.write_bytes(data)


@pytest.mark.parametrize("memory", [False, True])
def test_reservations_bind_only_on_success_and_distinguish_store_identity(tmp_path, monkeypatch, memory):
    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    foreign = MemoryRunStore()
    manager = RunManager(store, conflict_stores=[foreign])
    files = FileManifest(outputs=OutputFiles(declarations=(FileEntry(tmp_path / "out"),), stdout_index=0))
    proposed = RunRecord.new(directory=tmp_path, run_id=dated_id("same"), files=files)
    active = reserve_submitting(RunManager(foreign), RunRecord.new(directory=tmp_path, run_id=proposed.id, files=files))
    with monkeypatch.context() as patch:
        patch.setattr(manager, "refresh", lambda *a, **k: pytest.fail("Reservation must not refresh another run"))
        with patch.context() as interrupted:
            def stop_scan(*args, **kwargs):
                raise KeyboardInterrupt("reservation interrupted")
            interrupted.setattr(store, "active_records", stop_scan)
            with pytest.raises(KeyboardInterrupt, match="reservation interrupted"):
                reserve_submitting(manager, proposed)
        with pytest.raises(DuplicateSubmissionError) as exc:
            reserve_submitting(manager, proposed)
    assert exc.value.record is proposed
    assert exc.value.conflicts == manager.conflicts(proposed) == (active,)
    assert proposed.store is None and not store.runs()
    manager.forget(active, force=True)
    saved = reserve_submitting(manager, proposed)
    assert saved.store is store and proposed.store is None
    assert saved.file_state == RunFileState.WAITING and store.get(saved.id) == saved
    # Deliberately omit the cross-store conflict domain for the second producer.
    peer = reserve_submitting(RunManager(foreign), RunRecord.new(directory=tmp_path, run_id=saved.id, files=files))
    unbound = RunRecord.from_dict(saved.to_dict())
    assert manager.conflicts(unbound) == (peer,)
    assert manager.conflicts(peer) == (saved,)
    without_default = RunManager(conflict_stores=[store, foreign])
    assert {record.key for record in without_default.conflicts(unbound)} == {saved.key, peer.key}
    third = RunManager(MemoryRunStore(), conflict_stores=[store, foreign])
    with pytest.raises(DuplicateSubmissionError) as error:
        third.reserve(proposed)
    assert set(error.value.file_conflicts) == {saved.key, peer.key}


@pytest.mark.parametrize("memory", [False, True])
def test_foreign_history_operations_use_record_owner(tmp_path, memory, monkeypatch):
    from kkrunner.execution import FailurePhase
    from tests._helpers import selected_outputs

    disk, transient = RunStore(tmp_path / "runs"), MemoryRunStore()
    owner, other = (transient, disk) if memory else (disk, transient)
    manager = RunManager(other)
    output = tmp_path / "out"
    output.write_text("finished")
    files = FileManifest(outputs=OutputFiles(declarations=(FileEntry(output),), stdout_index=0))
    record = owner.save(RunRecord.new(store=owner, directory=tmp_path, run_id=dated_id("same"),
                                      files=files, processing_required=True, detached=True))
    unrelated = other.save(RunRecord.new(store=other, directory=tmp_path, run_id=record.id))
    unbound = RunRecord.from_dict(record.to_dict())
    empty = RunManager()
    for operation in (lambda: empty.attach(unbound), lambda: empty.forget(record.id),
                      lambda: empty.retry_postprocessing(unbound, lambda outcome: outcome)):
        with pytest.raises(RuntimeError, match="No run store is configured"):
            operation()
    with pytest.raises(ValueError, match="store-bound RunRecords"):
        manager.refresh((unbound,))
    running = record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="native")
    owner_manager = RunManager(owner)
    with monkeypatch.context() as patch:
        def unexpected(*args, **kwargs):
            pytest.fail("Attachment must not query the backend")

        patch.setattr("kkrunner.client.backend_execution.status_executions", unexpected)
        with owner.observation_lock(running):
            with pytest.raises(ValueError, match="processing"):
                manager.attach(unrelated, process_result=lambda outcome: outcome)
            for accessor in (manager, owner_manager):
                attached = accessor.attach(running)
                with pytest.raises(RuntimeError, match="A live client owns this run"):
                    attached.wait()
        patch.setattr("kkrunner.client.backend_execution.status_executions",
                      lambda *args: ((0, ExecutionStatus(RunState.RUNNING)),))
        def fail_observer(**kwargs):
            raise OSError("observer configuration failed")
        patch.setattr(attached, "_configure_observation", fail_observer)
        with pytest.raises(OSError, match="observer configuration failed"):
            attached.wait()
    ended = running.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    failed_download = save_snapshot(ended, file_state=RunFileState.FAILED, file_failure_phase=FailurePhase.DOWNLOAD,
        files=ended.files.with_outputs(selected_outputs(ended.files.outputs)))
    completed = manager.collect_files(failed_download)
    assert owner.get(record.id) == completed and completed.file_state == RunFileState.READY
    failed = completed.update_files(file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.POSTPROCESSING, file_message="parser failed")
    processed, result = manager.retry_postprocessing(failed, lambda outcome: "parsed")
    assert result == "parsed" and processed.file_state == RunFileState.POSTPROCESSED
    assert empty.retrieve_result_files(processed).store is owner
    assert other.get(record.id) == unrelated
