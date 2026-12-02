"""Run-store layout, record identity and isolation of damaged history."""

from kkrunner.runs.records import RunRecord
import json
from dataclasses import replace

import pytest

from ._helpers import dated_id

from kkrunner import RunFileState, RunManager, RunState, RunStore, ExecutionSpec
from kkrunner.files import FileManifest
from kkrunner.runs import CorruptRunRecord
from kkrunner.runs import records as records_module


def _record(store, directory, name, state, created):
    record = RunRecord.new(store=store,
        directory=directory,
        files=ExecutionSpec.from_declarations(argv=("unused",),directory=directory, output_file=name + ".out").files,
    )
    return replace(record, state=state, file_state=RunFileState.DONE if state.is_terminal else RunFileState.WAITING,
                   id=dated_id(name, created), created_at=created, updated_at=created)


def _records(store):
    return set(store.directory.rglob("*.json"))


def test_active_queries_and_conflicts_do_not_scan_dated_history(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "runs")
    old = _record(store, tmp_path, "old", RunState.FINISHED, "2025-01-01T10:00:00+00:00")
    running = _record(store, tmp_path, "running", RunState.RUNNING, "2025-01-02T10:00:00+00:00")
    store.save(old)
    store.save(running)
    # Even corrupt historical JSON is irrelevant to live file reservations.
    history = store._path(old)
    history.write_text("invalid json")
    with pytest.raises(CorruptRunRecord):
        store.runs()

    def unexpected_history_scan(**kwargs):
        pytest.fail("Active-only queries must not scan dated shards")

    monkeypatch.setattr(store, "_day_directories", unexpected_history_scan)
    before = set(store.directory.rglob("*"))
    assert store.runs(active=True) == (running,)
    assert set(store.directory.rglob("*")) == before
    assert store.get(running.id) == running
    running = store.update(running, lambda current: replace(current, message="observed"))
    assert store.get(running.id) == running
    proposed = replace(running, id=dated_id("proposed", running.created_at), state=RunState.NEW)
    assert RunManager(store).conflicts(proposed) == (running,)

    # Historical point operations use the known dated bucket even while live queries ignore it.
    history.write_text(json.dumps(old.to_dict()))
    assert store.get(old.id) == old
    with pytest.raises(ValueError, match="already exists"):
        store.save(old)
    proposed = RunRecord.new(store=store, directory=tmp_path)
    assert proposed.id.startswith(proposed.created_at[:10].replace("-", "") + "-")
    saved = store.save(proposed)
    assert store.get(saved.id) == saved
    ended = store.update(saved, lambda current: replace(
        current, state=RunState.FINISHED, file_state=RunFileState.DONE,
    ))
    assert store.get(saved.id) == ended
    moved = store.reassign_project(ended.id, "new-project", expected_project_id=None)
    assert moved.project_id == "new-project"
    assert store.forget(moved) == moved
    assert store.forget(old) == old
    with pytest.raises(FileNotFoundError):
        store.get(old.id)


def test_lifecycle_moves_single_record_and_preserves_history_order(tmp_path):
    store = RunStore(tmp_path / "runs")
    peer = RunStore(store.directory)
    running = store.save(_record(store, tmp_path, "running", RunState.RUNNING,
                                 "2025-01-01T10:00:00+00:00"))
    newer = store.save(_record(store, tmp_path, "newer", RunState.FINISHED,
                               "2025-01-02T10:00:00+00:00"))
    active_path = store._active_directory / f"{running.id}.json"
    history_path = store.directory / "2025-01-01" / f"{running.id}.json"
    assert active_path.is_file()
    assert not history_path.exists()
    assert peer.runs() == (running, newer)
    assert all(record.store is peer for record in peer.runs())
    assert peer.get(running.id).store is peer
    assert peer.runs(newest=True, limit=1) == (newer,)
    finished = store.update(running, lambda current: replace(current, state=RunState.FINISHED, file_state=RunFileState.DONE))
    assert _records(store) == {history_path, store._path(newer)}
    assert peer.get(running.id) == finished
    assert peer.runs(active=True) == ()
    assert peer.runs(active=False) == (finished, newer)
    with peer.submission_lock():
        resumed = peer.update(finished, lambda current: replace(current, file_state=RunFileState.COLLECTING))
    assert active_path.is_file()
    assert not history_path.exists()
    assert resumed.store is peer
    assert store.get(running.id) == resumed
    assert store.get(running.id).store is store
    assert store.runs(active=True) == (resumed,)
    assert store.runs(active=False) == (newer,)


@pytest.mark.parametrize("legacy_marker", [False, True])
def test_old_layout_is_not_migrated(tmp_path, legacy_marker):
    store = RunStore(tmp_path / "runs")
    record = _record(store, tmp_path, "running", RunState.UNKNOWN,
                     "2025-01-02T10:00:00+00:00")
    path = store.directory / "2025-01-02" / f"{record.id}.json"
    path.parent.mkdir(parents=True)
    if legacy_marker:
        (store.directory / ".active-layout").write_text("1\n")
    path.write_text(json.dumps(record.to_dict()))
    original = path.read_bytes()

    with pytest.raises(CorruptRunRecord, match="Active run in dated history"):
        store.get(record.id)
    with pytest.raises(CorruptRunRecord, match="Active run in dated history"):
        store.runs()
    with pytest.raises(CorruptRunRecord, match="Unsupported unmarked run store"):
        store.runs(active=True)
    proposed = replace(record, id=dated_id("proposed", record.created_at), state=RunState.NEW)
    with pytest.raises(CorruptRunRecord, match="Unsupported unmarked run store"):
        RunManager(store).conflicts(proposed)
    with pytest.raises(CorruptRunRecord, match="Unsupported unmarked run store"):
        store.save(proposed)
    assert not store._layout_marker.exists()
    assert path.read_bytes() == original
    assert _records(store) == {path}


@pytest.mark.parametrize("operation", ["update", "reassign"])
def test_interrupted_archiving_is_readable_and_repaired_without_rewriting(tmp_path, monkeypatch, operation):
    store = RunStore(tmp_path / "runs")
    running = store.save(_record(store, tmp_path, "running", RunState.RUNNING,
                                 "2025-01-01T10:00:00+00:00"))
    with monkeypatch.context() as patch:
        def interrupt(*args):
            raise OSError("interrupted archive")
        patch.setattr(store, "_move_record", interrupt)
        with pytest.raises(OSError, match="interrupted archive"):
            store.update(running, lambda current: replace(
                current, state=RunState.FINISHED, file_state=RunFileState.DONE,
            ))
    peer = RunStore(store.directory)
    finished = peer.get(running.id)
    assert finished.state == RunState.FINISHED
    assert peer.runs(active=True) == ()
    assert peer.runs(active=False) == (finished,)
    destination = peer._path(finished)
    active = peer.directory / "active" / destination.name
    assert _records(peer) == {active}
    original = active.read_bytes()
    before = active.stat()

    def mutate():
        if operation == "update":
            return peer.update(finished, lambda current: current)
        return peer.reassign_project(finished.id, finished.project_id,
                                     expected_project_id=finished.project_id)

    for _ in range(2):
        assert mutate() == finished
        assert _records(peer) == {destination}
        assert destination.read_bytes() == original
        assert peer.get(finished.id) == finished
        assert destination.stat().st_ino == before.st_ino
        assert destination.stat().st_mtime_ns == before.st_mtime_ns
    peer.forget(finished)
    assert store.runs() == ()


def test_interrupted_reopening_does_not_hide_active_reservation(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "runs")
    finished = store.save(_record(store, tmp_path, "finished", RunState.FAILED,
                                  "2025-01-01T10:00:00+00:00"))
    with monkeypatch.context() as patch:
        def interrupt(*args, **kwargs):
            raise OSError("interrupted reopening")
        patch.setattr(records_module, "durable_write_json", interrupt)
        with store.submission_lock(), pytest.raises(OSError, match="interrupted reopening"):
            store.update(finished, lambda current: replace(current, file_state=RunFileState.COLLECTING))
    peer = RunStore(store.directory)
    assert peer.get(finished.id) == finished
    assert peer.runs(active=True) == ()
    assert peer.runs(active=False) == (finished,)
    with peer.submission_lock():
        resumed = peer.update(finished, lambda current: replace(current, file_state=RunFileState.COLLECTING))
    assert store.runs(active=True) == (resumed,)
    assert len(_records(peer)) == 1


@pytest.mark.parametrize("newest", [False, True])
def test_limited_history_validates_selected_day_but_skips_later_days(tmp_path, newest):
    store = RunStore(tmp_path / "runs")
    selected_day, skipped_day = (2, 1) if newest else (1, 2)
    good = store.save(_record(store, tmp_path, "good", RunState.FINISHED,
                             f"2025-01-{selected_day:02d}T12:00:00+00:00"))
    bad = store.save(_record(store, tmp_path, "bad", RunState.FINISHED,
                            f"2025-01-{selected_day:02d}T08:00:00+00:00"))
    skipped = store.save(_record(store, tmp_path, "skipped", RunState.FINISHED,
                                f"2025-01-{skipped_day:02d}T10:00:00+00:00"))
    store._path(skipped).write_text("invalid json")
    assert good in store.runs(active=False, newest=newest, limit=2)
    store._path(bad).write_text("invalid json")
    with pytest.raises(CorruptRunRecord):
        store.runs(active=False, newest=newest, limit=1)
    errors = []
    assert store.runs(active=False, newest=newest, limit=1, on_error=errors.append) == (good,)
    assert [error.path for error in errors] == [store._path(bad)]


def _named_record(manager, tmp_path, run_id):
    record = RunRecord.new(store=manager.store,
        directory=tmp_path / run_id,
        run_id=dated_id(run_id),
        metadata={"ase2sprkkr": {"task": "DOS"}},
    )
    manager.store.save(record)
    return record


def _corrupt_state(store, record):
    path = store._path(record)
    data = json.loads(path.read_text())
    data["state"] = "invalid-state"
    path.write_text(json.dumps(data))
    return path


def test_history_can_report_and_skip_a_corrupt_record(tmp_path):
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    good = _named_record(manager, tmp_path, "good")
    bad = _named_record(manager, tmp_path, "bad")
    path = _corrupt_state(store, bad)
    original = path.read_bytes()

    with pytest.raises(CorruptRunRecord, match="not a valid RunState"):
        store.runs()

    errors = []
    assert store.runs(on_error=errors.append) == (good,)
    assert len(errors) == 1
    assert isinstance(errors[0], CorruptRunRecord)
    assert errors[0].path == path
    assert path.read_bytes() == original

    # Filtering and limits count only successfully decoded records. Strict
    # readers must still validate the entire selected directory before sorting.
    with pytest.raises(CorruptRunRecord, match="not a valid RunState"):
        store.runs(active=True, limit=1)
    errors.clear()
    assert store.runs(active=True, limit=1, on_error=errors.append) == (good,)
    assert [error.path for error in errors] == [path]
    with pytest.raises(CorruptRunRecord):
        manager.refresh()
    errors.clear()
    manager.refresh(on_error=errors.append)
    assert store.get(good.id).id == good.id
    assert [error.path for error in errors] == [path]
    from kkrunner.files import FileManifest
    from kkrunner.runs import DuplicateSubmissionError
    proposed = RunRecord.new(directory=tmp_path, files=FileManifest.from_declarations(
        directory=tmp_path, output_file="new.out"))
    blocker, = manager.conflicts(proposed)
    assert blocker.key == errors[0].key and blocker.store is store
    with pytest.raises(ValueError, match="force=True"):
        manager.forget(blocker)
    with pytest.raises(DuplicateSubmissionError) as caught:
        manager.reserve(proposed)
    assert caught.value.conflicts[0].key == blocker.key
    assert manager.forget(blocker, force=True) == path
    assert manager.reserve(proposed).id == proposed.id


@pytest.mark.parametrize("newest, active, different", [
    (False, None, False), (True, False, True),
])
def test_duplicate_identity_is_corrupt_and_only_explicit_tolerant_listing_skips_it(tmp_path, newest, active, different):
    from kkrunner import RunState, RunFileState
    from dataclasses import replace

    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = _named_record(manager, tmp_path, "duplicate")
    finished = replace(record, state=RunState.FINISHED, file_state=RunFileState.DONE)
    if different:
        historical = store._path(finished)
        historical.parent.mkdir(parents=True, exist_ok=True)
        import json
        historical.write_text(json.dumps(finished.to_dict()))
    else:
        finished = store.update(record, lambda _: finished)
        historical = store._path(finished)
        (store._active_directory / historical.name).write_bytes(historical.read_bytes())
    stranded = store._active_directory / historical.name
    original = (historical.read_bytes(), stranded.read_bytes())
    good = _named_record(manager, tmp_path, "good")
    good = store.update(good, lambda current: replace(current, state=RunState.FINISHED, file_state=RunFileState.DONE))
    for operation in (lambda: store.get(record.id), lambda: store.update(record, lambda _: finished),
                      lambda: store.runs(active=active, newest=newest)):
        with pytest.raises(CorruptRunRecord, match="duplicate run identity"):
            operation()
    errors = []
    assert store.runs(active=active, newest=newest, on_error=errors.append) == (good,)
    assert len(errors) == 1
    assert (historical.read_bytes(), stranded.read_bytes()) == original


@pytest.mark.parametrize("operation", ["get", "update", "reassign", "forget"])
def test_locked_record_operations_leave_corrupt_history_untouched(tmp_path, operation):
    store = RunStore(tmp_path / "runs")
    record = _named_record(RunManager(store), tmp_path, "bad")
    path = _corrupt_state(store, record)
    original = path.read_bytes()
    operations = {
        "get": lambda: store.get(record.id),
        "update": lambda: store.update(record, lambda _: pytest.fail("corrupt transition")),
        "reassign": lambda: store.reassign_project(record.id, "other", expected_project_id=None),
        "forget": lambda: store.forget(record, force=True),
    }
    with pytest.raises(CorruptRunRecord, match="not a valid RunState"):
        operations[operation]()
    assert path.read_bytes() == original
    # Failed decoding must release the per-ID lock as well as the store lock.
    from kkrunner.support.file_locks import FileLock
    lock = FileLock(store._run_lock_path(record.id))
    assert lock.acquire(blocking=False)
    lock.release()


def test_read_of_missing_store_does_not_create_layout(tmp_path):
    store = RunStore(tmp_path / "absent")
    with pytest.raises(FileNotFoundError):
        store.get(dated_id("missing"))
    assert not store.directory.exists()


@pytest.mark.parametrize("component, state", [
    ("backend", RunState.RUNNING), ("transport", RunState.RUNNING),
    ("transport", RunState.FINISHED),
])
def test_unavailable_native_configuration_preserves_history_and_reservations(tmp_path, component, state):
    from kkrunner.files import FileEntry, OutputFiles
    from kkrunner.runs import DuplicateSubmissionError
    from tests._helpers import reserve_submitting, save_snapshot

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "out"
    output.write_text("result")
    files = FileManifest(outputs=OutputFiles(declarations=(FileEntry(output),), stdout_index=0))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, files=files))
    record = save_snapshot(record, state=state,
        file_state=RunFileState.DONE if state.is_terminal else RunFileState.WAITING,
        execution=record.execution.submitted("old-id"))
    path = manager.store._path(record)
    data = json.loads(path.read_text())
    settings = ({"name": "old-backend", "options": [["old-option", "value"]]} if component == "backend"
                else {"kind": "old-connection", "host": "old-host", "old-option": "value"})
    data["execution"][component] = settings
    path.write_text(json.dumps(data))
    loaded = manager.store.get(record.id)
    assert not loaded.execution.available
    assert manager.store.runs() == (loaded,)
    assert loaded.files == files
    if state.is_terminal:
        assert manager.retrieve_result_files(loaded) == loaded
    manager.store.update(loaded, lambda current: replace(current, message="updated"))
    assert json.loads(path.read_text())["execution"][component] == settings
    competing = RunRecord.new(store=manager.store, directory=tmp_path, files=files)
    if state.is_terminal:
        assert reserve_submitting(manager, competing).state == RunState.SUBMITTING
    else:
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(manager, competing)
    assert output.read_text() == "result"
