"""Storage layout keeps active reservation checks independent of history."""

from kkrunner import FilePlan
import json
from dataclasses import replace

import pytest

from ._helpers import dated_id

from kkrunner import RunFileState, RunManager, RunState, RunStore, ExecutionSpec
from kkrunner.files import FileManifest
from kkrunner.runs import CorruptRunRecord
from kkrunner.runs import records as records_module


def _record(store, directory, name, state, created):
    record = RunManager(store).new_record(
        directory=directory,
        files=FileManifest.from_plan(
            ExecutionSpec(argv=(), file_plan=FilePlan(directory=directory, output_file=name + ".out")).file_plan,
        ),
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
    assert store.runs(active=True) == (running,)
    assert store.get(running.id) == running
    running = store.update(running, lambda current: replace(current, message="observed"))
    assert store.get(running.id) == running
    proposed = replace(running, id=dated_id("proposed", running.created_at), state=RunState.NEW)
    assert RunManager(store).conflicts(proposed) == (running,)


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


def test_old_layout_is_not_migrated(tmp_path):
    store = RunStore(tmp_path / "runs")
    record = _record(store, tmp_path, "running", RunState.UNKNOWN,
                     "2025-01-02T10:00:00+00:00")
    path = store.directory / "2025-01-02" / f"{record.id}.json"
    path.parent.mkdir(parents=True)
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


def test_first_active_query_does_not_read_or_modify_history(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "runs")
    old = _record(store, tmp_path, "old", RunState.FINISHED,
                  "2025-01-01T10:00:00+00:00")
    store.save(old)
    store = RunStore(store.directory)
    original = set(store.directory.rglob("*"))

    monkeypatch.setattr(store, "_day_directories",
                        lambda **kw: pytest.fail("Active query scanned history"))
    assert store.runs(active=True) == ()
    assert set(store.directory.rglob("*")) == original


def test_interrupted_archiving_keeps_terminal_record_readable(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "runs")
    running = store.save(_record(store, tmp_path, "running", RunState.RUNNING,
                                 "2025-01-01T10:00:00+00:00"))
    with monkeypatch.context() as patch:
        def interrupt(*args):
            raise OSError("interrupted archive")
        patch.setattr(store, "_move_record", interrupt)
        with pytest.raises(OSError, match="interrupted archive"):
            store.update(running, lambda current: replace(current, state=RunState.FINISHED, file_state=RunFileState.DONE))
    peer = RunStore(store.directory)
    finished = peer.get(running.id)
    assert finished.state == RunState.FINISHED
    assert peer.runs(active=True) == ()
    assert peer.runs(active=False) == (finished,)
    assert len(_records(peer)) == 1
    assert peer.update(finished, lambda current: current) == finished
    assert _records(peer) == {peer._path(finished)}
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


def test_full_history_still_detects_duplicate_active_and_archived_id(tmp_path):
    store = RunStore(tmp_path / "runs")
    running = store.save(_record(store, tmp_path, "same", RunState.RUNNING,
                                 "2025-01-01T10:00:00+00:00"))
    archived = replace(running, state=RunState.FINISHED, file_state=RunFileState.DONE)
    path = store._path(archived)
    path.parent.mkdir()
    path.write_text(json.dumps(archived.to_dict()))
    with pytest.raises(CorruptRunRecord, match="duplicate run identity"):
        store.get(running.id)
    with pytest.raises(CorruptRunRecord, match="duplicate run identity"):
        store.runs()
    original = path.read_bytes()
    with pytest.raises(CorruptRunRecord, match="duplicate run identity"):
        store.update(running, lambda current: archived)
    assert path.read_bytes() == original
    with pytest.raises(CorruptRunRecord, match="duplicate run identity"):
        store.get(running.id)


def test_history_orders_combined_active_and_archived_records_within_day(tmp_path):
    store = RunStore(tmp_path / "runs")
    records = [
        store.save(_record(store, tmp_path, name, state, f"2025-01-02T{hour:02d}:00:00+00:00"))
        for name, state, hour in (
            ("late", RunState.RUNNING, 17),
            ("middle", RunState.FINISHED, 12),
            ("early", RunState.RUNNING, 8),
            ("first", RunState.FINISHED, 6),
        )
    ]
    late, middle, early, first = records
    assert store.runs() == (first, early, middle, late)
    assert store.runs(newest=True, limit=3) == (late, middle, early)
    assert store.runs(active=True) == (early, late)
    assert store.runs(active=True, newest=True, limit=1) == (late,)
    assert store.runs(active=False, newest=True) == (middle, first)


def test_unchanged_project_assignment_finishes_interrupted_archiving(tmp_path, monkeypatch):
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
    assert peer.reassign_project(finished.id, None, expected_project_id=None) == finished
    assert _records(peer) == {peer._path(finished)}


@pytest.mark.parametrize("by_id", [False, True])
def test_manager_forget_reads_history_once_under_ownership(tmp_path, monkeypatch, by_id):
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = store.save(_record(store, tmp_path, "same", RunState.FINISHED, "2025-01-01T10:00:00+00:00"))
    reference = record.id if by_id else record
    decoded = []
    original = store._decode

    def decode(path):
        decoded.append(path)
        return original(path)

    monkeypatch.setattr(store, "_decode", decode)
    with store.observation_lock(record):
        with pytest.raises(RuntimeError, match="live client owns"):
            manager.forget(reference)
    assert not decoded
    assert manager.forget(reference) == record
    assert len(decoded) == 1
    assert not _records(store)

    replacement = store.save(_record(store, tmp_path, "same", RunState.FINISHED, "2025-01-01T11:00:00+00:00"))
    with pytest.raises(ValueError, match="different persistent identity"):
        manager.forget(record)
    assert store.get(replacement.id) == replacement



def test_point_operations_never_enumerate_dated_history(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "runs")
    old = store.save(_record(store, tmp_path, "old", RunState.FINISHED,
                             "2025-01-01T10:00:00+00:00"))
    proposed = RunManager(store).new_record(directory=tmp_path)
    assert proposed.id.startswith(proposed.created_at[:10].replace("-", "") + "-")
    monkeypatch.setattr(store, "_day_directories",
                        lambda: pytest.fail("Point lookup scanned history"))
    saved = store.save(proposed)
    assert store.get(old.id) == old
    assert store.get(saved.id) == saved
    with pytest.raises(ValueError, match="already exists"):
        store.save(old)
    changed = store.update(saved, lambda current: replace(
        current, state=RunState.FINISHED, file_state=RunFileState.DONE,
    ))
    assert store.get(saved.id) == changed
    reassigned = store.reassign_project(changed.id, "new-project", expected_project_id=None)
    assert reassigned.project_id == "new-project"
    assert store.forget(reassigned) == reassigned
    assert store.forget(old) == old
    with pytest.raises(FileNotFoundError):
        store.get(old.id)


def test_old_marked_layout_is_rejected_without_migration(tmp_path):
    store = RunStore(tmp_path / "runs")
    store.directory.mkdir()
    (store.directory / ".active-layout").write_text("1\n")
    with pytest.raises(CorruptRunRecord, match="Unsupported unmarked run store"):
        store.save(RunManager(store).new_record(directory=tmp_path))
    assert not store._layout_marker.exists()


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
