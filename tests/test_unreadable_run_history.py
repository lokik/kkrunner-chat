"""A damaged historical record must not poison unrelated run history."""

import json

import pytest

from kkrunner import RunManager, RunStore
from kkrunner.runs import CorruptRunRecord


def _record(manager, tmp_path, run_id):
    record = manager.new_record(
        directory=tmp_path / run_id,
        run_id=run_id,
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
    good = _record(manager, tmp_path, "good")
    bad = _record(manager, tmp_path, "bad")
    path = _corrupt_state(store, bad)
    original = path.read_bytes()

    with pytest.raises(CorruptRunRecord, match="not a valid RunState"):
        store.runs()
    with pytest.raises(CorruptRunRecord, match="not a valid RunState"):
        store.get("bad")

    errors = []
    assert store.runs(on_error=errors.append) == (good,)
    assert len(errors) == 1
    assert isinstance(errors[0], CorruptRunRecord)
    assert errors[0].path == path
    assert path.read_bytes() == original

    # Filtering and limits count only successfully decoded records. Strict
    # readers must still validate the entire selected directory before sorting.
    for active in (True, None):
        with pytest.raises(CorruptRunRecord, match="not a valid RunState"):
            store.runs(active=active, limit=1)
        errors.clear()
        assert store.runs(active=active, limit=1, on_error=errors.append) == (good,)
        assert [error.path for error in errors] == [path]


@pytest.mark.parametrize("newest", [False, True])
@pytest.mark.parametrize("active", [None, False])
def test_history_skips_duplicate_active_and_dated_identity(tmp_path, newest, active):
    from kkrunner import RunState, RunFileState
    from dataclasses import replace

    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = _record(manager, tmp_path, "duplicate")
    finished = store.update(record, lambda current: replace(
        current, state=RunState.FINISHED, file_state=RunFileState.DONE,
    ))
    historical = store._path(finished)
    stranded = store._active_directory / historical.name
    stranded.write_bytes(historical.read_bytes())
    good = _record(manager, tmp_path, "good")
    good = store.update(good, lambda current: replace(
        current, state=RunState.FINISHED, file_state=RunFileState.DONE,
    ))

    with pytest.raises(CorruptRunRecord, match="duplicate run identity"):
        store.runs(active=active, newest=newest)
    errors = []
    assert store.runs(active=active, newest=newest, on_error=errors.append) == (good,)
    assert len(errors) == 1
    assert stranded.read_bytes() == historical.read_bytes()


def test_manager_refresh_skips_bad_history_only_when_explicitly_requested(tmp_path):
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    good = _record(manager, tmp_path, "good")
    bad = _record(manager, tmp_path, "bad")
    _corrupt_state(store, bad)

    with pytest.raises(CorruptRunRecord):
        manager.refresh()

    errors = []
    manager.refresh(on_error=errors.append)
    assert store.get(good.id).id == good.id
    assert errors and all(isinstance(error, CorruptRunRecord) for error in errors)


def test_reactivating_historical_record_searches_date_shards_once(tmp_path, monkeypatch):
    from dataclasses import replace
    from kkrunner import RunState, RunFileState

    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = _record(manager, tmp_path, "retry")
    finished = store.update(record, lambda current: replace(
        current, state=RunState.FINISHED, return_code=0, file_state=RunFileState.FAILED,
    ))
    historical_path = store._path(finished)
    from kkrunner.runs import records

    scans = []
    prepared = []
    directories = store._day_directories
    mkdir = records.durable_mkdir

    def prepare(path, **kwargs):
        prepared.append(path)
        return mkdir(path, **kwargs)

    monkeypatch.setattr(records, "durable_mkdir", prepare)

    def counted():
        scans.append(True)
        yield from directories()

    monkeypatch.setattr(store, "_day_directories", counted)
    retry = store.update(finished, lambda current: replace(
        current, file_state=RunFileState.COLLECTING,
    ))
    assert len(scans) == 1
    assert prepared == [store._active_directory]
    assert retry.is_active
    assert not historical_path.exists()
    assert store.get(retry.id) == retry
    assert store.runs(active=True) == (retry,)


@pytest.mark.parametrize("operation", ["get", "update", "reassign", "forget"])
def test_locked_record_operations_leave_corrupt_history_untouched(tmp_path, operation):
    store = RunStore(tmp_path / "runs")
    record = _record(RunManager(store), tmp_path, "bad")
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
        store.get("missing")
    assert not store.directory.exists()



@pytest.mark.parametrize("operation", ["update", "reassign"])
def test_noop_disk_update_repairs_interrupted_move_without_rewriting(tmp_path, monkeypatch, operation):
    from kkrunner import RunState, RunFileState
    from kkrunner.runs import records

    store = RunStore(tmp_path / "runs")
    record = _record(RunManager(store), tmp_path, "recover-move")
    finished = record.update_native(records.ExecutionStatus(RunState.FINISHED, return_code=0))
    finished = finished.update_files(file_state=RunFileState.DONE)
    destination = store._path(finished)
    stranded = store._active_directory / destination.name
    original = destination.read_bytes()
    # A crash can occur after writing terminal metadata but before moving it.
    destination.rename(stranded)
    monkeypatch.setattr(records, "durable_write_json", lambda *a, **k: pytest.fail("No-op rewrote metadata"))
    if operation == "update":
        result = store.update(finished, lambda current: current)
    else:
        result = store.reassign_project(finished.id, None, expected_project_id=None)
    assert result == finished
    assert not stranded.exists()
    assert destination.read_bytes() == original
    assert store.get(finished.id) == finished


@pytest.mark.parametrize("operation", ["update", "reassign", "change"])
def test_interrupted_move_rejects_duplicate_in_other_date_shard(tmp_path, operation):
    from dataclasses import replace
    from kkrunner import RunState, RunFileState

    store = RunStore(tmp_path / "runs")
    record = _record(RunManager(store), tmp_path, "recover-duplicate")
    finished = store.update(record, lambda current: replace(
        current, state=RunState.FINISHED, file_state=RunFileState.DONE,
    ))
    destination = store._path(finished)
    stranded = store._active_directory / destination.name
    destination.rename(stranded)
    duplicate = store.directory / "2000-01-01" / destination.name
    duplicate.parent.mkdir()
    original = stranded.read_bytes()
    duplicate.write_bytes(original)

    with pytest.raises(CorruptRunRecord, match="duplicate run identity"):
        if operation == "update":
            store.update(finished, lambda current: current)
        elif operation == "reassign":
            store.reassign_project(finished.id, None, expected_project_id=None)
        else:
            store.update(finished, lambda current: replace(current, message="changed"))
    assert stranded.read_bytes() == duplicate.read_bytes() == original
    assert not destination.exists()
