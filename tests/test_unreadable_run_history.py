"""A damaged historical record must not poison unrelated run history."""

from kkrunner.runs.records import RunRecord
import json

import pytest

from ._helpers import dated_id

from kkrunner import RunManager, RunStore
from kkrunner.runs import CorruptRunRecord


def _record(manager, tmp_path, run_id):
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
    good = _record(manager, tmp_path, "good")
    bad = _record(manager, tmp_path, "bad")
    path = _corrupt_state(store, bad)
    original = path.read_bytes()

    with pytest.raises(CorruptRunRecord, match="not a valid RunState"):
        store.runs()
    with pytest.raises(CorruptRunRecord, match="not a valid RunState"):
        store.get(bad.id)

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


@pytest.mark.parametrize("newest", [False, True])
@pytest.mark.parametrize("active", [None, False])
@pytest.mark.parametrize("different", [False, True])
def test_duplicate_identity_is_corrupt_and_only_explicit_tolerant_listing_skips_it(tmp_path, newest, active, different):
    from kkrunner import RunState, RunFileState
    from dataclasses import replace

    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = _record(manager, tmp_path, "duplicate")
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
    good = _record(manager, tmp_path, "good")
    good = store.update(good, lambda current: replace(current, state=RunState.FINISHED, file_state=RunFileState.DONE))
    for operation in (lambda: store.get(record.id), lambda: store.update(record, lambda _: finished),
                      lambda: store.runs(active=active, newest=newest)):
        with pytest.raises(CorruptRunRecord, match="duplicate run identity"):
            operation()
    errors = []
    assert store.runs(active=active, newest=newest, on_error=errors.append) == (good,)
    assert len(errors) == 1
    assert (historical.read_bytes(), stranded.read_bytes()) == original


def test_reactivating_historical_record_does_not_scan_date_shards(tmp_path, monkeypatch):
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
    assert not scans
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
        store.get(dated_id("missing"))
    assert not store.directory.exists()
