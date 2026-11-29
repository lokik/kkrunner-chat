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
    scans = []
    directories = store._day_directories

    def counted():
        scans.append(True)
        yield from directories()

    monkeypatch.setattr(store, "_day_directories", counted)
    retry = store.update(finished, lambda current: replace(
        current, file_state=RunFileState.COLLECTING,
    ))
    assert len(scans) == 1
    assert retry.is_active
    assert not historical_path.exists()
    assert store.get(retry.id) == retry
    assert store.runs(active=True) == (retry,)
