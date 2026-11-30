"""Sync-first reservation transactions."""

from threading import get_ident

import pytest

from kkrunner import RunManager, MemoryRunStore
from kkrunner.runs.manager import DuplicateSubmissionError


def test_uncontested_reservation_never_enters_client_loop(tmp_path, monkeypatch):
    manager = RunManager(MemoryRunStore())
    record = manager.new_record(directory=tmp_path)

    def unexpected_loop(*args, **kwargs):
        pytest.fail("Uncontested reservation must run on the calling thread")

    monkeypatch.setattr("kkrunner.runs.manager.run_on_client_loop_sync", unexpected_loop)
    reserved = manager.reserve(record, preprocessing=True, recover_conflicts=True)
    assert reserved.id == record.id
    assert manager.store.get(record.id) == reserved


def test_reservation_retries_on_caller_thread_after_conflict(tmp_path, monkeypatch):
    manager = RunManager(MemoryRunStore())
    record = manager.new_record(directory=tmp_path)
    other = manager.new_record(directory=tmp_path)
    caller = get_ident()
    events = []

    def attempt():
        events.append(("attempt", get_ident()))
        if len(events) == 1:
            raise DuplicateSubmissionError(record, [(other, ())])
        assert events[1][0] == "refresh"
        return record

    def refresh(records):
        assert tuple(records) == (other,)
        assert get_ident() == caller
        events.append(("refresh", get_ident()))

    monkeypatch.setattr(manager, "_can_recover_conflict", lambda _: True)
    monkeypatch.setattr(manager, "refresh", refresh)
    assert manager._reserve_with_recovery(attempt) is record
    assert events == [("attempt", caller), ("refresh", caller), ("attempt", caller)]


def test_repeated_conflict_is_not_refreshed_twice(tmp_path, monkeypatch):
    manager = RunManager(MemoryRunStore())
    record = manager.new_record(directory=tmp_path)
    other = manager.new_record(directory=tmp_path)
    refreshed = []

    def attempt():
        raise DuplicateSubmissionError(record, [(other, ())])

    monkeypatch.setattr(manager, "_can_recover_conflict", lambda _: True)
    monkeypatch.setattr(manager, "refresh", lambda records: refreshed.extend(records))
    with pytest.raises(DuplicateSubmissionError):
        manager._reserve_with_recovery(attempt)
    assert refreshed == [other]


def test_interrupted_reservation_does_not_start_recovery(tmp_path, monkeypatch):
    manager = RunManager(MemoryRunStore())
    record = manager.new_record(directory=tmp_path)

    def interrupted(*args):
        raise KeyboardInterrupt("reservation interrupted")

    def unexpected(*args):
        pytest.fail("An interrupted reservation must not refresh history")

    monkeypatch.setattr(manager, "_check_conflicts", interrupted)
    monkeypatch.setattr(manager, "refresh", unexpected)
    with pytest.raises(KeyboardInterrupt, match="reservation interrupted"):
        manager.reserve(record, recover_conflicts=True, preprocessing=True)
    with pytest.raises(FileNotFoundError):
        manager.store.get(record.id)
