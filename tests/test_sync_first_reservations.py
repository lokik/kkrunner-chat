"""Sync-first reservation transactions."""

import asyncio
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


def test_sync_reservation_only_enters_loop_after_conflict(tmp_path, monkeypatch):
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

    async def refresh(records):
        assert tuple(records) == (other,)
        assert asyncio.get_running_loop().is_running()
        events.append(("refresh", get_ident()))

    monkeypatch.setattr(manager, "_can_recover_conflict", lambda _: True)
    monkeypatch.setattr(manager, "refresh_async", refresh)
    assert manager._reserve_sync(attempt) is record
    assert events[0] == ("attempt", caller)
    assert [event for event, _ in events] == ["attempt", "refresh", "attempt"]
