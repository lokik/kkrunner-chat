"""Process-local run registry with the same lifecycle and lock contract as RunStore."""
from __future__ import annotations

from dataclasses import replace
from heapq import nlargest, nsmallest
from operator import attrgetter
from threading import Lock, RLock
from weakref import WeakValueDictionary

from kkrunner.runs.records import (
    RunRecord, validate_forget, validate_record_identity, validate_update, validate_run_id,
)


class MemoryRunStore:
    """Track runs without writing history or coordinating with other processes."""

    durable = False

    def __init__(self):
        self._records = {}
        self._lock = RLock()
        self._observation = WeakValueDictionary()

    @property
    def lock_key(self):
        return (1, id(self))

    def submission_lock(self):
        return self._lock

    def observation_lock(self, run):
        run_id = run if isinstance(run, str) else run.id
        validate_run_id(run_id)
        with self._lock:
            lock = self._observation.get(run_id)
            if lock is None:
                lock = self._observation[run_id] = Lock()
            return lock

    def get(self, run_id):
        validate_run_id(run_id)
        with self._lock:
            try:
                return self._records[run_id]
            except KeyError:
                raise FileNotFoundError(run_id) from None

    def _write(self, record):
        if record.store is not self:
            record = replace(record, store=self)
        self._records[record.id] = record
        return record

    def save(self, record: RunRecord):
        from kkrunner.targets import require_persistable_target
        require_persistable_target(record.execution.target)
        with self._lock:
            if record.id in self._records:
                raise ValueError(f"Run id {record.id!r} already exists")
            return self._write(record)

    def update(self, record: RunRecord, updater):
        with self._lock:
            latest = self.get(record.id)
            validate_record_identity(latest, record)
            updated = updater(latest)
            if updated is latest:
                return latest
            validate_update(latest, updated)
            return self._write(updated)

    def runs(self, *, active=None, limit=None, newest=False, on_error=None):
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        if limit == 0:
            return ()
        with self._lock:
            records = self._records.values()
            if active is True or active is False:
                records = (record for record in records if record.is_active == active)
            key = attrgetter("created_at")
            if limit is None:
                return tuple(sorted(records, key=key, reverse=newest))
            select = nlargest if newest else nsmallest
            return tuple(select(limit, records, key=key))

    def forget(self, run, *, force=False):
        if type(force) is not bool:
            raise TypeError("force must be a bool")
        run_id = run if isinstance(run, str) else run.id
        with self._lock:
            record = self.get(run_id)
            validate_forget(record, run, force=force)
            del self._records[run_id]
            return record
