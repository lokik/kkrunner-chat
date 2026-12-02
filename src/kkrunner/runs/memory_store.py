"""Process-local run registry with the same lifecycle and lock contract as RunStore."""
from __future__ import annotations

from dataclasses import replace
from threading import Lock, RLock
from weakref import WeakValueDictionary

from kkrunner.runs.records import (
    RunRecord, resolve_reference, select_history, validate_forget, validate_run_id,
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

    def save(self, record: RunRecord, *, check=None):
        from kkrunner.targets import require_persistable_target
        require_persistable_target(record.execution.target)
        record.validate_file_namespace()
        if check is not None:
            check()
        with self._lock:
            if record.id in self._records:
                raise ValueError(f"Run id {record.id!r} already exists")
            return self._write(record)

    def _update(self, record: RunRecord, updater):
        with self._lock:
            latest = self.get(record.id)
            latest = resolve_reference(latest, record)
            updated = updater(latest)
            return latest if updated is latest else self._write(updated)

    def active_records(self, *, on_error=None):
        with self._lock:
            return tuple(record for record in self._records.values() if record.is_active)

    def iter_records(self, *, on_error=None):
        with self._lock:
            return tuple(self._records.values())

    def runs(self, *, active=None, limit=None, newest=False, on_error=None):
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        if limit == 0:
            return ()
        with self._lock:
            return select_history(self._records.values(), active=active, limit=limit, newest=newest)

    def forget(self, run, *, force=False):
        if type(force) is not bool:
            raise TypeError("force must be a bool")
        run_id = run if isinstance(run, str) else run.id
        with self._lock:
            record = self.get(run_id)
            validate_forget(record, run, force=force)
            del self._records[run_id]
            return record
