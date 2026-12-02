"""Storage contract shared by disk-backed and in-process run registries."""
from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager
from typing import Callable, Iterable, Protocol

from kkrunner.runs.records import RunRecord, retain_target, validate_record_identity


class RunLock(Protocol):
    def acquire(self, *, blocking: bool = True) -> bool: ...
    def release(self) -> None: ...


class RunStoreProtocol(Protocol):
    @property
    def durable(self) -> bool: ...
    @property
    def lock_key(self) -> tuple: ...
    def submission_lock(self) -> AbstractContextManager: ...
    def observation_lock(self, run: RunRecord | str) -> RunLock: ...
    def save(self, record: RunRecord, *, check: Callable[[], None] | None = None) -> RunRecord: ...
    def get(self, run_id: str) -> RunRecord: ...
    def _update(self, record: RunRecord, updater: Callable[[RunRecord], RunRecord]) -> RunRecord: ...
    def active_records(self, *, on_error=None) -> Iterable[RunRecord]: ...
    def runs(self, *, active=None, limit=None, newest=False, on_error=None) -> tuple[RunRecord, ...]: ...
    def forget(self, run, *, force=False) -> RunRecord: ...


def store_for(run, default):
    """IDs address the default store; bound records address their own store."""
    if isinstance(run, str):
        return default
    return default if run.store is None else run.store


def resolve_record(run, default):
    """Read the latest authoritative version of an id or record."""
    store = store_for(run, default)
    if store is None:
        raise RuntimeError("No run store is configured")
    current = store.get(run if isinstance(run, str) else run.id)
    validate_record_identity(current, run)
    return retain_target(current, run)


def claim_file_ownership(record, default, *, required=True, busy_error=None):
    """Claim the store's file ownership without waiting for another client."""
    store = store_for(record, default)
    if store is None:
        raise RuntimeError("No run store is configured")
    owner = store.observation_lock(record)
    if owner.acquire(blocking=False):
        return store, owner
    if not required:
        return store, None
    if busy_error is not None:
        raise busy_error
    raise RuntimeError("A live client owns this run's files; cancel it or wait for completion")


@contextmanager
def try_file_ownership(record, default=None, *, read_busy=True, required=False, busy_error=None):
    """Read under file ownership for the duration of this operation."""
    store, owner = claim_file_ownership(record, default, required=required, busy_error=busy_error)
    try:
        latest = resolve_record(record, store) if owner is not None or read_busy else None
        yield latest, owner
    finally:
        if owner is not None:
            owner.release()
