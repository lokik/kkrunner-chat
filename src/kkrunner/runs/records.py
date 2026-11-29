"""Validated run identity and its crash-durable, atomic store."""

from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
from uuid import uuid4
from pathlib import Path
from threading import RLock
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from kkrunner.runs.stores import RunStoreProtocol

from kkrunner.files.manifest import FileManifest
from kkrunner.execution import FailurePhase, RunFileState, RunState
from kkrunner.runs.metadata import freeze_metadata
from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
from kkrunner.backends.config import BackendConfig
from kkrunner.targets import LocalTarget
from kkrunner.support.durability import (
    durable_mkdir, durable_replace, durable_unlink, durable_write_json, durable_write_text,
)
from kkrunner.support.file_locks import FileLock

_RUN_RECORD_SCHEMA_VERSION = 2


class ActiveRunDeletionError(RuntimeError):
    """Removing active history requires an explicit dangerous override."""


class CorruptRunRecord(RuntimeError):
    """A persisted run record cannot be decoded or validated."""

    def __init__(self, path, message):
        self.path = Path(path)
        super().__init__(f"Corrupt run record {self.path}: {message}")


def validate_run_id(run_id):
    if (
        not isinstance(run_id, str)
        or not run_id
        or run_id in (".", "..")
        or any(c in run_id for c in ("/", "\\", "\x00"))
    ):
        raise ValueError("Run id must be a nonempty filename component")

@dataclass(frozen=True)
class RunRecord:
    """Single durable identity, file manifest and lifecycle of one calculation."""

    id: str
    state: RunState
    created_at: str
    updated_at: str
    execution: ExecutionMetadata
    files: FileManifest
    file_state: RunFileState
    file_failure_phase: Optional[FailurePhase] = None
    file_message: Optional[str] = None
    finished_at: Optional[str] = None
    return_code: Optional[int] = None
    message: Optional[str] = None
    failure_phase: Optional[FailurePhase] = None
    schema_version: int = _RUN_RECORD_SCHEMA_VERSION
    project_id: Optional[str] = None
    metadata: dict = field(default_factory=dict)
    processing_required: bool = False
    # Native execution lifetime, independent of the store and observation.
    detached: bool = False
    # Runtime owner, not part of record identity or serialized data.
    store: Optional[RunStoreProtocol] = field(default=None, compare=False, repr=False)

    @classmethod
    def new(
        cls,
        *,
        directory,
        target=None,
        backend=None,
        remote_directory=None,
        files=None,
        run_id=None,
        project_id=None,
        metadata=None,
        processing_required=False,
        submission_key=None,
        detached=False,
        store=None,
    ):
        """Construct an unreserved record without consulting any store."""
        now = datetime.now(timezone.utc).isoformat()
        local = os.path.abspath(os.fspath(directory))
        return cls(
            id=run_id or uuid4().hex,
            state=RunState.NEW,
            file_state=RunFileState.NEW,
            created_at=now,
            updated_at=now,
            metadata={} if metadata is None else metadata,
            processing_required=processing_required,
            execution=ExecutionMetadata(
                LocalTarget() if target is None else target,
                WorkingDirectory(local, remote_directory),
                submission_key=submission_key,
                backend=backend or BackendConfig(),
            ),
            files=files if files is not None else FileManifest(),
            project_id=project_id,
            detached=detached,
            store=store,
        )

    def __post_init__(self):
        validate_run_id(self.id)
        for name in ("created_at", "updated_at", "finished_at"):
            value = getattr(self, name)
            if value is None and name == "finished_at":
                continue
            if not isinstance(value, str):
                raise TypeError(f"{name} must be an ISO timestamp")
            try:
                datetime.fromisoformat(value)
            except ValueError as exc:
                raise ValueError(f"Invalid {name} timestamp: {value!r}") from exc
        if self.return_code is not None and type(self.return_code) is not int:
            raise TypeError("return_code must be an integer or None")
        if self.message is not None and not isinstance(self.message, str):
            raise TypeError("message must be a string or None")
        object.__setattr__(self, "metadata", freeze_metadata(self.metadata))
        if type(self.detached) is not bool:
            raise TypeError("detached must be a bool")
        if type(self.processing_required) is not bool:
            raise TypeError("processing_required must be a bool")
        if self.project_id is not None:
            object.__setattr__(self, "project_id", str(self.project_id))
        if isinstance(self.execution, dict):
            execution = dict(self.execution)
            # The version-1 JSON field is independent of the Python attribute name.
            if "transport" in execution:
                if "target" in execution:
                    raise ValueError("Duplicate execution target declaration")
                execution["target"] = execution.pop("transport")
            object.__setattr__(self, "execution", ExecutionMetadata(**execution))
        if isinstance(self.files, dict):
            object.__setattr__(self, "files", FileManifest(**self.files))
        if not isinstance(self.execution, ExecutionMetadata):
            raise TypeError("execution must be ExecutionMetadata")
        if not isinstance(self.files, FileManifest):
            raise TypeError("files must describe a FileManifest")
        if not isinstance(self.state, RunState):
            object.__setattr__(self, "state", RunState(self.state))
        object.__setattr__(self, "file_state", RunFileState(self.file_state))
        if self.file_message is not None and not isinstance(self.file_message, str):
            raise TypeError("file_message must be a string or None")
        for name in ("failure_phase", "file_failure_phase"):
            phase = getattr(self, name)
            if phase is not None:
                object.__setattr__(self, name, FailurePhase(phase))
        if type(self.schema_version) is not int or self.schema_version != _RUN_RECORD_SCHEMA_VERSION:
            raise ValueError(f"unsupported schema version {self.schema_version}; expected {_RUN_RECORD_SCHEMA_VERSION}")


    @property
    def is_active(self):
        """The record still owns a calculation/file reservation."""
        return not self.file_state.is_terminal

    @property
    def key(self):
        """Process-local identity, including the owning storage namespace."""
        return (None if self.store is None else self.store.lock_key, self.id)

    def to_dict(self):
        """Serialize the record without its runtime store reference."""
        data = {item.name: getattr(self, item.name) for item in fields(self)
                if item.name != "store"}
        execution = self.execution
        data["execution"] = {
            "transport": execution.target.to_dict(),
            "directory": asdict(execution.directory),
            "backend": asdict(execution.backend),
            "backend_id": execution.backend_id,
            "submission_key": execution.submission_key,
        }
        data["files"] = asdict(
            self.files,
            dict_factory=lambda items: {
                key: os.fspath(value) if isinstance(value, os.PathLike) else value
                for key, value in items
            },
        )
        return data


def validate_record_identity(current, reference):
    """Reject a stale reference to a different incarnation of the same run ID."""
    if not isinstance(reference, str) and current.created_at != reference.created_at:
        raise ValueError("Run id already belongs to a different persistent identity")


def validate_forget(current, reference, *, force):
    """Apply identical deletion policy to records from either store."""
    validate_record_identity(current, reference)
    if current.is_active and not force:
        raise ActiveRunDeletionError(
            f"Run {current.id!r} is {current.state.value}; its process may "
            "still be active. Use force=True to forget it without "
            "stopping the execution."
        )


def validate_update(latest, updated):
    """Enforce the same immutable identity rules in every store."""
    if (
        updated.id != latest.id
        or updated.created_at != latest.created_at
        or updated.metadata != latest.metadata
        or updated.processing_required != latest.processing_required
        or updated.project_id != latest.project_id
        or updated.detached != latest.detached
    ):
        raise ValueError("Run update cannot change persistent identity or metadata")
    if (updated.execution.target != latest.execution.target
            or updated.execution.backend != latest.execution.backend):
        raise ValueError("Execution target and backend configuration cannot change")
    if updated.execution.submission_key != latest.execution.submission_key:
        raise ValueError("Submission key cannot change")
    if latest.execution.backend_id is not None and updated.execution.backend_id != latest.execution.backend_id:
        raise ValueError("Backend identity cannot change")


class RunStore:
    """Active records and date-sharded terminal history, with one file per run."""

    durable = True

    def __init__(self, directory=None):
        """Store runs in an explicit directory or the default user state directory."""
        if directory is None:
            root = os.environ.get("XDG_STATE_HOME") or (Path.home() / ".local" / "state")
            directory = Path(root) / "kkrunner" / "runs"
        self.directory = Path(directory).expanduser().resolve()
        self._lock = RLock()

    @property
    def lock_key(self):
        # Distinct objects for the same directory share a submission lock.
        return (0, str(self.directory))

    @staticmethod
    def _bucket(created_at):
        try:
            return datetime.fromisoformat(created_at).date().isoformat()
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid run creation timestamp: {created_at!r}") from exc

    @property
    def _active_directory(self):
        return self.directory / "active"

    @property
    def _layout_marker(self):
        return self.directory / ".active-layout"

    def _ensure_layout(self):
        if not self._layout_marker.is_file():
            with self.submission_lock():
                pass

    def _path(self, record):
        directory = (self.directory / self._bucket(record.created_at)
                     if not record.is_active else self._active_directory)
        return directory / f"{record.id}.json"

    def _move_record(self, source, destination):
        if destination.exists():
            raise CorruptRunRecord(destination, "duplicate run identity across date shards")
        durable_mkdir(destination.parent, parents=True, exist_ok=True, mode=0o700)
        durable_replace(source, destination)

    def _run_lock_path(self, run_id):
        validate_run_id(run_id)
        return self.directory / ".locks" / f"{run_id}.lock"

    def _path_for_id(self, run_id, *, check_history=False):
        validate_run_id(run_id)
        filename = f"{run_id}.json"
        active = self._active_directory / filename
        active_exists = active.is_file()
        if active_exists and not check_history:
            return active
        paths = [folder / filename for folder in self._day_directories()
                 if (folder / filename).is_file()]
        if active_exists:
            paths.append(active)
        if not paths:
            raise FileNotFoundError(run_id)
        if len(paths) != 1:
            raise CorruptRunRecord(active if active_exists else max(paths),
                                   "duplicate run identity across date shards")
        return paths[0]

    def observation_lock(self, record):
        """Own client file access from reservation through final resource cleanup.

        After client death the operating system releases the lock, permitting
        independent recovery. This is not a native execution lock.
        """
        return FileLock(self._run_lock_path(record.id).with_suffix(".observation.lock"))

    def _decode(self, path):
        try:
            with path.open() as file:
                data = json.load(file)
            if not isinstance(data, dict):
                raise TypeError("Run record must be a JSON object")
            version = data.get("schema_version")
            if version != _RUN_RECORD_SCHEMA_VERSION:
                raise ValueError(
                    f"unsupported schema version {version!r}; expected {_RUN_RECORD_SCHEMA_VERSION}. "
                    "Finish or recover existing runs with their original KKRunner version, "
                    "then explicitly archive the old store or select a new empty store."
                )
            record = RunRecord(**data, store=self)
            if record.id != path.stem or (
                path.parent.name != "active"
                and RunStore._bucket(record.created_at) != path.parent.name
            ):
                raise ValueError("Run identity does not match its persistent location")
            if record.is_active and path.parent.name != "active":
                raise ValueError("Active run in dated history; finish or recover it using its original KKRunner version")
            return record
        except CorruptRunRecord:
            raise
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError, ValueError, KeyError) as exc:
            raise CorruptRunRecord(path, str(exc)) from exc

    @staticmethod
    def _json_default(value):
        if isinstance(value, os.PathLike):
            return os.fspath(value)
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

    def _finish_move(self, record, path):
        destination = self._path(record)
        if path != destination:
            self._move_record(path, destination)

    def _write_unlocked(self, record, *, previous_path=None):
        destination = self._path(record)
        path = destination
        if previous_path is not None and previous_path != destination:
            # Check before publishing any new state, not only before moving
            # the already-updated record into history.
            self._path_for_id(record.id, check_history=True)
            if not record.is_active:
                # Publish terminal state before removing the active entry.
                # A crash can leave a terminal record in active/, never an
                # active reservation hidden in the dated history.
                path = previous_path
            else:
                # Move the old terminal record before publishing active state.
                self._move_record(previous_path, destination)
        durable_mkdir(path.parent, parents=True, exist_ok=True, mode=0o700)
        if record.store is not self:
            record = replace(record, store=self)
        durable_write_json(
            path,
            record.to_dict(),
            mode=0o600,
            sort_keys=True,
            default=self._json_default,
        )
        self._finish_move(record, path)
        return record

    @contextmanager
    def submission_lock(self):
        durable_mkdir(self.directory, parents=True, exist_ok=True, mode=0o700)
        with self._lock, FileLock(self.directory / ".submit.lock"):
            if not self._layout_marker.is_file():
                if any(self._day_directories()):
                    raise CorruptRunRecord(
                        self.directory, "Unsupported unmarked run store; finish or recover existing "
                        "runs with their original KKRunner version and archive the old store",
                    )
                durable_write_text(self._layout_marker, "1\n", mode=0o600)
            yield

    def save(self, record: RunRecord):
        """Create a new record; existing records can change only through update()."""
        self._ensure_layout()
        with self._lock, FileLock(self._run_lock_path(record.id)):
            try:
                self._path_for_id(record.id)
            except FileNotFoundError:
                return self._write_unlocked(record)
            raise ValueError(f"Run id {record.id!r} already exists")

    def update(self, record: RunRecord, updater):
        """Update an existing record; a missing record is never recreated."""
        self._ensure_layout()
        with self._lock, FileLock(self._run_lock_path(record.id)):
            previous_path = self._path_for_id(record.id)
            latest = self._decode(previous_path)
            validate_record_identity(latest, record)
            updated = updater(latest)
            validate_update(latest, updated)
            if updated is latest:
                self._finish_move(latest, previous_path)
                return latest
            return self._write_unlocked(updated, previous_path=previous_path)

    def reassign_project(
        self, run_id: str, project_id: str | None, *, expected_project_id: str | None,
    ) -> RunRecord:
        """Explicitly change a run's project without touching execution or files.

        Ordinary lifecycle updates intentionally cannot modify project_id. This
        administrative operation has its own lock and checks the previous
        association to prevent an outdated project browser from overwriting a
        concurrent reassignment. The owning ProjectRepository validates the
        destination and serializes reassignment against project deletion.
        """
        self._ensure_layout()
        with self._lock, FileLock(self._run_lock_path(run_id)):
            previous_path = self._path_for_id(run_id)
            current = self._decode(previous_path)
            if current.project_id != expected_project_id:
                raise ValueError(f"Run {run_id!r} belongs to a different project now")
            if current.project_id == project_id:
                self._finish_move(current, previous_path)
                return current
            return self._write_unlocked(replace(current, project_id=project_id),
                                        previous_path=previous_path)

    def forget(self, run, *, force=False):
        """Forget persisted metadata, never the running process or result files.

        Active or unknown jobs require force=True. Updates never recreate missing records.
        """
        with self.submission_lock():
            return self.forget_under_submission_lock(run, force=force)

    def forget_under_submission_lock(self, run, *, force=False):
        """Forget a run while the caller holds this store's submission lock.

        Project deletion already holds the lock for the entire project/history
        operation. Reuse normal record deletion without reacquiring that lock.
        """
        if type(force) is not bool:
            raise TypeError("force must be a bool")
        run_id = run if isinstance(run, str) else run.id
        with self._lock, FileLock(self._run_lock_path(run_id)):
            path = self._path_for_id(run_id, check_history=True)
            record = self._decode(path)
            validate_forget(record, run, force=force)
            durable_unlink(path)
            return record

    def get(self, run_id):
        return self._read_record(run_id)

    def _read_record(self, run_id, *, check_history=False):
        validate_run_id(run_id)
        if not self.directory.is_dir():
            raise FileNotFoundError(run_id)
        # A record may move between namespaces during a lifecycle update.
        # Reuse the per-ID lock so lookup and read see one location.
        with self._lock, FileLock(self._run_lock_path(run_id)):
            return self._decode(self._path_for_id(run_id, check_history=check_history))

    def _day_directories(self):
        if self.directory.is_dir():
            for path in self.directory.iterdir():
                if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", path.name) and path.is_dir():
                    yield path

    def _records_in_directory(self, directory, *, on_error=None):
        records = []
        for path in directory.glob("*.json"):
            try:
                records.append(self._decode(path))
            except FileNotFoundError:
                # A scoped reservation or forgotten record can disappear
                # between directory enumeration and opening the file.
                continue
            except CorruptRunRecord as exc:
                if on_error is None:
                    raise
                on_error(exc)
        return records

    def runs(self, *, active=None, limit=None, newest=False, on_error=None):
        """List run history.

        Strict by default: an invalid record raises CorruptRunRecord. History
        viewers may supply on_error(exception) to report and skip individual
        unreadable records while preserving their files unchanged. Safety-
        critical consumers (e.g. submission conflict checks) stay strict.
        """
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        if limit == 0:
            return ()

        if active is True and self.directory.is_dir():
            self._ensure_layout()
        with self._lock:
            if active is True:
                records = sorted(
                    (record for record in self._records_in_directory(
                        self._active_directory, on_error=on_error,
                    ) if record.is_active),
                    key=lambda record: record.created_at, reverse=newest,
                )
                return tuple(records[:limit])

            # Terminal entries can remain in active/ after an interrupted move.
            # Merge both namespaces by creation date, retaining the existing
            # limit optimization for dated history.
            by_day = {}
            for record in self._records_in_directory(
                self._active_directory, on_error=on_error,
            ):
                by_day.setdefault(self._bucket(record.created_at), []).append(record)
            days = {day.name: day for day in self._day_directories()}
            records = []
            seen = set()
            for name in sorted(days.keys() | by_day.keys(), reverse=newest):
                entries = {record.id: record for record in by_day.get(name, ())}
                if name in days:
                    for record in self._records_in_directory(
                        days[name], on_error=on_error,
                    ):
                        if record.id not in entries:
                            entries[record.id] = record
                            continue
                        # The active snapshot preceded the dated snapshot.
                        # Resolve a moving record before applying the state
                        # filter or returning it, not after discarding its
                        # second (potentially terminal) observation.
                        try:
                            entries[record.id] = self._read_record(record.id, check_history=True)
                        except FileNotFoundError:
                            del entries[record.id]
                        except CorruptRunRecord as exc:
                            if on_error is None:
                                raise
                            on_error(exc)
                for record in sorted(entries.values(), key=lambda item: item.created_at, reverse=newest):
                    # An identity repeated across different date shards is
                    # invalid. Check the current persisted locations.
                    if record.id in seen:
                        try:
                            self._read_record(record.id, check_history=True)
                        except FileNotFoundError:
                            pass
                        except CorruptRunRecord as exc:
                            if on_error is None:
                                raise
                            on_error(exc)
                        continue
                    seen.add(record.id)
                    if active is False and record.is_active:
                        continue
                    records.append(record)
                    if limit is not None and len(records) >= limit:
                        return tuple(records)
            return tuple(records)
