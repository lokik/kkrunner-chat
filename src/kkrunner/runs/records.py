"""Validated run identity and its crash-durable, atomic store."""

from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import date, datetime, timezone
from uuid import uuid4
from heapq import nlargest, nsmallest
from pathlib import Path
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from kkrunner.runs.stores import RunStoreProtocol

from kkrunner.files.manifest import FileManifest
from kkrunner.files.paths import is_canonical_path
from kkrunner.execution import ExecutionStatus, FailurePhase, NO_EXECUTION_FAILURES, RunFileState, RunState, merge_terminal_outcome
from kkrunner.runs.metadata import freeze_metadata
from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
from kkrunner.support.durability import (
    durable_mkdir, durable_replace, durable_unlink, durable_write_json, durable_write_text,
)
from kkrunner.support.file_locks import FileLock

_RUN_RECORD_SCHEMA_VERSION = 26


class ActiveRunDeletionError(RuntimeError):
    """Removing active history requires an explicit dangerous override."""


class CorruptRunRecord(RuntimeError):
    """A persisted run record cannot be decoded or validated."""

    def __init__(self, path, message, *, store=None):
        self.store = store
        self.path = Path(path)
        self.key = ("corrupt-record", self.path)
        super().__init__(f"Corrupt run record {self.path}: {message}")


def _run_day(run_id):
    return f"{run_id[:4]}-{run_id[4:6]}-{run_id[6:8]}"


def validate_run_id(run_id):
    """Validate an external ID and return its date shard."""
    if not isinstance(run_id, str) or not re.fullmatch(r"[0-9]{8}-[A-Za-z0-9_-]+", run_id):
        raise ValueError("Run id must be a dated filename component (YYYYMMDD-<suffix>)")
    return date.fromisoformat(_run_day(run_id)).isoformat()


@dataclass(frozen=True)
class RunRecord:
    """Typed calculation snapshot; create with new() or decode with from_dict()."""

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
    project_id: Optional[str] = None
    metadata: dict = field(default_factory=dict)
    processing_required: bool = False
    # Native execution lifetime, independent of the store and observation.
    detached: bool = False
    # Runtime owner, not part of record identity or serialized data.
    store: Optional[RunStoreProtocol] = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "metadata", freeze_metadata(self.metadata))

    def validate_file_namespace(self):
        """Validate the stored namespace structurally, without filesystem I/O."""
        target = self.execution.target
        if target.is_local or not target.available:
            return
        mapping = self.files.mapping
        if (mapping is None or not is_canonical_path(mapping.local_root)
                or not is_canonical_path(mapping.remote_root, remote=True)
                or not is_canonical_path(self.execution.directory.remote, remote=True)):
            raise ValueError("Remote reservation requires a committed file mapping and working directory")

    @classmethod
    def from_dict(cls, data, *, store=None):
        """Decode current persisted history before constructing typed runtime data."""
        if not isinstance(data, dict):
            raise TypeError("Run record must be a JSON object")
        version = data.get("schema_version")
        if type(version) is not int or version != _RUN_RECORD_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported schema version {version!r}; expected {_RUN_RECORD_SCHEMA_VERSION}. "
                "Finish or recover existing runs with their original KKRunner version, "
                "then explicitly archive the old store or select a new empty store."
            )
        if not isinstance(data["files"], dict):
            raise TypeError("Run files must be a JSON object")
        data = dict(data)
        del data["schema_version"]
        data["execution"] = ExecutionMetadata.from_dict(data["execution"])
        data["files"] = FileManifest.from_dict(data["files"])
        data["state"] = RunState(data["state"])
        data["file_state"] = RunFileState(data["file_state"])
        for name in ("failure_phase", "file_failure_phase"):
            if data.get(name) is not None:
                data[name] = FailurePhase(data[name])
        record = cls(**data, store=store)
        day = validate_run_id(record.id)
        for name in ("created_at", "updated_at", "finished_at"):
            value = getattr(record, name)
            if value is None and name == "finished_at":
                continue
            if not isinstance(value, str):
                raise TypeError(f"{name} must be an ISO timestamp")
            try:
                timestamp = datetime.fromisoformat(value)
            except ValueError as exc:
                raise ValueError(f"Invalid {name} timestamp: {value!r}") from exc
            if name == "created_at" and timestamp.date().isoformat() != day:
                raise ValueError("Run id date must match created_at")
        if record.return_code is not None and type(record.return_code) is not int:
            raise TypeError("return_code must be an integer or None")
        if record.message is not None and not isinstance(record.message, str):
            raise TypeError("message must be a string or None")
        if type(record.detached) is not bool:
            raise TypeError("detached must be a bool")
        if type(record.processing_required) is not bool:
            raise TypeError("processing_required must be a bool")
        if record.file_message is not None and not isinstance(record.file_message, str):
            raise TypeError("file_message must be a string or None")
        if record.project_id is not None and not isinstance(record.project_id, str):
            raise TypeError("project_id must be a string or None")
        record.validate_file_namespace()
        return record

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
        from kkrunner.backends.config import BackendConfig
        from kkrunner.targets import LocalTarget

        now = _now()
        if run_id is not None and validate_run_id(run_id) != now[:10]:
            raise ValueError("Run id date must match created_at")
        if type(detached) is not bool or type(processing_required) is not bool:
            raise TypeError("detached and processing_required must be bool")
        if submission_key is not None and (not isinstance(submission_key, str) or not submission_key):
            raise ValueError("submission_key must be a nonempty string or None")
        if isinstance(directory, WorkingDirectory):
            if remote_directory is not None:
                raise ValueError("Remote directory is already supplied by WorkingDirectory")
        else:
            directory = WorkingDirectory.from_path(directory, remote_directory)
        return cls(
            id=run_id if run_id is not None else f"{now[:10].replace('-', '')}-{uuid4().hex}",
            state=RunState.NEW,
            file_state=RunFileState.NEW,
            created_at=now,
            updated_at=now,
            metadata={} if metadata is None else metadata,
            processing_required=processing_required,
            execution=ExecutionMetadata(
                LocalTarget() if target is None else target,
                directory,
                submission_key=submission_key,
                backend=backend or BackendConfig(),
            ),
            files=files if files is not None else FileManifest(),
            project_id=None if project_id is None else str(project_id),
            detached=detached,
            store=store,
        )

    def _update(self, updater):
        """Apply a trusted lifecycle transition locally or in the owning store."""
        return updater(self) if self.store is None else self.store._update(self, updater)

    def update_native(self, status, *, before=None, backend_id=None, recover_unobserved=False):
        """Merge native facts; a file owner may recover unobserved publication best effort."""
        observed = self if before is None else before

        def update(latest):
            changes = _native_changes(observed, latest, status, backend_id=backend_id)
            if "state" not in changes:
                # Identity-only or stale replies cannot decide producer publication.
                return _changed_record(latest, **changes)
            native = changes["state"]
            if (latest.state == RunState.NEW and native == RunState.CANCELLED
                    and latest.file_state == RunFileState.NEW
                    and latest.execution.backend_id is None and backend_id is None):
                # No producer or staging owner exists. Settle unused declarations
                # directly rather than pretending output has been published.
                changes.update(latest.collection_fields(skip=True))
            elif latest.file_state in (RunFileState.NEW, RunFileState.WAITING):
                # The producer supplied its final decision, not a file plan.
                # Discovery and collection retain the same file reservation.
                if native.is_terminal:
                    if status.publication_observed or (recover_unobserved and status.output_pending is None):
                        changes.update(
                            file_state=RunFileState.DISCOVERING,
                            file_failure_phase=FailurePhase.OUTPUT if status.file_error is not None else None,
                            file_message=status.file_error,
                        )
                    elif status.output_pending is not False:
                        changes.update(file_state=RunFileState.WAITING,
                                       file_failure_phase=None, file_message=None)
                elif (status.file_error is not None or (
                    native in (RunState.QUEUED, RunState.RUNNING) and latest.file_failure_phase == FailurePhase.OUTPUT
                )):
                    # Only actual producer observations supersede an output diagnostic.
                    changes.update(file_failure_phase=FailurePhase.OUTPUT if status.file_error is not None else None,
                                   file_message=status.file_error)
            return _changed_record(latest, **changes)

        return self._update(update)

    def observation_lost(self, status=None, *, message=None, before=None, backend_id=None):
        """Merge the last facts when observation ends without confirmed termination."""
        if self.state.is_terminal:
            return self if status is None else self.update_native(status, before=before)
        return self.update_native(ExecutionStatus(
            RunState.SUBMITTING if self.submission_recovery_pending and backend_id is None else RunState.UNKNOWN,
            return_code=None if status is None else status.return_code,
            message=message if status is None else status.message or "Observation ended without terminal backend status",
            file_error=None if status is None else status.file_error,
        ), before=before, backend_id=backend_id)

    @property
    def submission_recovery_pending(self):
        return self.state == RunState.SUBMITTING and self.execution.backend_id is None

    @property
    def native_observation_pending(self):
        """Whether native exit or producer publication is still unconfirmed."""
        return not self.state.is_terminal or self.file_state in (RunFileState.NEW, RunFileState.WAITING)

    @property
    def native_status_queryable(self):
        return (self.native_observation_pending and self.execution.available
                and self.execution.backend_id is not None
                and self.file_state not in (RunFileState.PREPROCESSING, RunFileState.READY, RunFileState.POSTPROCESSING))

    @property
    def file_completion_pending(self):
        return self.state.is_terminal and (
            self.file_state.is_finalizing or (
                self.state == RunState.CANCELLED
                and self.file_state in (RunFileState.READY, RunFileState.POSTPROCESSING)
            )
        )

    def collection_retry_required(self):
        """For an explicit request without pending completion, decide whether to reopen files."""
        if self.file_state == RunFileState.DONE or self.files.outputs.captured_at is not None:
            return False
        if self.file_state == RunFileState.FAILED:
            return True
        if not self.state.is_terminal:
            raise ValueError("File collection requires a confirmed exit")
        raise ValueError("Backend output has not been confirmed ready for collection")

    def collection_fields(self, *, files=None, collection_error=None, skip=False, preprocessing_error=None):
        """Classify collection evidence or settle outputs without a producer."""
        producer_error = self.file_message if not skip and self.file_failure_phase == FailurePhase.OUTPUT else None
        settle_failed = files is None or collection_error is None or producer_error is not None
        files = self.files if files is None else files
        skip = skip or (producer_error is None and collection_error is None and self.failure_phase in NO_EXECUTION_FAILURES)
        if skip:
            files = files.with_outputs(files.outputs.publish_results(pending=("skipped", None)))
        if preprocessing_error is not None:
            phase, message = FailurePhase.PREPROCESSING, preprocessing_error
        elif producer_error is not None:
            phase, message = FailurePhase.OUTPUT, producer_error
        elif collection_error is not None or (failed := files.outputs.first_failed_file):
            from kkrunner.files.transport import requires_file_transfer

            phase = (FailurePhase.DISCOVERY if not skip and self.file_state == RunFileState.DISCOVERING
                     else FailurePhase.DOWNLOAD if requires_file_transfer(self.execution.target, shared_filesystem=files.shared_filesystem)
                     else FailurePhase.FILES)
            message = str(collection_error) if collection_error is not None else (failed.availability_message or "File collection failed")
        elif skip or files.outputs.captured_at is not None:
            return dict(files=files, file_state=RunFileState.DONE if skip else RunFileState.READY,
                        file_failure_phase=None, file_message=None)
        else:
            return None
        if not skip and settle_failed:
            files = files.with_outputs(files.outputs.publish_results(pending=("failed", message)))
        return dict(files=files, file_state=RunFileState.FAILED, file_failure_phase=phase, file_message=message)

    def update_files(self, *, files=None, file_state=None, file_failure_phase=None,
                     file_message=None):
        """Publish the complete file snapshot produced under exclusive file ownership.

        The caller derives it from the current owned manifest (or prepares
        the initial submission). Native observations may update independently.
        Once captured, file evidence is immutable; historical restoration
        updates availability separately under its own ownership.
        """
        return self._update(lambda latest: latest._with_files(
            files=None if files is self.files else files, file_state=file_state,
            file_failure_phase=file_failure_phase, file_message=file_message,
        ))

    def _with_files(self, *, files=None, file_state=None, file_failure_phase=None,
                    file_message=None):
        """Compute the file transition without publishing it."""
        changes = {}
        if file_state == RunFileState.COLLECTING and self.file_state == RunFileState.FAILED:
            if not self.state.is_terminal or not self.execution.target.available:
                raise ValueError("File collection requires a confirmed exit and an available target")
            if self.file_failure_phase == FailurePhase.DISCOVERY:
                raise ValueError("Result discovery failed; there is no download plan to retry")
            if (self.file_failure_phase != FailurePhase.DOWNLOAD
                    or self.files.outputs.captured_at is not None):
                raise ValueError("Only failed downloads of ended jobs can be retried")
            files = self.files.with_outputs(self.files.outputs.publish_results(retry_failed=True))
        if files is not None and self.files.outputs.captured_at is None:
            if self.store is not None and (files.mapping, files.input_sync, files.output_sync) != (
                    self.files.mapping, self.files.input_sync, self.files.output_sync):
                raise ValueError("Reserved filesystem namespace and synchronization policy cannot change")
            changes["files"] = files
        if file_state is not None:
            if file_state == RunFileState.POSTPROCESSING:
                if not self.processing_required or not self.state.is_terminal:
                    raise ValueError("Processing requires an ended calculation and a declared processor")
                if not (self.file_state in (RunFileState.READY, RunFileState.POSTPROCESSING)
                        or (self.file_state == RunFileState.FAILED
                            and self.file_failure_phase == FailurePhase.POSTPROCESSING)):
                    raise ValueError("Only ready, failed or interrupted postprocessing can be retried")
                if self.files.outputs.captured_at is None:
                    raise ValueError("Postprocessing requires captured files")
            if (file_state in (RunFileState.READY, RunFileState.POSTPROCESSING)
                    and (not self.processing_required or self.state == RunState.CANCELLED)):
                # Decide cancellation against the latest native facts.
                file_state = RunFileState.DONE
            changes.update(file_state=file_state, file_failure_phase=file_failure_phase,
                           file_message=file_message)
        return _changed_record(self, **changes)

    def begin_submission(self):
        """Publish the irreversible submission boundary, locally or in history."""
        def begin(latest):
            if latest.file_state != RunFileState.PREPROCESSING or latest.state != RunState.NEW:
                raise ValueError("Run is not preprocessing")
            return _changed_record(latest, state=RunState.SUBMITTING,
                                   file_state=RunFileState.WAITING)

        return self._update(begin)

    @property
    def is_active(self):
        """Whether the file lifecycle is unfinished, independently of storage."""
        return not self.file_state.is_terminal

    @property
    def requires_file_digests(self):
        """Recorded history requires content identity beyond live metadata checks."""
        return self.store is not None

    @property
    def durable(self):
        """Whether the owning history requires durable file publication."""
        return self.store is not None and self.store.durable

    @property
    def key(self):
        """Process-local identity, including the owning storage namespace."""
        return (None if self.store is None else self.store.lock_key, self.id)

    def to_dict(self):
        """Serialize the record without its runtime store reference."""
        from kkrunner.targets import target_to_dict
        data = {item.name: getattr(self, item.name) for item in fields(self)
                if item.name != "store"}
        data["schema_version"] = _RUN_RECORD_SCHEMA_VERSION
        execution = self.execution
        data["execution"] = {
            "transport": target_to_dict(execution.target),
            "directory": asdict(execution.directory),
            "backend": asdict(execution.backend),
            "backend_id": execution.backend_id,
            "submission_key": execution.submission_key,
        }
        data["files"] = asdict(self.files)
        return data


def _now():
    return datetime.now(timezone.utc).isoformat()


def _has_record_changes(record, changes):
    # File publication uses the manifest's object identity: FileVersion
    # content equality intentionally ignores refreshed fingerprints.
    return any((previous := getattr(record, key)) is not value
               and (key == "files" or previous != value)
               for key, value in changes.items())


def _changed_record(record, **changes):
    if not _has_record_changes(record, changes):
        return record
    now = _now()
    if (state := changes.get("file_state")) is not None and state.is_terminal != record.file_state.is_terminal:
        changes["finished_at"] = now if state.is_terminal else None
    return replace(record, updated_at=now, **changes)


def _native_changes(record, latest, status, *, backend_id=None):
    """Merge a possibly stale observation, independently of file ownership."""
    changes = {}
    if backend_id is not None:
        # Acceptance changes only the identity on the authoritative binding.
        changes["execution"] = latest.execution.submitted(backend_id)
    if status is None:
        return changes
    requested = status.state
    if not requested.is_terminal and (
        latest.execution.backend_id != record.execution.backend_id
        or latest.state != record.state
        or latest.return_code != record.return_code
        or latest.failure_phase != record.failure_phase
        or latest.message != record.message
        or (latest.state not in (RunState.NEW, RunState.SUBMITTING)
            and requested in (RunState.NEW, RunState.SUBMITTING))
    ):
        return changes

    if latest.state.is_terminal:
        native, code = merge_terminal_outcome(
            latest.state, latest.return_code, requested, status.return_code,
        )
    else:
        # A scheduler may legitimately requeue a running calculation.
        native = requested
        code = latest.return_code if status.return_code is None else status.return_code
    changes.update(state=native, return_code=code)
    if native == requested:
        refined = (not latest.state.is_terminal or native != latest.state
                   or (latest.return_code is None and status.return_code is not None))
        if refined or latest.message is None:
            changes["message"] = status.message
        if refined:
            changes["failure_phase"] = status.failure_phase
        if native == RunState.CANCELLED:
            changes["failure_phase"] = None
    return changes


def validate_record_identity(current, reference):
    """Reject a stale reference to a different incarnation of the same run ID."""
    if not isinstance(reference, str) and current.created_at != reference.created_at:
        raise ValueError("Run id already belongs to a different persistent identity")


def resolve_reference(current, reference):
    """Validate the run identity and retain its matching live target."""
    validate_record_identity(current, reference)
    if isinstance(reference, str):
        return current
    target = reference.execution.target
    if current.execution.target is not target and current.execution.target == target:
        return replace(current, execution=replace(current.execution, target=target))
    return current


def select_history(records, *, active=None, limit=None, newest=False):
    """Filter and order an enumerated history, retaining bounded selection."""
    if active is True or active is False:
        records = (record for record in records if record.is_active == active)
    key = lambda record: record.created_at
    if limit is None:
        return tuple(sorted(records, key=key, reverse=newest))
    select = nlargest if newest else nsmallest
    return tuple(select(limit, records, key=key))


def validate_forget(current, reference, *, force):
    """Apply identical deletion policy to records from either store."""
    validate_record_identity(current, reference)
    if current.is_active and not force:
        raise ActiveRunDeletionError(
            f"Run {current.id!r} is {current.state.value}; its process may "
            "still be active. Use force=True to forget it without "
            "stopping the execution."
        )


class RunStore:
    """Active records and date-sharded terminal history, with one file per run.

    File locks serialize individual record transactions and reservation
    transactions across threads and processes. History listings are
    observations, not atomic snapshots of the entire store.
    """

    durable = True

    def __init__(self, directory=None):
        """Store runs in an explicit directory or the default user state directory."""
        if directory is None:
            root = os.environ.get("XDG_STATE_HOME") or (Path.home() / ".local" / "state")
            directory = Path(root) / "kkrunner" / "runs"
        self.directory = Path(directory).expanduser().resolve()

    @property
    def lock_key(self):
        # Distinct objects for the same directory share a submission lock.
        return (0, str(self.directory))

    @property
    def _active_directory(self):
        return self.directory / "active"

    @property
    def _layout_marker(self):
        return self.directory / ".dated-id-layout"

    def _ensure_layout(self):
        if not self._layout_marker.is_file():
            with self.submission_lock():
                pass

    def _path(self, record):
        directory = (self.directory / _run_day(record.id)
                     if not record.is_active else self._active_directory)
        return directory / f"{record.id}.json"

    def _move_record(self, source, destination):
        if source == destination:
            return
        if destination.exists():
            raise CorruptRunRecord(destination, "duplicate run identity across date shards", store=self)
        durable_mkdir(destination.parent)
        durable_replace(source, destination)

    def _run_lock_path(self, run_id):
        validate_run_id(run_id)
        return self.directory / ".locks" / f"{run_id}.lock"

    def _path_for_id(self, run_id):
        """Locate the identity under its per-ID lock without enumerating history."""
        filename = f"{run_id}.json"
        active = self._active_directory / filename
        historical = self.directory / _run_day(run_id) / filename
        if active.is_file():
            if historical.is_file():
                raise CorruptRunRecord(active, "duplicate run identity in active and dated history", store=self)
            return active
        if historical.is_file():
            return historical
        raise FileNotFoundError(run_id)

    def observation_lock(self, run):
        """Own client file access from reservation through final resource cleanup.

        After client death the operating system releases the lock, permitting
        independent recovery. This is not a native execution lock.
        """
        run_id = run if isinstance(run, str) else run.id
        return FileLock(self._run_lock_path(run_id).with_suffix(".observation.lock"))

    def _decode(self, path):
        try:
            with path.open() as file:
                data = json.load(file)
            record = RunRecord.from_dict(data, store=self)
            shard = path.parent.name
            if record.id != path.stem or shard not in ("active", _run_day(record.id)):
                raise ValueError("Run identity does not match its persistent location")
            if record.is_active and shard != "active":
                raise ValueError("Active run in dated history; finish or recover it using its original KKRunner version")
            return record
        except CorruptRunRecord:
            raise
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError, ValueError, KeyError) as exc:
            raise CorruptRunRecord(path, str(exc), store=self) from exc

    def _write_unlocked(self, record, *, data, previous_path=None):
        destination = self._path(record)
        # Publish terminal state before removing the active entry. On retry,
        # move the old terminal record before publishing active state.
        path = previous_path if previous_path is not None and not record.is_active else destination
        if previous_path is not None and previous_path != path:
            self._move_record(previous_path, path)
        if record.store is not self:
            record = replace(record, store=self)
        durable_write_json(path, data, sort_keys=True)
        self._move_record(path, destination)
        return record

    @contextmanager
    def submission_lock(self):
        durable_mkdir(self.directory)
        with FileLock(self.directory / ".submit.lock"):
            if not self._layout_marker.is_file():
                if ((self.directory / ".active-layout").exists()
                        or any(self._active_directory.glob("*.json"))
                        or any(self._day_directories())):
                    raise CorruptRunRecord(
                        self.directory, "Unsupported unmarked run store; finish or recover existing "
                        "runs with their original KKRunner version and archive the old store",
                        store=self,
                    )
                durable_write_text(self._layout_marker, "1\n")
            yield

    def save(self, record: RunRecord, *, check=None):
        """Validate a new record, then run the caller's admission check before publication."""
        record.validate_file_namespace()
        data = record.to_dict()
        if check is not None:
            check()
        self._ensure_layout()
        with FileLock(self._run_lock_path(record.id)):
            try:
                self._path_for_id(record.id)
            except FileNotFoundError:
                return self._write_unlocked(record, data=data)
            raise ValueError(f"Run id {record.id!r} already exists")

    def _update(self, record: RunRecord, updater):
        """Apply an internal transition to an existing record under its lock."""
        self._ensure_layout()
        with self._locked_record(record.id) as (previous_path, latest):
            latest = resolve_reference(latest, record)
            return self._commit_update(previous_path, latest, updater(latest))

    def _commit_update(self, previous_path, current, updated):
        """Publish a change or finish an interrupted move without rewriting."""
        if updated is current:
            self._move_record(previous_path, self._path(current))
            return current
        return self._write_unlocked(updated, data=updated.to_dict(), previous_path=previous_path)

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
        with self._locked_record(run_id) as (previous_path, current):
            if current.project_id != expected_project_id:
                raise ValueError(f"Run {run_id!r} belongs to a different project now")
            updated = current if current.project_id == project_id else replace(current, project_id=project_id)
            return self._commit_update(previous_path, current, updated)

    def forget(self, run, *, force=False):
        """Forget persisted metadata, never the running process or result files.

        Force permits removal of active history, including an explicitly
        selected unreadable active file. Updates never recreate missing records.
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
        if isinstance(run, CorruptRunRecord):
            if not force:
                raise ValueError("Discarding corrupt history requires force=True")
            # The user selected this exact active history file, not a decoded run.
            path = run.path
            if path.parent != self._active_directory or path.suffix != ".json" or path.parent.is_symlink():
                raise ValueError("Not an active history file in this store")
            try:
                lock = FileLock(self._run_lock_path(path.stem))
            except ValueError:
                lock = nullcontext()  # No run can own an invalid ID.
            with lock:
                durable_unlink(path)
            return path
        run_id = run if isinstance(run, str) else run.id
        with self._locked_record(run_id) as (path, record):
            validate_forget(record, run, force=force)
            durable_unlink(path)
            return record

    def get(self, run_id):
        with self._locked_record(run_id) as (_, record):
            return record

    @contextmanager
    def _locked_record(self, run_id):
        """Keep lookup, decoding and the caller's operation under one per-ID lock."""
        lock_path = self._run_lock_path(run_id)
        if not self.directory.is_dir():
            raise FileNotFoundError(run_id)
        with FileLock(lock_path):
            path = self._path_for_id(run_id)
            yield path, self._decode(path)

    def _day_directories(self):
        if self.directory.is_dir():
            for path in self.directory.iterdir():
                if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", path.name) and path.is_dir():
                    yield path

    def _records_in_directory(self, directory, *, on_error=None):
        for path in directory.glob("*.json"):
            try:
                record = self._decode(path)
            except FileNotFoundError:
                # A scoped reservation or forgotten record can disappear
                # between directory enumeration and opening the file.
                continue
            except CorruptRunRecord as exc:
                if on_error is None:
                    raise
                on_error(exc)
            else:
                yield record

    def active_records(self, *, on_error=None):
        """Enumerate active reservations without ordering or retaining history."""
        if self.directory.is_dir():
            self._ensure_layout()
        return (record for record in self._records_in_directory(self._active_directory, on_error=on_error)
                if record.is_active)

    def runs(self, *, active=None, limit=None, newest=False, on_error=None):
        """List run history.

        Strict by default: an invalid record raises CorruptRunRecord. History
        viewers may supply on_error(exception) to report unreadable records
        without changing their files. Reservation checks report them as blockers.
        """
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        if limit == 0:
            return ()

        if active is True:
            return select_history(self.active_records(on_error=on_error), limit=limit, newest=newest)

        # Terminal entries can remain in active/ after an interrupted move.
        # Merge both namespaces by creation date, retaining the existing
        # limit optimization for dated history.
        by_day = {}
        for record in self._records_in_directory(
            self._active_directory, on_error=on_error,
        ):
            by_day.setdefault(_run_day(record.id), {})[record.id] = record
        days = {day.name: day for day in self._day_directories()}
        records = []
        for name in sorted(days.keys() | by_day.keys(), reverse=newest):
            entries = by_day.pop(name, {})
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
                        entries[record.id] = self.get(record.id)
                    except FileNotFoundError:
                        del entries[record.id]
                    except CorruptRunRecord as exc:
                        if on_error is None:
                            raise
                        del entries[record.id]
                        on_error(exc)
            remaining = None if limit is None else limit - len(records)
            records.extend(select_history(entries.values(), active=active, limit=remaining, newest=newest))
            if limit is not None and len(records) >= limit:
                break
        return tuple(records)
