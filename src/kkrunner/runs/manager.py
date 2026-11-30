"""Persistent run history and lifecycle orchestration."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager, contextmanager, ExitStack
from dataclasses import replace
from functools import partial
from threading import RLock

from kkrunner.backends.contracts import UnsupportedCapability, decode_job_status
from kkrunner.files.manifest import FileEntry, FileManifest
from kkrunner.files.transport import requires_file_transfer
from kkrunner.execution import ExecutionStatus, FailurePhase, RunFileState, RunState
from kkrunner.runs.conflicts import FileReservation, conflicting_runs
from kkrunner.runs import files as run_files
from kkrunner.runs.model import WorkingDirectory
from kkrunner.runs.processing import (
    ProcessingPending, begin_processing, check_processing,
    collection_fields, collect_result_files, process_captured_outcome, verify_processing_files,
)
from kkrunner.runs.records import RunRecord, _now, _changed_record, _has_record_changes, validate_record_identity
from kkrunner.runs.stores import resolve_record, store_for
from kkrunner.support.async_utils import finish_blocking, run_blocking
from kkrunner.support.client_loop import run_on_client_loop_sync

# Internal, process-wide reservations are not application run history.
_TEMPORARY_RESERVATIONS = {}
_RESERVATION_LOCK = RLock()


class DuplicateSubmissionError(RuntimeError):
    """A proposed operation conflicts with active file accesses."""

    def __init__(self, record, conflicts):
        self.record = record
        self.conflicts = tuple(other for other, _ in conflicts)
        self.file_conflicts = {other.key: details for other, details in conflicts}
        super().__init__(
            "Operation conflicts with {} active reservation{}".format(len(self.conflicts), "" if len(self.conflicts) == 1 else "s")
        )


class RunManager:
    """Persist public run lifecycle without task-specific knowledge."""

    @staticmethod
    def get_default():
        """Open the default user-level run store."""
        from kkrunner.runs.records import RunStore
        return RunManager(RunStore())

    def __init__(self, store=None, *, conflict_stores=(), project_repository=None):
        if project_repository is not None:
            if store is not None and store.lock_key != project_repository.run_store.lock_key:
                raise ValueError("Manager and project repository must use the same run store")
            store = project_repository.run_store
        self.store = store
        self.conflict_stores = tuple(conflict_stores)
        self.project_repository = project_repository

    def _store_for(self, record):
        return store_for(record, self.store)

    def _reservation_stores(self, *additional, record=None):
        # Deduplicate namespaces in a common lock order. When updating a
        # record, lock its actual store instance, not another object's RLock.
        stores = {} if self.store is None else {self.store.lock_key: self.store}
        for store in (*self.conflict_stores, *additional):
            stores.setdefault(store.lock_key, store)
        if isinstance(record, RunRecord) and record.store is not None:
            stores[record.store.lock_key] = record.store
        return tuple(stores[key] for key in sorted(stores))

    def file_reference_records(self):
        """Read actual run references, excluding internal scoped reservations.

        Temporary scopes protect files through the atomic conflict check, not
        through history references. In particular a file mutation must not
        appear as another run referencing the files it is mutating.
        """
        return tuple(record for store in self._reservation_stores()
                     for record in store.runs())

    def client_for(self, record):
        from kkrunner.client.execution_client import ExecutionClient
        return ExecutionClient.from_config(record.execution.target, record.execution.backend)

    def retrieve_result_files(self, run):
        """Restore missing results, verifying captured digests before replacement."""
        return run_on_client_loop_sync(self.retrieve_result_files_async, run)

    async def retrieve_result_files_async(self, run):
        """Restore historical files under one observation and event loop."""
        @asynccontextmanager
        async def reserve(record, entries):
            from kkrunner.files.manifest import FileMapping, FileSyncPolicy

            execution = record.execution
            mapping = record.files.mapping
            if mapping is None and execution.directory.remote is not None:
                mapping = FileMapping(execution.directory.local, execution.directory.remote)
            # This is a temporary reservation, not a new project calculation.
            # An unbound project manager can restore any historical record.
            scope = FileReservation(
                directory=execution.directory,
                target=execution.target,
                files=FileManifest(
                    inputs=tuple(FileEntry(remote_path=entry.remote_path) for entry in entries
                                 if entry.remote_path is not None),
                    outputs=tuple(FileEntry(local_path=entry.local_path) for entry in entries),
                    mapping=mapping,
                    input_sync=FileSyncPolicy.NEVER,
                    output_sync=FileSyncPolicy.MISSING,
                ),
            )
            reservation = self._scoped_reservation(scope, conflict_stores=(record.store,))
            _, interrupted = await finish_blocking(reservation.__enter__)
            try:
                if interrupted is not None:
                    raise interrupted
                yield
            finally:
                # The scope holds a reservation, not thread-owned locks.
                # Even an abandoned acquisition must be released.
                await run_blocking(reservation.__exit__, None, None, None)

        async with self._try_file_ownership_async(run, required=True) as (record, _):
            return await run_files.retrieve_result_files(record, reserve=reserve)

    def new_record(self, **kwargs):
        """Build a prospective tracked record without registering it."""
        from kkrunner.targets import require_persistable_target

        record = RunRecord.new(store=self.store, **kwargs)
        require_persistable_target(record.execution.target)
        return record

    @staticmethod
    def _needs_submission_recovery(record):
        return record.state == RunState.SUBMITTING and record.execution.backend_id is None

    async def _recover_submitting_async(self, record):
        """Return the current record and whether submission recovery handled this refresh."""
        async with self._try_file_ownership_async(record) as (record, owned):
            if (not self._needs_submission_recovery(record) or not record.is_active
                    or record.file_state in (RunFileState.READY, RunFileState.POSTPROCESSING)):
                return record, False
            if not owned or not record.execution.available:
                return record, True
            from kkrunner.client.backend_execution import require_submission_recovery

            try:
                require_submission_recovery(record.execution.backend, record.execution.submission_key)
                client = self.client_for(record)
                recovery = await client.recover_submission_async(
                    record.execution,
                    submitted_at=record.updated_at,
                )
            except UnsupportedCapability as exc:
                return await run_blocking(record.update_native, ExecutionStatus(
                    RunState.UNKNOWN, message=str(exc) or "Submission recovery is not supported by this client",
                )), True
            if recovery is None:
                return record, True

            backend_id = recovery["remote_id"]
            status = None
            try:
                if (observation := recovery.get("status")) is not None:
                    status = decode_job_status(observation)
            finally:
                # A valid receipt establishes identity even without a valid
                # status. Persist it before ACK or any further backend query.
                if status is None:
                    recovered = await run_blocking(record.update, lambda latest: _changed_record(
                        latest, execution=latest.execution.submitted(backend_id),
                    ))
                else:
                    recovered = await run_blocking(record.update_native, status, backend_id=backend_id)
                await run_files.acknowledge_receipts(recovered, submission=True, client=client)
            if status is None:
                status, = await client.status_async(recovered.execution)
                recovered = await run_blocking(recovered.update_native, status)
            if not self._collection_pending(recovered):
                return recovered, True
            recovered = await self._collect_observed_files_owned(recovered)
        await run_files.acknowledge_receipts(recovered, result=True, client=client)
        return recovered, True

    def recover_preprocessing(self, record):
        """Recover abandoned preprocessing without consulting an execution backend."""
        with self._try_file_ownership(record) as (latest, owned):
            if not owned or latest.file_state != RunFileState.PREPROCESSING:
                return latest
            return latest.update_files(
                files=latest.files.skip_pending_files(),
                file_state=RunFileState.FAILED,
                file_failure_phase=FailurePhase.PREPROCESSING,
                file_message="Client preprocessing was interrupted before submission",
            )

    @contextmanager
    def preprocessing_reservation(self, plan):
        """Reserve save-only preprocessing paths; the writer owns file durability."""
        scope = FileReservation(FileManifest.from_plan(plan),
                                WorkingDirectory(os.path.abspath(os.fspath(plan.directory))))
        with self._scoped_reservation(scope):
            yield

    @contextmanager
    def _scoped_reservation(self, reservation, *, conflict_stores=()):
        """Register a process-local filesystem operation until its scope exits."""
        stores = self._reservation_stores(*conflict_stores)
        with self._reservation_locks(stores):
            self._check_conflicts(reservation, stores)
            _TEMPORARY_RESERVATIONS[reservation.key] = reservation
        try:
            yield reservation
        finally:
            with _RESERVATION_LOCK:
                del _TEMPORARY_RESERVATIONS[reservation.key]

    @contextmanager
    def _reservation_locks(self, stores):
        # All store locks precede the process-local reservation lock.
        with ExitStack() as locks:
            for store in stores:
                locks.enter_context(store.submission_lock())
            locks.enter_context(_RESERVATION_LOCK)
            yield

    def _conflict_candidates(self, record, stores, temporary):
        key = record.key
        if isinstance(record, RunRecord) and record.store is None and self.store is not None:
            key = (self.store.lock_key, record.id)
        for store in stores:
            for other in store.runs(active=True):
                if other.key != key:
                    yield other
        for other in temporary:
            if other.key != key:
                yield other

    def _check_conflicts(self, record, stores):
        conflicts = tuple(conflicting_runs(
            record, self._conflict_candidates(record, stores, _TEMPORARY_RESERVATIONS.values()), all_details=True,
        ))
        if conflicts:
            raise DuplicateSubmissionError(record, conflicts)

    def conflicts(self, record, *, all_details=False):
        """Inspect observed reservations; a reservation transaction makes the atomic decision."""
        stores = self._reservation_stores(record=record)
        with _RESERVATION_LOCK:
            temporary = tuple(_TEMPORARY_RESERVATIONS.values())
        conflicts = conflicting_runs(
            record, self._conflict_candidates(record, stores, temporary), all_details=all_details,
        )
        return tuple(conflicts) if all_details else tuple(other for other, _ in conflicts)

    def reserve(self, record, *, preprocessing=False, recover_conflicts=False):
        """Reserve atomically; optionally request a separate conflict recovery first."""
        if recover_conflicts:
            return self._reserve_sync(partial(self.reserve, record, preprocessing=preprocessing))
        from kkrunner.targets import require_persistable_target
        require_persistable_target(record.execution.target)
        if self.store is None:
            raise ValueError("Reservation requires a run store")
        if record.store is not None and record.store.lock_key != self.store.lock_key:
            raise ValueError("Cannot reserve a record owned by another store")

        state = RunState.NEW if preprocessing else RunState.SUBMITTING
        file_state = RunFileState.PREPROCESSING if preprocessing else RunFileState.WAITING

        if record.state != RunState.NEW or record.file_state != RunFileState.NEW:
            raise ValueError("Only a new run can be reserved; use attach()")
        # New records are written through this manager's store even when
        # the caller's snapshot is bound to an equivalent store instance.
        stores = self._reservation_stores()
        with self._reservation_locks(stores):
            self._check_conflicts(record, stores)
            # Project deletion and reassignment use the same submission lock.
            # Only a new tracked run introduces a project reference.
            project_id = record.project_id
            if self.project_repository is not None:
                if project_id is None:
                    raise ValueError("A tracked run must belong to an existing project")
                project_id = self.project_repository.project(project_id).id
            return self.store.save(
                replace(record, state=state, file_state=file_state, updated_at=_now(),
                        project_id=project_id, store=self.store),
            )

    @contextmanager
    def file_mutation(self, entries, *, remote_of=None):
        """Reserve files for a destructive operation within this client process.

        Entries specify exact local paths (or remote paths in remote_of's
        target namespace) and file/directory kinds. Check existing tracked
        reservations, then keep a process-local reservation until the operation
        returns. Unrelated submissions remain possible. Other processes cannot
        see the temporary reservation; no run is added to history.
        """
        entries = tuple(entries)
        if remote_of is None:
            if any(entry.local_path is None or entry.remote_path is not None
                   or not os.path.isabs(entry.local_path) for entry in entries):
                raise ValueError("File mutation requires absolute local paths")
            scope = FileReservation(FileManifest(outputs=entries), WorkingDirectory(os.getcwd()))
            conflict_stores = ()
        else:
            execution = remote_of.execution
            if not requires_file_transfer(execution.target, shared_filesystem=remote_of.files.shared_filesystem):
                raise ValueError("File mutation requires a separate target filesystem")
            if execution.directory.remote is None:
                raise ValueError("Remote file mutation requires a target working directory")
            if any(entry.remote_path is None or entry.local_path is not None
                   for entry in entries):
                raise ValueError("Remote file mutation requires remote-only paths")
            scope = FileReservation(
                directory=execution.directory, target=execution.target,
                files=FileManifest(outputs=entries, mapping=remote_of.files.mapping),
            )
            store = self._store_for(remote_of)
            conflict_stores = () if store is None else (store,)
        with self._scoped_reservation(scope, conflict_stores=conflict_stores):
            yield

    def _can_recover_conflict(self, record):
        if record.file_state == RunFileState.PREPROCESSING:
            return True
        if record.file_state in (RunFileState.READY, RunFileState.POSTPROCESSING):
            return False  # These phases require an explicit application processor.
        if record.state.is_terminal and record.file_state.is_finalizing:
            # Publication is already confirmed; no native backend is needed.
            # Recovery must not implicitly download from a separate filesystem.
            target = record.execution.target
            return (record.file_failure_phase == FailurePhase.OUTPUT
                    or target.available and not requires_file_transfer(
                        target, shared_filesystem=record.files.shared_filesystem,
                    ))
        if not record.execution.available:
            return False
        if self._needs_submission_recovery(record):
            return True
        if record.execution.backend_id is None:
            return False
        return not record.execution.backend.implementation.independent_outcome

    def _reserve_sync(self, attempt):
        """Reserve on the calling thread; use async only for actual recovery."""
        try:
            return attempt()
        except DuplicateSubmissionError as conflict:
            return run_on_client_loop_sync(self._reserve_recovering, attempt, conflict=conflict)

    async def _reserve_recovering(self, attempt, *, conflict=None):
        """Recover abandoned conflicts outside reservation locks."""
        def check():
            try:
                return attempt(), None
            except DuplicateSubmissionError as exc:
                # A conflict is a recovery decision, not a reason to ignore
                # cancellation of the async reservation owner.
                return None, exc

        attempted_refresh = set()
        while True:
            if conflict is None:
                reserved, conflict = await run_blocking(check)
                if conflict is None:
                    return reserved
            refreshable = tuple(
                item for item in conflict.conflicts
                if isinstance(item, RunRecord)
                and item.key not in attempted_refresh
                and self._can_recover_conflict(item)
            )
            if not refreshable:
                raise conflict
            attempted_refresh.update(item.key for item in refreshable)
            await self.refresh_async(refreshable)
            conflict = None

    def _claim_client_files(self, record, *, required=True, busy_error=None):
        """Claim the store's file ownership without waiting for another client."""
        store = self._store_for(record)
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

    def _read_file_ownership(self, record, *, read_busy=True, required=False, busy_error=None):
        """Acquire ownership and read history in one blocking operation."""
        store, owner = self._claim_client_files(record, required=required, busy_error=busy_error)
        try:
            latest = resolve_record(record, store) if owner is not None or read_busy else None
            return latest, owner
        except BaseException:
            if owner is not None:
                owner.release()
            raise

    @contextmanager
    def _try_file_ownership(self, record, *, read_busy=True, required=False, busy_error=None):
        """Acquire ownership and read current history under the requested contention policy."""
        latest, owner = self._read_file_ownership(
            record, read_busy=read_busy, required=required, busy_error=busy_error,
        )
        try:
            yield latest, owner is not None
        finally:
            if owner is not None:
                owner.release()

    @asynccontextmanager
    async def _try_file_ownership_async(self, record, *, read_busy=True, required=False):
        """Hold a transferable observation lock without blocking the event loop."""
        (latest, owner), interrupted = await finish_blocking(
            self._read_file_ownership, record, read_busy=read_busy, required=required,
        )
        try:
            # Even an abandoned acquisition may have obtained ownership.
            # Its worker must return the actual lock before we unwind.
            if interrupted is not None:
                raise interrupted
            yield latest, owner is not None
        finally:
            if owner is not None:
                await run_blocking(owner.release)

    def _apply_file_observation(self, record):
        """Publish available file progress without collecting files."""
        if not record.file_state.is_finalizing:
            return record
        with self._try_file_ownership(record, read_busy=False) as (current, owned):
            if not owned:
                return record
            if not self._collection_pending(current):
                return current
            return self._publish_collection(current, collection_fields(current))

    @staticmethod
    def _publish_collection(record, fields):
        """Under file ownership, unchanged progress needs no store transaction."""
        if not _has_record_changes(record, fields):
            return record
        return record.update_files(**fields)

    @staticmethod
    def _collection_pending(record):
        return record.state.is_terminal and record.file_state.is_finalizing

    async def _collect_observation_async(self, record, *, client=None, retrieve_ended=False, read_busy=True):
        """Collect a newly confirmed result and acknowledge it outside ownership."""
        if not record.file_state.is_finalizing:
            return record
        async with self._try_file_ownership_async(record, read_busy=read_busy) as (latest, owned):
            if not owned:
                return record if latest is None else latest
            if (not self._collection_pending(latest)
                    or (client is None and not latest.execution.target.available
                        and latest.file_failure_phase != FailurePhase.OUTPUT)):
                return latest
            current = await self._collect_observed_files_owned(latest, retrieve_ended=retrieve_ended)
        await run_files.acknowledge_receipts(current, result=True, client=client, client_for=self.client_for)
        return current

    async def _collect_observed_files_owned(self, record, *, retrieve_ended=False):
        """Collect confirmed terminal output under the caller's file ownership."""
        def publish_progress(**fields):
            nonlocal record
            record = record.update_files(**fields)

        fields, _ = await collect_result_files(
            record, publish_progress=publish_progress, retrieve_ended=retrieve_ended,
        )
        return await run_blocking(self._publish_collection, record, fields)

    def complete(self, record, status: ExecutionStatus):
        """Finalize supplied terminal execution facts without querying the backend."""
        return run_on_client_loop_sync(self.complete_async, record, status)

    async def complete_async(self, record, status: ExecutionStatus):
        """Collect confirmed output; postprocessing remains a separate operation."""
        if not status.state.is_terminal:
            raise ValueError("Completion requires a confirmed terminal execution state")
        async with self._try_file_ownership_async(record, required=True) as (current, _):
            if current.is_active and (current.file_state != record.file_state or current.files != record.files):
                raise ProcessingPending("File progress changed before completion")
            current = await run_blocking(current.update_native, status)
            if not self._collection_pending(current):
                return current
            current = await self._collect_observed_files_owned(current, retrieve_ended=True)
        await run_files.acknowledge_receipts(current, result=True, client_for=self.client_for)
        return current

    def _reactivate_file_reservation(self, record, file_state, *, files=None):
        """Check the new phase's footprint and publish it under the same reservation locks."""
        stores = self._reservation_stores(record=record)

        def update(latest):
            candidate = latest._with_files(file_state=file_state, files=files)
            self._check_conflicts(candidate, stores)
            return candidate

        with self._reservation_locks(stores):
            return record.update(update)

    async def _reopen_download_owned_async(self, current):
        """Restore the reservation under the existing file ownership lock."""
        if current.file_failure_phase == FailurePhase.DISCOVERY:
            raise ValueError("Result discovery failed; there is no download plan to retry")
        if (current.file_state != RunFileState.FAILED
                or current.file_failure_phase != FailurePhase.DOWNLOAD
                or not current.state.is_terminal
                or current.files.captured_at is not None):
            raise ValueError("Only failed downloads of ended jobs can be retried")
        # File ownership keeps the manifest stable while reserving.
        return await self._reserve_recovering(partial(
            self._reactivate_file_reservation,
            current, RunFileState.COLLECTING, files=current.files.retry_failed_files(),
        ))

    def collect_files(self, run):
        """Finish confirmed output collection, including an explicit download retry.

        Only the filesystem target is required for collection. Native execution
        is never restarted or observed; postprocessing is a separate operation.
        """
        return run_on_client_loop_sync(self.collect_files_async, run)

    async def collect_files_async(self, run):
        async with self._try_file_ownership_async(run, required=True) as (current, _):
            if current.file_state in (RunFileState.READY, RunFileState.DONE, RunFileState.POSTPROCESSED):
                return current
            if (not current.state.is_terminal
                    or not current.execution.target.available and current.file_failure_phase != FailurePhase.OUTPUT):
                raise ValueError("File collection requires a confirmed exit and an available target")
            if current.file_state == RunFileState.FAILED:
                current = await self._reopen_download_owned_async(current)
            if not current.file_state.is_finalizing:
                raise ValueError("Backend output has not been confirmed ready for collection")
            current = await self._collect_observed_files_owned(current, retrieve_ended=True)
        await run_files.acknowledge_receipts(current, result=True, client_for=self.client_for)
        return current

    def retry_postprocessing(self, run, process_result):
        """Retry a failed or interrupted processing attempt without rerunning a job."""
        if not callable(process_result):
            raise TypeError("Postprocessing retry requires a callable result processor")
        with self._try_file_ownership(
            run, required=True, busy_error=ProcessingPending("Another client owns postprocessing"),
        ) as (record, _):
            if record.is_active:
                claimed = begin_processing(record)
            else:
                check_processing(record)
                try:
                    claimed = self._reserve_sync(partial(
                        self._reactivate_file_reservation, record, RunFileState.POSTPROCESSING,
                    ))
                    verify_processing_files(claimed)
                except BaseException:
                    # An interrupted waiter may have lost the return value of
                    # an already committed claim. File ownership excludes any
                    # other processor; roll back only if this claim exists.
                    record.update(lambda latest: _changed_record(
                        latest, file_state=record.file_state, finished_at=record.finished_at,
                        file_failure_phase=record.file_failure_phase, file_message=record.file_message,
                    ) if latest.file_state == RunFileState.POSTPROCESSING else latest)
                    raise
            result, fields, error = process_captured_outcome(claimed, process_result)
            # Purely local processing; receipt cleanup, if still needed,
            # belongs to explicit acknowledgement reconciliation.
            claimed.update_files(**fields)
            if error is not None:
                raise error
            return result

    def reconcile_acknowledgements(self, run):
        """Retry receipt ACKs for one selected run; return whether its outcome was removed."""
        record = resolve_record(run, self.store)
        if not record.execution.available:
            return False
        submission, result = run_files.receipt_acknowledgements(record, submission=True, result=True)
        if not (submission or result):
            return False
        return run_on_client_loop_sync(
            run_files.acknowledge_selected_receipts, record,
            submission=submission, result=result, client_for=self.client_for,
        )

    def refresh(self, records=None, *, on_error=None, retrieve_ended=False):
        """Refresh stored history; enter the client loop only for pending work."""
        keys, current = self._refresh_records(records, on_error)
        pending = self._refresh_pending(current)
        if not pending:
            return tuple(current[key] for key in keys)
        return run_on_client_loop_sync(
            self._refresh_current_async, keys, current, pending, retrieve_ended=retrieve_ended,
        )

    def _refresh_records(self, records, on_error):
        if records is None:
            options = {} if on_error is None else {"on_error": on_error}
            current = {record.key: record for record in self.store.runs(active=True, **options)}
            return tuple(current), current
        # Preserve input positions but resolve each stored identity only once.
        keys = []
        current = {}
        for record in records:
            if record.store is None:
                raise ValueError("Refresh requires store-bound RunRecords")
            key = record.key
            keys.append(key)
            if key in current:
                validate_record_identity(current[key], record)
            current[key] = record
        # Resolve caller-supplied snapshots that cannot be refreshed through
        # a known native identity. This includes application processing and
        # completed records that may have been reopened by an explicit retry.
        # Confirmed publication and recoverable submissions resolve history
        # in their ownership scopes instead.
        for key, record in current.items():
            if (record.file_state in (RunFileState.READY, RunFileState.POSTPROCESSING)
                    or (record.state.is_terminal and not record.is_active)
                    or (record.execution.backend_id is None and record.state != RunState.NEW
                        and record.is_active and not self._collection_pending(record)
                        and not (record.execution.available and self._needs_submission_recovery(record)))):
                current[key] = resolve_record(record, record.store)
        return keys, current

    @staticmethod
    def _refresh_pending(current):
        """Select records requiring reconciliation, not merely a history read."""
        return tuple(
            key for key, record in current.items()
            if record.file_state == RunFileState.PREPROCESSING
            or (
                record.file_state not in (RunFileState.READY, RunFileState.POSTPROCESSING)
                and (not record.state.is_terminal or record.is_active)
                and (
                    RunManager._collection_pending(record)
                    or (record.execution.available and (
                        record.execution.backend_id is not None
                        or (record.is_active and RunManager._needs_submission_recovery(record))
                    ))
                )
            )
        )

    async def refresh_async(self, records=None, *, on_error=None, retrieve_ended=False):
        """Refresh stored records, optionally collecting ended jobs' files.

        Explicit records must retain their owning store; omit records to scan
        this manager's active history.
        """
        keys, current = await run_blocking(self._refresh_records, records, on_error)
        return await self._refresh_current_async(
            keys, current, self._refresh_pending(current), retrieve_ended=retrieve_ended,
        )

    async def _refresh_current_async(self, keys, current, pending, *, retrieve_ended):
        groups = {}
        for key in pending:
            record = current[key]
            if record.file_state == RunFileState.PREPROCESSING:
                try:
                    record = await run_blocking(self.recover_preprocessing, record)
                except FileNotFoundError:
                    current.pop(key, None)
                    continue
                current[key] = record
                if record.file_state == RunFileState.PREPROCESSING:
                    continue
            if record.is_active and record.execution.available and self._needs_submission_recovery(record):
                record, handled = await self._recover_submitting_async(record)
                current[key] = record
                if handled:
                    continue
            if record.file_state in (RunFileState.READY, RunFileState.POSTPROCESSING):
                continue
            if record.state.is_terminal and record.file_state.is_finalizing:
                # The producer's publication is already confirmed. Only the
                # filesystem target is needed, not a backend or job identity.
                current[key] = await self._collect_observation_async(
                    record, retrieve_ended=retrieve_ended,
                )
                continue
            if not record.execution.available:
                continue
            if record.execution.backend_id is None:
                continue
            if record.state.is_terminal and not record.is_active:
                continue
            config = (record.execution.target, record.execution.backend)
            groups.setdefault(config, []).append(key)

        for group in groups.values():
            client = self.client_for(current[group[0]])
            try:
                statuses = await client.status_async(
                    *(current[key].execution for key in group)
                )
            except UnsupportedCapability as exc:
                status = ExecutionStatus(RunState.UNKNOWN, message=str(exc) or "No independent status query")
                for key in group:
                    current[key] = await run_blocking(current[key].update_native, status)
                continue
            if len(statuses) != len(group):
                raise RuntimeError("Target returned wrong number of run statuses")
            for key, status in zip(group, statuses):
                current[key] = await self._collect_observation_async(
                    await run_blocking(current[key].update_native, status), client=client,
                    retrieve_ended=retrieve_ended, read_busy=False,
                )
        return tuple(current[key] for key in keys if key in current)

    def mark_failed(self, run, *, message=None):
        """Explicitly override an unowned record, without asserting process termination."""
        with self._try_file_ownership(run, required=True) as (record, _):
            if not record.is_active:
                return record
            return record.update_files(file_state=RunFileState.FAILED,
                                       file_failure_phase=record.file_failure_phase,
                                       file_message=message)

    def forget(self, run, *, force=False):
        """Remove stored history without touching native processes or result files."""
        store, owner = self._claim_client_files(run)
        try:
            return store.forget(run, force=force)
        finally:
            owner.release()

    def cancel(self, run):
        """Cancel a stored run; an already terminal record needs no backend call."""
        record = resolve_record(run, self.store)
        if record.state.is_terminal:
            return record
        # The live observer retains its file ownership. Without one, confirmed
        # publication makes collection available as a separate operation.
        execution = record.execution
        if not execution.available:
            raise ValueError("Unsupported backend or transport; only local history is available")
        from kkrunner.client.backend_execution import cancel_native

        status = cancel_native(execution.backend, execution.target, execution.backend_id)
        return self._apply_file_observation(record.update_native(status))

    def attach(
        self, run, *, process_result=None, client=None,
        callback=None, output_listener=None,
    ):
        """Open a tracked Run without starting execution or output observation."""
        from kkrunner.client.backend_execution import ExecutionBinding
        from kkrunner.runs.run import Run
        record, owner = self._read_file_ownership(run, required=True)
        try:
            if not record.is_active:
                raise RuntimeError("Run files are already finalized; use explicit retry")
            if record.file_state in (RunFileState.READY, RunFileState.POSTPROCESSING):
                raise ProcessingPending("Use retry_postprocessing() for already collected files")
            if record.file_state.is_finalizing:
                raise ProcessingPending("Use collect_files() for already published outputs")
            if process_result is not None and not record.processing_required:
                raise ValueError("This Run did not request postprocessing")
            if record.execution.backend_id is None:
                raise RuntimeError(f"Run {record.id} has no backend reference")
            client = self.client_for(record) if client is None else client
            status, = client.status(record.execution)
            attached = Run(
                ExecutionBinding(client.backend, client.target), client=client, manager=self, record=record,
                process_result=process_result, callback=callback,
                observation_lock=owner, initial_status=status, output_listener=output_listener,
            )
        except BaseException:
            owner.release()
            raise
        # Ownership was transferred to Run. The caller explicitly observes
        # and finalizes it with wait()/wait_async(); no background work starts.
        return attached
