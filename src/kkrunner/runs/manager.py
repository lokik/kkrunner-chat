"""Persistent run history and lifecycle orchestration."""

from __future__ import annotations

import os
from contextlib import contextmanager, ExitStack
from dataclasses import replace
from itertools import chain
from threading import Lock

from kkrunner.files.transport import requires_file_transfer
from kkrunner.execution import FailurePhase, RunFileState, RunState
from kkrunner.runs.conflicts import (
    FileReservation, conflicting_runs, filesystem_namespace, reservation_references,
)
from kkrunner.runs import files as run_files, observation as run_observation
from kkrunner.runs.processing import (
    ProcessingPending, captured_outcome, complete_processing,
)
from kkrunner.runs.records import RunRecord, _now
from kkrunner.runs.stores import claim_file_ownership, resolve_record, store_for, try_file_ownership

# Internal, process-wide reservations are not application run history.
_TEMPORARY_RESERVATIONS = {}
_RESERVATION_LOCK = Lock()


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

    def _reservation_stores(self, owner=None):
        # Prefer the actual owner when equivalent store instances share a key.
        stores = {}
        for store in (owner, self.store, *self.conflict_stores):
            if store is not None:
                stores.setdefault(store.lock_key, store)
        return tuple(stores[key] for key in sorted(stores))

    def file_reference_records(self):
        """Read actual run references, excluding internal scoped reservations.

        Temporary scopes protect files through the atomic conflict check, not
        through history references. In particular a file mutation must not
        appear as another run referencing the files it is mutating.
        """
        return tuple(record for store in self._reservation_stores()
                     for record in store.runs())

    def retrieve_result_files(self, run):
        """Restore missing results, verifying captured digests before replacement."""
        with try_file_ownership(run, self.store, required=True) as (record, _):
            return run_files.retrieve_result_files(record, reserve=self._scoped_reservation)

    @contextmanager
    def preprocessing_reservation(self, plan):
        """Reserve input reads, explicit writes and named output streams for save-only preparation."""
        with self._scoped_reservation(FileReservation.from_plan(plan)):
            yield

    @contextmanager
    def _scoped_reservation(self, reservation, *, owner=None):
        """Register a process-local filesystem operation until its scope exits."""
        if reservation.empty:
            yield reservation
            return
        try:
            with self._reservation_transaction(owner) as check:
                check(reservation)
                _TEMPORARY_RESERVATIONS[reservation.key] = reservation
            yield reservation
        finally:
            # Lock exit may fail after registration, before the operation starts.
            with _RESERVATION_LOCK:
                _TEMPORARY_RESERVATIONS.pop(reservation.key, None)

    @contextmanager
    def _reservation_transaction(self, owner=None):
        """Check one candidate and hold its reservation locks through publication."""
        stores = self._reservation_stores(owner)
        with ExitStack() as locks:
            for store in stores:
                locks.enter_context(store.submission_lock())

            temporary_view = None

            def temporary():
                # Acquire once, only after the tracked history scan; keep
                # the same lock through all checks and publication.
                nonlocal temporary_view
                if temporary_view is None:
                    locks.enter_context(_RESERVATION_LOCK)
                    temporary_view = _TEMPORARY_RESERVATIONS.values()
                yield from temporary_view

            def check(record):
                conflicts = tuple(conflicting_runs(
                    record, self._conflict_candidates(record, stores, temporary()), all_details=True,
                ))
                if conflicts:
                    raise DuplicateSubmissionError(record, conflicts)

            yield check

    def _conflict_candidates(self, record, stores, temporary):
        key = record.key
        if key[0] is None and self.store is not None:
            key = (self.store.lock_key, key[1])
        for other in chain(chain.from_iterable(store.runs(active=True) for store in stores), temporary):
            if other.key != key:
                yield other

    def conflicts(self, record, *, all_details=False):
        """Inspect observed reservations; a reservation transaction makes the atomic decision."""
        if isinstance(record, RunRecord):
            record.validate_file_namespace()
        stores = self._reservation_stores(record.store if isinstance(record, RunRecord) else None)
        with _RESERVATION_LOCK:
            temporary = tuple(_TEMPORARY_RESERVATIONS.values())
        conflicts = conflicting_runs(
            record, self._conflict_candidates(record, stores, temporary), all_details=all_details,
        )
        return tuple(conflicts) if all_details else tuple(other for other, _ in conflicts)

    def reserve(self, record):
        """Reserve preprocessing atomically, before the native submission boundary."""
        from kkrunner.targets import require_persistable_target
        require_persistable_target(record.execution.target)
        if self.store is None:
            raise ValueError("Reservation requires a run store")
        if record.store is not None and record.store.lock_key != self.store.lock_key:
            raise ValueError("Cannot reserve a record owned by another store")

        if record.state != RunState.NEW or record.file_state != RunFileState.NEW:
            raise ValueError("Only a new run can be reserved; use attach()")
        record.validate_file_namespace()
        # New records are written through this manager's store even when
        # the caller's snapshot is bound to an equivalent store instance.
        with self._reservation_transaction() as check:
            check(record)
            # Project deletion and reassignment use the same submission lock.
            # Only a new tracked run introduces a project reference.
            project_id = record.project_id
            if self.project_repository is not None:
                if project_id is None:
                    raise ValueError("A tracked run must belong to an existing project")
                project_id = self.project_repository.project(project_id).id
            return self.store.save(
                replace(record, file_state=RunFileState.PREPROCESSING, updated_at=_now(),
                        project_id=project_id, store=self.store),
            )

    @contextmanager
    def file_mutation(self, entries, *, remote_of=None):
        """Reserve files for a destructive operation within this client process.

        Entries specify exact local paths (or remote paths in remote_of's
        target namespace) and file/directory kinds. Relative remote paths require
        a recorded target working directory. Check existing tracked
        reservations, then keep a process-local reservation until the operation
        returns. Unrelated submissions remain possible. Other processes cannot
        see the temporary reservation; no run is added to history.
        """
        entries = tuple(entries)
        if remote_of is None:
            if any(entry.local_path is None or entry.remote_path is not None for entry in entries):
                raise ValueError("File mutation requires absolute local paths")
            scope = FileReservation(
                local=(frozenset(), reservation_references(entries)),
            )
            owner = None
        else:
            execution = remote_of.execution
            if not requires_file_transfer(execution.target, shared_filesystem=remote_of.files.shared_filesystem):
                raise ValueError("File mutation requires a separate target filesystem")
            if any(entry.remote_path is None or entry.local_path is not None
                   for entry in entries):
                raise ValueError("Remote file mutation requires remote-only paths")
            if execution.directory.remote is None and any(not os.path.isabs(entry.remote_path) for entry in entries):
                raise ValueError("Relative remote file mutation requires a target working directory")
            scope = FileReservation(
                target=(frozenset(), reservation_references(entries, execution.directory, remote=True)),
                namespace=filesystem_namespace(remote_of),
            )
            owner = store_for(remote_of, self.store)
        with self._scoped_reservation(scope, owner=owner):
            yield

    def _reactivate_file_reservation(self, record, file_state, *, files=None):
        """Check the new phase's footprint and publish it under the same reservation locks."""
        with self._reservation_transaction(record.store) as check:
            def update(latest):
                candidate = latest._with_files(file_state=file_state, files=files)
                if candidate.is_active:
                    check(candidate)
                return candidate

            return record.update(update)

    def _reopen_download_owned(self, current):
        """Restore the reservation under the existing file ownership lock."""
        if current.file_failure_phase == FailurePhase.DISCOVERY:
            raise ValueError("Result discovery failed; there is no download plan to retry")
        if (current.file_state != RunFileState.FAILED
                or current.file_failure_phase != FailurePhase.DOWNLOAD
                or not current.state.is_terminal
                or current.files.outputs.captured_at is not None):
            raise ValueError("Only failed downloads of ended jobs can be retried")
        # File ownership keeps the manifest stable while reserving.
        return self._reactivate_file_reservation(
            current, RunFileState.COLLECTING, files=current.files.with_outputs(current.files.outputs.publish_results(retry_failed=True)),
        )

    def collect_files(self, run):
        """Finish confirmed output collection, including an explicit download retry.

        Only the filesystem target is required for collection. Native execution
        is never restarted or observed; postprocessing is a separate operation.
        """
        with ExitStack() as ownership:
            current, _ = ownership.enter_context(try_file_ownership(run, self.store, required=True))
            if not current.file_state.is_finalizing and current.file_completion_pending:
                return run_observation.finish_observed_files(current, ownership)
            if current.file_state in (RunFileState.READY, RunFileState.DONE, RunFileState.POSTPROCESSED):
                return current
            if (not current.state.is_terminal or (
                    not current.file_state.is_finalizing and not current.execution.target.available
                )):
                raise ValueError("File collection requires a confirmed exit and an available target")
            if current.file_state == RunFileState.FAILED:
                current = self._reopen_download_owned(current)
            if not current.file_state.is_finalizing:
                raise ValueError("Backend output has not been confirmed ready for collection")
            current = run_observation.finish_observed_files(current, ownership, retrieve_ended=True)
            if current.file_state.is_finalizing and not current.execution.target.available:
                raise ValueError("File collection requires a confirmed exit and an available target")
            return current

    def retry_postprocessing(self, run, process_result):
        """Retry a failed or interrupted processing attempt without rerunning a job."""
        if not callable(process_result):
            raise TypeError("Postprocessing retry requires a callable result processor")
        with try_file_ownership(
            run, self.store, required=True, busy_error=ProcessingPending("Another client owns postprocessing"),
        ) as (record, _):
            if record.state == RunState.CANCELLED:
                raise ValueError("Cancelled calculations cannot be postprocessed")
            if record.is_active:
                claimed = record.update_files(file_state=RunFileState.POSTPROCESSING)
            else:
                claimed = self._reactivate_file_reservation(record, RunFileState.POSTPROCESSING)
            confirmed, result, error = complete_processing(claimed, process_result)
            # Purely local processing; receipt cleanup, if still needed,
            # belongs to explicit acknowledgement reconciliation.
            if error is not None:
                raise error
            return captured_outcome(confirmed) if confirmed.file_state == RunFileState.DONE else result

    def reconcile_acknowledgements(self, run):
        """Retry receipt ACKs for one selected run; return whether its outcome was removed."""
        record = resolve_record(run, self.store)
        return run_files.acknowledge_receipts(
            record, submission=True, result=True,
        )

    def refresh(self, records=None, *, on_error=None, retrieve_ended=False):
        """Refresh selected records or scan this manager's active history."""
        already_read = records is None
        if already_read:
            options = {} if on_error is None else {"on_error": on_error}
            records = self.store.runs(active=True, **options)
        return run_observation.refresh_records(
            records, already_read=already_read, retrieve_ended=retrieve_ended,
        )

    def forget(self, run, *, force=False):
        """Remove stored history without touching native processes or result files."""
        store, owner = claim_file_ownership(run, self.store)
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
        from kkrunner.client.backend_execution import cancel_native

        status = cancel_native(record.execution)
        return run_observation.apply_file_observation(record.update_native(status))

    def attach(
        self, run, *, process_result=None,
        callback=None, output_listener=None,
    ):
        """Open a saved execution; wait() acquires file ownership when it starts."""
        from kkrunner.runs.run import Run
        record = resolve_record(run, self.store)
        if not record.is_active:
            raise RuntimeError("Run files are already finalized; use explicit retry")
        if record.file_state in (RunFileState.READY, RunFileState.POSTPROCESSING):
            raise ProcessingPending("Use retry_postprocessing() for already collected files")
        if record.file_state.is_finalizing:
            raise ProcessingPending("Use collect_files() for already published outputs")
        if record.execution.backend_id is None:
            raise RuntimeError(f"Run {record.id} has no backend reference")
        if not record.execution.available:
            raise ValueError("Unsupported backend or transport; only local history is available")
        return Run(
            record=record,
            process_result=process_result, callback=callback,
            output_listener=output_listener,
        )

