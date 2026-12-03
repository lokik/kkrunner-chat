"""Persistent run history and lifecycle orchestration."""

from __future__ import annotations

from contextlib import contextmanager, ExitStack, nullcontext
from threading import Lock
import warnings

from kkrunner.files.paths import file_references, is_canonical_path
from kkrunner.files.transport import requires_file_transfer
from kkrunner.execution import RunFileState, RunState
from kkrunner.runs.conflicts import (
    FileReservation, conflicting_runs, filesystem_namespace,
)
from kkrunner.runs import files as run_files, observation as run_observation
from kkrunner.runs.processing import (
    ProcessingPending, complete_processing,
)
from kkrunner.runs.records import CorruptRunRecord, RunRecord, _changed_record
from kkrunner.runs.stores import file_ownership, resolve_record, store_for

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
                     for record in store.iter_records())

    def retrieve_result_files(self, run):
        """Restore missing results, verifying captured digests before replacement."""
        with file_ownership(run, self.store) as (store, _):
            return run_files.retrieve_result_files(resolve_record(run, store), reserve=self._scoped_reservation)

    @contextmanager
    def preprocessing_reservation(self, files, *, local_root=None):
        """Reserve input reads, explicit writes and named output streams for save-only preparation."""
        with self._scoped_reservation(FileReservation.from_declarations(files, local_root=local_root)):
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
            self.forget(reservation, force=True)

    @contextmanager
    def _reservation_transaction(self, required_store=None):
        """Check one candidate and hold its reservation locks through publication."""
        stores = []
        with ExitStack() as locks:
            for store in self._reservation_stores(required_store):
                try:
                    locks.enter_context(store.submission_lock())
                except (CorruptRunRecord, OSError) as exc:
                    if required_store is not None and store.lock_key == required_store.lock_key:
                        raise
                    warnings.warn(f"Cannot check run store conflicts: {exc}", RuntimeWarning)
                else:
                    stores.append(store)

            def check(record):
                conflicts = tuple(self._conflicts(record, stores, locks=locks, all_details=True, required_store=required_store))
                if conflicts:
                    raise DuplicateSubmissionError(record, conflicts)

            yield check

    def _conflicts(self, record, stores, *, all_details, locks=None, required_store=None):
        key = record.key
        if key[0] is None and self.store is not None:
            key = (self.store.lock_key, key[1])
        unreadable = []

        def candidates():
            for store in stores:
                required = required_store is not None and store.lock_key == required_store.lock_key
                def on_error(error):
                    if required or locks is None:
                        unreadable.append(error)
                    else:
                        warnings.warn(f"Cannot check run store conflicts: {error}", RuntimeWarning)
                try:
                    yield from store.active_records(on_error=on_error)
                except (CorruptRunRecord, OSError) as exc:
                    if required or locks is None:
                        raise
                    on_error(exc)
            # Never hold the process-wide lock during tracked history I/O.
            if locks is None:
                with _RESERVATION_LOCK:
                    temporary = tuple(_TEMPORARY_RESERVATIONS.values())
            else:
                locks.enter_context(_RESERVATION_LOCK)  # Hold through publication.
                temporary = _TEMPORARY_RESERVATIONS.values()
            yield from temporary

        yield from conflicting_runs(
            record, (other for other in candidates() if other.key != key), all_details=all_details,
        )
        yield from ((error, ()) for error in unreadable)

    def conflicts(self, record, *, all_details=False):
        """Inspect observed reservations in unspecified order, without making an atomic decision."""
        if isinstance(record, RunRecord):
            record.validate_file_namespace()
        stores = self._reservation_stores(record.store if isinstance(record, RunRecord) else None)
        conflicts = self._conflicts(record, stores, all_details=all_details)
        return tuple(conflicts) if all_details else tuple(other for other, _ in conflicts)

    def reserve(self, record):
        """Reserve preprocessing atomically, before the native submission boundary."""
        if self.store is None:
            raise ValueError("Reservation requires a run store")
        if record.store is not None and record.store.lock_key != self.store.lock_key:
            raise ValueError("Cannot reserve a record owned by another store")

        if not record.can_submit:
            raise ValueError("Only a new run can be reserved; use attach()")
        with self._reservation_transaction(self.store) as check:
            # Project deletion and reassignment use the same submission lock.
            # Only a new tracked run introduces a project reference.
            project_id = record.project_id
            if self.project_repository is not None:
                if project_id is None:
                    raise ValueError("A tracked run must belong to an existing project")
                project_id = self.project_repository.project(project_id).id
            return self.store.save(
                _changed_record(record, file_state=RunFileState.PREPROCESSING, project_id=project_id),
                check=lambda: check(record),
            )

    @contextmanager
    def file_mutation(self, entries, *, remote_of=None):
        """Reserve files for a destructive operation within this client process.

        Entries specify exact absolute paths and file/directory kinds.
        Check existing tracked reservations, then keep a process-local reservation until the operation
        returns. Unrelated submissions remain possible. Other processes cannot
        see the temporary reservation; no run is added to history.
        """
        remote = remote_of is not None
        if remote and not requires_file_transfer(remote_of.execution.target, shared_filesystem=remote_of.files.shared_filesystem):
            raise ValueError("File mutation requires a separate target filesystem")
        entries = tuple(entries)
        if any((entry.local_path if remote else entry.remote_path) is not None
               or not is_canonical_path(entry.remote_path if remote else entry.local_path, remote=remote)
               for entry in entries):
            raise ValueError("File mutation requires canonical absolute paths on one filesystem")
        accesses = (frozenset(), file_references(entries, remote=remote))
        owner = store_for(remote_of, self.store) if remote else None
        scope = (FileReservation(target=accesses, namespace=filesystem_namespace(remote_of))
                 if remote else FileReservation(local=accesses))
        with self._scoped_reservation(scope, owner=owner):
            yield

    def _claim_file_phase(self, record, file_state):
        """Retain an active reservation or atomically admit its new footprint."""
        with (nullcontext() if record.is_active else self._reservation_transaction(record.store)) as check:
            return record.update_files(file_state=file_state, check=check)

    def collect_files(self, run):
        """Finish confirmed output collection, including an explicit download retry.

        Only the filesystem target is required for collection. Native execution
        is never restarted or observed. A captured snapshot is final for
        collection; restoration and postprocessing are separate operations.
        """
        with ExitStack() as ownership:
            store, _ = ownership.enter_context(file_ownership(run, self.store))
            current = resolve_record(run, store)
            if not current.collection_pending():
                if current.file_state == RunFileState.DONE or current.files.outputs.captured_at is not None:
                    return current
                current = self._claim_file_phase(current, RunFileState.FINALIZING)
            current = run_observation.finish_observed_files(current, ownership, retrieve_ended=True)
            if current.file_state.is_finalizing:
                raise ValueError("File collection requires an available target")
            return current

    def retry_postprocessing(self, run, process_result):
        """Return (committed record, result) without rerunning the job."""
        if not callable(process_result):
            raise TypeError("Postprocessing retry requires a callable result processor")
        with file_ownership(run, self.store, busy_error=ProcessingPending("Another client owns postprocessing")) as (store, _):
            record = resolve_record(run, store)
            if record.state == RunState.CANCELLED:
                raise ValueError("Cancelled calculations cannot be postprocessed")
            claimed = self._claim_file_phase(record, RunFileState.POSTPROCESSING)
            # Purely local processing; receipt cleanup, if still needed,
            # belongs to explicit acknowledgement reconciliation.
            return complete_processing(claimed, process_result)

    def reconcile_acknowledgements(self, run):
        """Retry the final receipt ACK for one selected run."""
        record = resolve_record(run, self.store)
        return run_files.acknowledge_receipt(record)

    def refresh(self, records=None, *, on_error=None, retrieve_ended=False):
        """Refresh selected records or scan active history in unspecified order."""
        already_read = records is None
        if already_read:
            records = self.store.active_records(on_error=on_error)
        return run_observation.refresh_records(
            records, already_read=already_read, retrieve_ended=retrieve_ended,
        )

    def forget(self, run, *, force=False):
        """Forget history or a temporary reservation without stopping its owner."""
        if type(force) is not bool:
            raise TypeError("force must be a bool")
        if isinstance(run, FileReservation):
            if not force:
                raise ValueError("Discarding a temporary reservation requires force=True")
            with _RESERVATION_LOCK:
                return _TEMPORARY_RESERVATIONS.pop(run.key, None)
        if force or isinstance(run, CorruptRunRecord):
            store = store_for(run, self.store)
            if store is None:
                raise RuntimeError("No run store is configured")
            return store.forget(run, force=force)
        with file_ownership(run, self.store) as (store, _):
            return store.forget(run)

    def cancel(self, run):
        """Cancel a stored run; an already terminal record needs no backend call."""
        record = resolve_record(run, self.store)
        if record.state.is_terminal:
            return record
        # The live observer retains its file ownership. Without one, confirmed
        # publication makes collection available as a separate operation.
        from kkrunner.client.backend_execution import cancel_native

        status = cancel_native(record.execution)
        return run_observation.apply_file_observation(record, status=status)

    def attach(
        self, run, *, process_result=None,
        callback=None, output_listener=None,
    ):
        """Open a saved execution; wait() acquires file ownership when it starts."""
        from kkrunner.runs.run import Run
        return Run(
            record=resolve_record(run, self.store),
            process_result=process_result, callback=callback,
            output_listener=output_listener,
        )

