"""One client-side Run lifecycle, with optional durable RunRecord storage.

Backend jobs own execution; Run owns observation completion and application
postprocessing.  RunRecord is the authority for committed execution and file facts.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import replace
from enum import Enum, auto
from functools import partial
from threading import Event, RLock

from kkrunner.backends.contracts import ObservationUnavailable
from kkrunner.client.contracts import OutputSubscription
from kkrunner.client.output import OutputObservers

from kkrunner.execution import ExecutionStatus, FailurePhase, RunFileState, RunState
from kkrunner.files.transport import requires_file_transfer
from kkrunner.runs.base import (
    ExecutionOutcome,
    ExecutionResources,
    SubmissionNotStarted,
)
from kkrunner.runs.processing import (
    ProcessingPending, begin_processing, captured_outcome, collection_failure_phase, collect_result_files,
    process_captured_outcome, skipped_collection_fields,
)
from kkrunner.runs.records import RunRecord
from kkrunner.runs.stores import resolve_record
from kkrunner.support.async_utils import run_coro_sync


class _ClientPhase(Enum):
    """Lifetime of this client handle, not the native computation."""
    IDLE = auto()
    ACTIVE = auto()
    SETTLED = auto()
    CLOSED = auto()


class Run:
    """Client-side execution with one completion and processing state machine.

    Every Run owns a RunRecord. Only tracked runs register it in a store.
    Native execution, observation and file completion share one owner.
    The backend binding supplies backend-specific operations.

    preprocess is an optional zero-argument client callback, invoked before
    staging or backend submission. Tracked runs reserve their file footprint
    before invoking it; untracked runs do not participate in conflict checking.
    Its writes must be declared as writable inputs or outputs in ExecutionSpec.

    owned_resources transfers additional application resources to this Run.
    They outlive file finalization and postprocessing. When the client stops
    observing without confirmed completion, it closes handles without deleting
    files potentially still needed by the backend or a future observer.
    """

    def __init__(
        self, execution, *, client, record, manager=None, spec=None,
        process_result=None, callback=None, owned_resources=None,
        preprocess=None, observation_lock=None,
        initial_status=None, output_listener=None, staging_context=None,
    ):
        if record.store is not None and manager is None:
            raise ValueError("A stored record requires its RunManager")
        if process_result is not None and not record.processing_required:
            raise ValueError("Result processing was not declared in RunRecord")
        if owned_resources is not None and not isinstance(owned_resources, ExecutionResources):
            raise TypeError("owned_resources must be ExecutionResources or None")
        self._owned_resources = owned_resources
        self._phase = _ClientPhase.IDLE
        self._file_session = None
        self._staging_context = staging_context
        self._spec = spec
        self.client = client
        self.manager = manager
        self._record = record
        if preprocess is not None and not callable(preprocess):
            raise TypeError("preprocess must be callable")
        self._preprocess = preprocess
        self._process_result = process_result
        self.callback = callback
        self.result = None
        self._exception = None
        # One lock for the client lifecycle and its native operations.
        self._lock = RLock()
        self._observation_lock = observation_lock
        self._binding = execution
        self._loop = None
        self._cancel_future = None
        self._cancel_task = None
        self._observer = None
        self._observation_stopped = Event()
        self._output_observers = OutputObservers(
            output_listener, on_subscription_change=self._output_listeners_changed,
        )
        self._output_requested = None
        self._output_error = None
        if initial_status is not None:
            self._record_native(initial_status)

    @classmethod
    def create(
        cls, spec, *, target=None, backend=None, tracked=False, detached=None, process_result=None,
        callback=None, output_listener=None, owned_resources=None, preprocess=None,
        metadata=None, processing_required=None, run_id=None, project_id=None,
    ):
        """Create an unstarted Run using a new execution client."""
        from kkrunner.client.execution_client import ExecutionClient

        return cls._create(
            ExecutionClient(backend, target=target), spec,
            tracked=tracked, detached=detached, process_result=process_result,
            callback=callback, output_listener=output_listener, owned_resources=owned_resources,
            preprocess=preprocess, metadata=metadata, processing_required=processing_required,
            run_id=run_id, project_id=project_id,
        )

    @classmethod
    def _create(
        cls, client, spec, *, tracked=False, detached=None, process_result=None,
        callback=None, output_listener=None, owned_resources=None, preprocess=None,
        metadata=None, processing_required=None, run_id=None, project_id=None,
    ):
        """Assemble a new Run through one path, with optional tracking."""
        from uuid import uuid4

        from kkrunner.runs.base import ExecutionSpec
        from kkrunner.runs.manager import RunManager
        from kkrunner.targets import require_persistable_target

        if not isinstance(spec, ExecutionSpec):
            spec = ExecutionSpec(spec)

        if isinstance(tracked, RunManager):
            manager = tracked
        elif tracked is True:
            manager = RunManager.get_default()
        elif tracked is False:
            manager = None
        else:
            raise TypeError("tracked must be bool or a RunManager")

        if detached is None:
            detached = client.default_detached
        if type(detached) is not bool:
            raise TypeError("detached must be None or bool")
        from kkrunner.backends.contracts import BackendCapability
        if (detached != client.default_detached
                and BackendCapability.FLEXIBLE_DETACHMENT not in client.backend.supports):
            raise ValueError("Detached policy is fixed by the selected backend")

        if manager is not None:
            if manager.store is None:
                raise ValueError("A tracked Run requires a RunManager with a store")
            require_persistable_target(client.target)
        elif project_id is not None:
            raise ValueError("Project membership requires a tracked Run")
        if processing_required is False and process_result is not None:
            raise ValueError("A result callback requires processing_required=True")

        submission_key = uuid4().hex if manager is not None else None
        from kkrunner.client.backend_execution import ExecutionBinding
        from kkrunner.client.file_context import FileContext

        directory, files = client._submission_files(spec)
        context = FileContext(client.target, spec.staging)
        execution = ExecutionBinding(client.backend, client.target)
        record = RunRecord.new(
            files=files, metadata=metadata,
            processing_required=process_result is not None if processing_required is None else processing_required,
            directory=directory, target=client.target, backend=client.backend,
            run_id=run_id, project_id=project_id, submission_key=submission_key,
            detached=detached,
        )
        return cls(
            execution, client=client, manager=manager, record=record, spec=spec,
            staging_context=context,
            process_result=process_result, callback=callback,
            owned_resources=owned_resources, preprocess=preprocess,
            output_listener=output_listener,
        )

    @property
    def id(self):
        return self._record.id

    @property
    def record(self):
        return self._record

    @property
    def spec(self):
        """Original submission declaration, or None for a restored run."""
        return self._spec

    @property
    def backend_id(self):
        return self._record.execution.backend_id

    @property
    def detached(self):
        return self._record.detached

    @property
    def execution(self):
        return self._record.execution

    @property
    def files(self):
        return self._record.files

    @property
    def exception(self):
        return self._exception

    @property
    def failure_phase(self):
        return self._record.failure_phase

    @property
    def failure_message(self):
        return self._record.message

    @property
    def return_code(self):
        return self._record.return_code

    @property
    def state(self):
        """Native execution facts; file preparation and parsing never change them."""
        return self._record.state

    @property
    def file_state(self):
        return self._record.file_state

    @property
    def file_failure_phase(self):
        return self._record.file_failure_phase

    @property
    def file_message(self):
        return self._record.file_message

    def _set_file_state(self, state, *, files=None):
        with self._lock:
            self._record = self._record.update_files(file_state=state, files=files)

    def _record_native(self, status, *, before=None, backend_id=None):
        with self._lock:
            self._record = self._record.update_native(status, before=before, backend_id=backend_id)
            return self._record

    def _failed_files(self, phase, exc):
        self._exception = exc
        return dict(file_state=RunFileState.FAILED, file_failure_phase=phase,
                    file_message=str(exc))

    def snapshot_file(self, file, *, destination=None):
        from kkrunner.client.file_access import FileAccess
        return FileAccess(self.client.target).snapshot_file(self, file, destination=destination)

    def _needs_native_observation(self, record):
        if not record.state.is_terminal or record.file_state in (RunFileState.NEW, RunFileState.WAITING):
            return True
        # A caller explicitly subscribing to output may still need stream replay
        # even though publication has been confirmed. Collection needs no query.
        return (record.file_state.is_finalizing
                and self._has_output_listeners and record.execution.available
                and record.execution.backend_id is not None)

    def _configure_observation(self, *, starting=False):
        record = self._record
        stdout, stderr = record.files.stream_paths(remote=not record.execution.target.is_local)
        return {
            "stdout_path": stdout,
            "stderr_path": stderr,
            "stdout_offset": 0 if starting or stdout is not None else None,
            "stderr_offset": 0 if starting or stderr is not None else None,
        }

    async def _finish_async(self, *, request=None, on_submitted=None, local_io=None, follow_options=None):
        """Observe execution once, then independently finalize its files."""
        completion = None
        pending = None
        accepted = request is None
        record = self._record
        observe = request is not None or (record.is_active and self._needs_native_observation(record))
        if request is None and observe:
            # Configuration failures remain outside the completion transaction.
            follow_options = self._configure_observation()

        async def mark_accepted():
            nonlocal accepted
            accepted = True
            if on_submitted is not None:
                await on_submitted()

        try:
            if request is None and not record.is_active:
                if record.file_state == RunFileState.FAILED:
                    self._exception = RuntimeError(record.file_message or "Run file processing failed")
                elif record.file_state == RunFileState.POSTPROCESSED:
                    pending = ProcessingPending("Another observer processed this Run")
                else:
                    self.result = captured_outcome(record.files, record)
                return
            # A previously confirmed terminal record needs no backend query.
            # Fresh execution still owns its live call and must drain it.
            if observe:
                try:
                    await self._execute_native(
                        request=request, on_submitted=mark_accepted if request is not None else None,
                        local_io=local_io, follow_options=follow_options,
                    )
                except BaseException as exc:
                    if not accepted:
                        raise
                    self._exception = exc
            # Native observation commits facts before returning. Use one snapshot for
            # both the collection decision and its input, never a projected status.
            record = self._record
            if not record.state.is_terminal:
                if self._exception is None:
                    self.result = ExecutionOutcome.from_files(record.files, record)
                return
            if record.file_state == RunFileState.WAITING:
                pending = ProcessingPending("Backend output is still being published")
                return
            if record.file_state == RunFileState.POSTPROCESSING:
                pending = ProcessingPending("Interrupted processing requires explicit retry")
                return

            if record.file_state != RunFileState.READY:
                def publish_progress(**fields):
                    with self._lock:
                        self._record = self._record.update_files(**fields)

                # Staging owns application streams, not result collection.
                session, self._file_session = self._file_session, None
                close_error = None
                if session is not None:
                    try:
                        session.close()
                    except Exception as exc:
                        close_error = exc
                del session
                fields, error = await collect_result_files(
                    record, close_error=close_error, publish_progress=publish_progress,
                )
                completion = fields
                state = fields["file_state"]
                if state == RunFileState.FAILED:
                    self._exception = error if error is not None else OSError(fields["file_message"])
                    return
                if state == RunFileState.DONE:
                    self.result = captured_outcome(fields["files"], self._record)
                    return
                self._set_file_state(RunFileState.READY, files=fields["files"])
                completion = None
            if self._process_result is None:
                pending = ProcessingPending("Postprocessing requires a client callback")
                self.result = None
                return
            try:
                with self._lock:
                    self._record = begin_processing(self._record)
            except ProcessingPending as exc:
                pending = exc
                self.result = None
                return
            except BaseException as exc:
                self.result = None
                completion = self._failed_files(FailurePhase.POSTPROCESSING, exc)
                return
            self.result, completion, error = process_captured_outcome(self._record, self._process_result)
            if error is not None:
                self._exception = error
        except BaseException as exc:
            if not accepted:
                raise
            self._exception = exc
            if self.state.is_terminal:
                # Interrupted collection publishes progress through publish_progress.
                # Preserve a classified result if its subsequent publication failed.
                files = completion.get("files") if completion is not None else None
                transfers = requires_file_transfer(self.execution.target, shared_filesystem=self.files.shared_filesystem)
                completion = self._failed_files(collection_failure_phase(transfers, self.file_state), exc)
                if files is not None:
                    completion["files"] = files
        finally:
            if accepted:
                await self._settle_async(completion, pending=pending)

    async def _settle_async(self, completion, *, pending=None):
        """Release resources, publish completion, and then release file ownership."""
        receipt = None
        try:
            with self._end_file_ownership(suppress_errors=True) as close_error:
                if close_error is not None:
                    if self._exception is None:
                        self._exception = close_error
                    if (self.state.is_terminal and self._record.is_active
                            and (completion is None or completion["file_state"] != RunFileState.FAILED)):
                        files = completion.get("files") if completion is not None else None
                        completion = self._failed_files(
                            collection_failure_phase(
                                requires_file_transfer(self.execution.target, shared_filesystem=self.files.shared_filesystem),
                                self.file_state,
                            ), close_error,
                        )
                        if files is not None:
                            completion["files"] = files
                record = self._record
                if record.is_active and completion is not None:
                    try:
                        # Commit before releasing the file reservation.
                        cleanup_error = self._persist_completion(record, **completion)
                    except BaseException:
                        if record.store is not None:
                            with self._lock:
                                self._record = resolve_record(record, record.store)
                        raise
                    if cleanup_error is not None and self._exception is None:
                        self._exception = cleanup_error
                    if record.store is not None:
                        receipt = self._record
                elif record.store is not None:
                    with self._lock:
                        self._record = resolve_record(record, record.store)
                        if self._record.file_state == RunFileState.READY:
                            receipt = self._record
        except BaseException as exc:
            if self._exception is None:
                self._exception = exc
        try:
            # Receipt cleanup is independent of file ownership. A slow or
            # unavailable backend must not prevent another client claiming
            # already captured files for processing.
            if receipt is not None:
                try:
                    await self.manager._acknowledge_receipts_async(receipt, result=True, client=self.client)
                except BaseException as exc:
                    if self._exception is None:
                        self._exception = exc
        finally:
            # An operational failure takes precedence over an unavailable result.
            if self._exception is None:
                self._exception = pending
            try:
                if self.callback is not None:
                    self.callback(self.result)
            except Exception:
                import logging
                logging.getLogger(__name__).exception("Completion observer failed")
            finally:
                with self._lock:
                    self._phase = _ClientPhase.SETTLED

    def submit(self, *, validate_inputs=None, on_submitted=None):
        """Launch independently; do not start an observer."""
        return run_coro_sync(self.submit_async(
            validate_inputs=validate_inputs, on_submitted=on_submitted,
        ))

    async def submit_async(self, *, validate_inputs=None, on_submitted=None):
        if not self.detached:
            from kkrunner.backends.contracts import UnsupportedCapability
            raise UnsupportedCapability("This execution requires run() or run_async()")
        await self._submit_impl(validate_inputs, observe=False, on_submitted=on_submitted)

    async def _submit_impl(self, validate_inputs=None, *, observe=True, on_submitted=None):
        with self._lock:
            if self._phase is _ClientPhase.CLOSED:
                raise RuntimeError("Run is closed")
            if self._phase is _ClientPhase.SETTLED and isinstance(self._exception, asyncio.CancelledError):
                raise self._exception
            if self._phase is not _ClientPhase.IDLE:
                raise RuntimeError("Run already submitted")
            if self._record.state != RunState.NEW or self._record.file_state != RunFileState.NEW:
                raise RuntimeError(f"Run is already {self._record.state.value}")
            if self._spec is None:
                raise SubmissionNotStarted("An observation-only Run cannot submit")
            self._phase = _ClientPhase.ACTIVE
        manager = self.manager
        try:
            if self._file_session is None:
                from kkrunner.client.file_session import FileSession

                self._file_session = FileSession(self._staging_context, self.files, self.execution.directory)
                self._staging_context = None
            if manager is not None:
                directory, files = await self._file_session.submission_footprint_async()
                with self._lock:
                    if self.state == RunState.CANCELLED:
                        raise asyncio.CancelledError("Run was cancelled before reservation")
                    self._record = replace(
                        self._record, files=files,
                        execution=replace(self._record.execution, directory=directory),
                    )
                    proposed = self._record
                # Keep staging ownership from the instant the reservation becomes visible.
                self._claim_observation()
                # Reservation and duplicate-submit checks are atomic at the store.
                reserved = await manager.reserve_async(proposed, preprocessing=True, recover_conflicts=True)
                with self._lock:
                    cancelled = self.state == RunState.CANCELLED
                    self._record = reserved
                    if cancelled:
                        self._record_native(ExecutionStatus(RunState.CANCELLED))
            else:
                self._set_file_state(RunFileState.PREPROCESSING)
            if self.state == RunState.CANCELLED:
                raise asyncio.CancelledError("Run was cancelled before preprocessing")
            if self._preprocess is not None:
                self._preprocess()
            if self.state == RunState.CANCELLED:
                raise asyncio.CancelledError("Run was cancelled during preprocessing")
            # Only disk-backed history requires a durability barrier.
            request = await self._file_session.prepare_submission_async(
                spec=self._spec,
                allow_live_streams=self.client.backend.implementation.execution_mode == "direct",
                sync=self._record.durable,
                digest_inputs=self._record.requires_file_digests or validate_inputs is not None,
            )
            if self._record.store is None:
                with self._lock:
                    self._record = replace(self._record, execution=replace(
                        self._record.execution, directory=self._file_session.working_directory,
                    ))
            self._set_file_state(RunFileState.PREPROCESSING, files=self._file_session.files)

            if self.state == RunState.CANCELLED:
                raise asyncio.CancelledError("Run was cancelled before submission")
            try:
                local_io = None
                if not self._file_session.is_local:
                    # The committed manifest is sufficient for remote collection.
                    session, self._file_session = self._file_session, None
                    session.close()
                elif self.client.backend.implementation.execution_mode == "direct":
                    from kkrunner.client.execution_request import local_call_io

                    local_io = partial(local_call_io, self._spec, self.execution.directory)
                follow_options = self._configure_observation(starting=True)
            except SubmissionNotStarted:
                raise
            except Exception as exc:
                raise SubmissionNotStarted(str(exc)) from exc
            if validate_inputs is not None:
                validate_inputs(self.files)
                if self.state == RunState.CANCELLED:
                    raise asyncio.CancelledError("Run was cancelled before submission")

            async def accepted():
                if manager is not None:
                    await manager._acknowledge_receipts_async(self._record, submission=True, client=self.client)
                if on_submitted is not None:
                    # Notification is not part of the launch transaction.
                    try:
                        on_submitted(self)
                    except Exception:
                        import logging
                        logging.getLogger(__name__).exception("Submission observer failed")

            if observe:
                await self._finish_async(request=request, on_submitted=accepted,
                                         local_io=local_io, follow_options=follow_options)
            else:
                await self._execute_native(
                    request=request, on_submitted=accepted, submit_only=True, local_io=local_io,
                    follow_options=follow_options,
                )
                session, self._file_session = self._file_session, None
                if session is not None:
                    session.close()
                self._release_observation()
        except BaseException as exc:
            # Completion owns accepted observations; do not settle them twice.
            if self._phase is _ClientPhase.SETTLED:
                raise
            if self._finish_failed_submission(exc):
                raise self._exception from exc
            raise
        finally:
            self._end_active_call()

    def _finish_failed_submission(self, exc):
        """Settle a rejected, cancelled or uncertain submission without notifying completion."""
        record = self._record
        submitted = (record.state != RunState.NEW
                     and not (record.state == RunState.CANCELLED
                              and record.execution.backend_id is None))
        definitely_absent = isinstance(exc, SubmissionNotStarted) or not submitted
        cancelled = definitely_absent and record.state == RunState.CANCELLED
        self._exception = asyncio.CancelledError("Run was cancelled before submission") if cancelled else exc
        try:
            with self._end_file_ownership(suppress_errors=True) as close_error:
                if close_error is not None:
                    import logging
                    logging.getLogger(__name__).warning(
                        "File cleanup after failed submission also failed: %s", close_error,
                    )
                if definitely_absent:
                    session = self._file_session
                    files = record.files if session is None else session.files
                    if not submitted and not cancelled:
                        fields = dict(
                            files=files.skip_pending_files(),
                            file_state=RunFileState.FAILED,
                            file_failure_phase=FailurePhase.PREPROCESSING,
                            file_message=str(exc),
                        )
                    else:
                        # Only existing file failures need a collection phase.
                        # Unmapped declarations have no such failures.
                        transfers = requires_file_transfer(
                            record.execution.target, shared_filesystem=files.shared_filesystem,
                        )
                        fields = skipped_collection_fields(files, transfers_files=transfers)
                    cleanup_error = self._persist_completion(self._record, **fields)
                    if cleanup_error is not None:
                        raise cleanup_error
                # Otherwise retain the files needed by a possibly live producer.
        finally:
            with self._lock:
                self._phase = _ClientPhase.SETTLED
        return cancelled

    def _end_active_call(self):
        """Release a non-settling call without reopening a completed handle."""
        with self._lock:
            if self._phase is _ClientPhase.ACTIVE:
                self._phase = _ClientPhase.IDLE

    @contextmanager
    def _end_file_ownership(self, *, preserve=True, suppress_errors=False):
        """Close streams, allow a final record commit, then release resources and ownership.

        The caller decides how a stream-close failure affects its operation.
        A completion commit may consume the resources before releasing the reservation.
        """
        try:
            try:
                if self._file_session is not None:
                    self._file_session.close()
            except BaseException as exc:
                close_error = exc
            else:
                close_error = None
            yield close_error
        finally:
            # File progress has been published; the working session is no
            # longer owned by this handle, even if resource cleanup fails.
            self._file_session = None
            self._staging_context = None
            try:
                self._release_resources(preserve=preserve, suppress_errors=suppress_errors)
            finally:
                self._release_observation()

    def _claim_observation(self):
        if self.manager is not None and self._observation_lock is None:
            _, self._observation_lock = self.manager._claim_client_files(self._record)

    def _release_observation(self):
        lock = self._observation_lock
        self._observation_lock = None
        if lock is not None:
            lock.release()

    def _release_resources(self, *, preserve=False, suppress_errors=False):
        """Consume this Run's application resource ownership."""
        resources, self._owned_resources = self._owned_resources, None
        if resources is not None:
            resources.close(suppress_errors=suppress_errors, detach=preserve)

    def _persist_completion(self, record, *, file_state, files=None,
                            file_failure_phase=None, file_message=None):
        """Release resources and publish file completion within _end_file_ownership."""
        preserve = record.store is not None and (
            record.durable or file_failure_phase in (FailurePhase.DOWNLOAD, FailurePhase.POSTPROCESSING)
        )
        cleanup_error = None
        try:
            self._release_resources(preserve=preserve,
                                    suppress_errors=(file_state == RunFileState.FAILED
                                                     or (record.store is None and self.exception is not None)))
        except BaseException as exc:
            cleanup_error = exc
            file_state, file_failure_phase, file_message = RunFileState.FAILED, FailurePhase.FILES, str(exc)
        with self._lock:
            if record.store is None:
                record = self._record
            self._record = record.update_files(
                files=files, file_state=file_state,
                file_failure_phase=file_failure_phase, file_message=file_message,
            )
        if cleanup_error is None and self._record.file_state == RunFileState.FAILED and self._exception is None:
            cleanup_error = OSError(self._record.file_message or "Run file processing failed")
        return cleanup_error

    def _result_or_raise(self):
        if self._exception is not None:
            raise self._exception
        return self.result

    def wait(self):
        """Observe and finalize an already submitted execution in this thread."""
        if self._phase is _ClientPhase.SETTLED:
            return self._result_or_raise()
        return run_coro_sync(self.wait_async())

    async def wait_async(self):
        with self._lock:
            if self._phase is _ClientPhase.SETTLED:
                return self._result_or_raise()
            if self._phase is _ClientPhase.CLOSED:
                raise RuntimeError("Run is closed")
            if self._phase is _ClientPhase.ACTIVE:
                raise RuntimeError("Run already has an active caller")
            if self.backend_id is None:
                raise RuntimeError("Run has not been submitted")
            self._phase = _ClientPhase.ACTIVE
        try:
            self._claim_observation()
            # A rejected claim has not started an observation and must not
            # consume this handle's resources. Only the owner may proceed.
            try:
                if self._record.store is not None:
                    with self._lock:
                        self._record = resolve_record(self._record, self._record.store)
                await self._finish_async()
            except BaseException as exc:
                if self._phase is not _ClientPhase.SETTLED:
                    self._exception = exc
                    try:
                        with self._end_file_ownership(suppress_errors=True) as close_error:
                            if close_error is not None:
                                import logging
                                logging.getLogger(__name__).warning(
                                    "File cleanup after failed observation also failed: %s", close_error,
                                )
                    finally:
                        with self._lock:
                            self._phase = _ClientPhase.SETTLED
                raise
        finally:
            self._end_active_call()
        return self._result_or_raise()

    def run(self, *, validate_inputs=None, on_submitted=None):
        """Execute in the caller's thread, without starting client monitors."""
        if self._phase is _ClientPhase.SETTLED:
            return self._result_or_raise()
        return run_coro_sync(self.run_async(
            validate_inputs=validate_inputs, on_submitted=on_submitted,
        ))

    async def run_async(self, *, validate_inputs=None, on_submitted=None):
        """Stage, observe and finalize in the caller's asyncio loop."""
        if self._phase is _ClientPhase.SETTLED:
            return self._result_or_raise()
        if self.backend_id is not None:
            return await self.wait_async()
        await self._submit_impl(validate_inputs, on_submitted=on_submitted)
        return self._result_or_raise()

    def refresh(self):
        """Explicitly refresh native execution and tracked file progress."""
        record = self._record
        if record.store is not None:
            refreshed, = self.manager.refresh((record,))
            # A local observation may have committed newer facts during the query.
            with self._lock:
                self._record = (refreshed if self._record is record else
                                resolve_record(record, record.store))
        elif record.execution.backend_id is not None:
            if not (record.state.is_terminal and record.return_code is not None
                    and record.file_state != RunFileState.WAITING):
                observed = run_coro_sync(self._binding.status(record.execution.backend_id))
                if observed is not None:
                    self._record_native(observed, before=record)
        return self.state

    def close(self):
        """Close the client handle after its own work settles, without cancelling the job."""
        with self._lock:
            if self._phase in (_ClientPhase.CLOSED, _ClientPhase.SETTLED):
                return
            if self._phase is _ClientPhase.ACTIVE:
                raise RuntimeError(f"Cannot close resources while Run is {self.state.value}")
            self._phase = _ClientPhase.CLOSED
        with self._end_file_ownership(preserve=self.backend_id is not None) as close_error:
            if close_error is not None:
                raise close_error

    @property
    def _has_output_listeners(self):
        return self._output_observers.has_listeners and not self._observation_stopped.is_set()

    def _observation_lost(self, message, *, before=None, backend_id=None):
        with self._lock:
            record = self.record
            if not record.state.is_terminal:
                # A lost submission reply without an identity remains recoverable.
                state = (RunState.SUBMITTING
                         if record.state == RunState.SUBMITTING and record.execution.backend_id is None and backend_id is None
                         else RunState.UNKNOWN)
                self._record_native(
                    replace(record.observed_status(), state=state, failure_phase=None, message=message),
                    before=before, backend_id=backend_id,
                )

    def add_output_listener(self, callback):
        self._output_observers.add(callback)

    def remove_output_listener(self, callback):
        """Unsubscribe without stopping observation of the calculation."""
        self._output_observers.remove(callback)

    def _output_listeners_changed(self):
        loop = self._loop
        if loop is None:
            return
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if current is loop:
            self._update_output_subscription()
        else:
            self._schedule(self._update_output_subscription)

    def _update_output_subscription(self):
        if self._output_requested is not None:
            self._output_requested.set(self._has_output_listeners)

    def _observed_output(self, data, kind):
        if not self._observation_stopped.is_set():
            self._output_observers.emit_bytes(data, kind)

    async def _monitor_native(self, request, on_submitted=None, *, follow_options, submit_only=False, local_io=None):
        before = self.record
        if request is not None:
            try:
                identity, status = await self._binding.submit(
                    dict(request, submission_key=before.execution.submission_key),
                    self._observed_output, detached=before.detached,
                    output_requested=self._output_requested,
                    submit_only=submit_only, local_io=local_io, follow_options=follow_options,
                )
            except SubmissionNotStarted as exc:
                self._record_native(exc.status or ExecutionStatus(
                    RunState.FAILED, failure_phase=FailurePhase.SUBMISSION, message=str(exc),
                ))
                raise
            except ObservationUnavailable as exc:
                self._observation_lost(str(exc), before=before, backend_id=exc.backend_id)
                raise
            except BaseException as exc:
                self._observation_lost(str(exc), before=before)
                raise
            self._record_native(status, before=before, backend_id=identity)
            if on_submitted is not None:
                await on_submitted()
        before = self.record
        with self._lock:
            # Dispatch queued cancellation and register the observer atomically.
            # A detached or submit-only call still dispatches queued requests.
            self._ensure_cancel_task(starting=True)
            if submit_only:
                return
            detached = self._observation_stopped.is_set() and self._can_stop_observation()
            if not detached:
                self._observer = asyncio.create_task(self._binding.observe(
                    self.backend_id, self._observed_output, output_requested=self._output_requested,
                    follow_options=follow_options, detached=before.detached,
                ))
        if detached:
            self._observation_lost("Observation detached", before=before)
            return
        try:
            status, output_error = await self._observer
        except asyncio.CancelledError as exc:
            if not self._observation_stopped.is_set():
                self._observation_lost(str(exc), before=before)
                raise
            self._observation_lost("Observation detached", before=before)
            return
        except Exception as exc:
            self._output_error = self._output_error or exc
            queried = self.record
            observed = queried.observed_status()
            if not observed.state.is_terminal or observed.output_pending:
                try:
                    status = await self._binding.status(queried.execution.backend_id)
                except Exception:
                    status = None
                if status is not None and (status.state.is_terminal or status.file_error is not None):
                    self._record_native(status, before=queried)
            self._observation_lost(str(exc), before=before)
            return
        except BaseException as exc:
            self._observation_lost(str(exc), before=before)
            raise
        self._output_error = self._output_error or output_error
        if not status.state.is_terminal and not self.state.is_terminal:
            status = replace(status, state=RunState.UNKNOWN, failure_phase=None,
                             message=status.message or "Observation ended without terminal backend status")
        self._record_native(status, before=before)

    async def _execute_native(self, *, follow_options, request=None, on_submitted=None, submit_only=False, local_io=None):
        """Submit or observe, committing native facts to the owning RunRecord."""
        if submit_only and not self.detached:
            from kkrunner.backends.contracts import UnsupportedCapability
            raise UnsupportedCapability("This execution requires run() or run_async()")
        with self._lock:
            if self._loop is not None:
                raise RuntimeError("Run already has an active caller")
            if submit_only or request is not None or self.backend_id is None:
                if self.state == RunState.CANCELLED:
                    raise SubmissionNotStarted("Run was cancelled before submission")
                if (self.state != RunState.NEW or request is None
                        or self.backend_id is not None):
                    raise RuntimeError("Run is not prepared for submission")
                # Publish SUBMITTING and register its active caller atomically.
                # A cancelled or uncertain submission cannot be replayed.
                self._record = self._record.begin_submission()
            # Publish the loop before taking the listener snapshot: a foreign
            # thread changing listeners during initialization must schedule an update.
            self._loop = asyncio.get_running_loop()
            # Standalone submission does not subscribe.
            self._output_requested = None if submit_only else OutputSubscription(self._has_output_listeners)
        completed = False
        try:
            try:
                await self._monitor_native(request, on_submitted, submit_only=submit_only,
                                           local_io=local_io, follow_options=follow_options)
            finally:
                with self._lock:
                    self._observer = None
                    self._output_requested = None
                    # Only dispatched requests may be awaited here. A queued
                    # request will be resolved when this caller releases its loop.
                    cancellation = self._cancel_future if self._cancel_task is not None else None
                try:
                    if cancellation is not None and not cancellation.done():
                        # Wait for the published result, regardless of which
                        # event loop dispatched the native operation.
                        barrier = asyncio.gather(asyncio.wrap_future(cancellation), return_exceptions=True)
                        interrupted = None
                        while not barrier.done():
                            try:
                                await asyncio.shield(barrier)
                            except asyncio.CancelledError as exc:
                                interrupted = exc
                        if interrupted is not None:
                            raise interrupted
                finally:
                    try:
                        await self._binding.close()
                    except BaseException as exc:
                        self._output_error = self._output_error or exc
            completed = True
        finally:
            if not submit_only or not completed:
                try:
                    if not self._observation_stopped.is_set():
                        self._output_observers.finish_bytes()
                except BaseException as exc:
                    self._output_error = self._output_error or exc
            with self._lock:
                self._loop = None
                future = self._cancel_future if self._cancel_task is None else None
                terminal = self.state.is_terminal
            if future is not None and not future.done():
                if terminal:
                    future.set_result(None)
                else:
                    future.set_exception(RuntimeError(
                        "Observation ended before cancellation was dispatched"
                    ))

    def _ensure_cancel_task(self, *, starting=False):
        with self._lock:
            future = self._cancel_future
            if (future is None or future.done() or self._cancel_task is not None
                    or self.backend_id is None or (not starting and self._observer is None)):
                return
            if not self.state.is_terminal:
                task = asyncio.create_task(self._cancel_and_publish(self.backend_id))
                self._cancel_task = task
                task.add_done_callback(lambda task: self._cancel_completed(task, future))
                return
        future.set_result(None)

    def _cancel_completed(self, task, future):
        # Resolve the particular request, not whichever request is current
        # when this callback runs. A caller may immediately submit another.
        try:
            result = task.result()
        except BaseException as exc:
            future.set_exception(exc)
        else:
            future.set_result(result)
        finally:
            # Release the task at its own completion, not at observer teardown.
            # A Future callback may already have installed another request.
            with self._lock:
                if self._cancel_future is future:
                    self._cancel_task = None

    async def _cancel_and_publish(self, backend_id):
        before = self.record
        status = await self._binding.cancel(backend_id, detached=before.detached)
        if status is not None:
            with self._lock:
                record = self._record_native(status, before=before)
                if self.manager is not None and record.store is not None and record.execution.backend_id is not None:
                    self._record = self.manager._apply_file_observation(record)
        return status

    def cancel(self):
        """Cancel in the active caller loop, or synchronously when idle."""
        with self._lock:
            future = self._cancel_future
            if future is not None and not future.done():
                return future
            future = Future()
            future.set_running_or_notify_cancel()
            if self.state.is_terminal:
                future.set_result(None)
                return future
            self._cancel_future = future
            self._cancel_task = None
            before_submission = self.state == RunState.NEW
            if before_submission:
                try:
                    if self._phase is _ClientPhase.CLOSED:
                        raise RuntimeError("Run is closed")
                    self._record_native(replace(self._record.observed_status(), state=RunState.CANCELLED))
                    # Claim cleanup only when no active caller already owns it.
                    idle = self._phase is _ClientPhase.IDLE
                    if idle:
                        self._phase = _ClientPhase.ACTIVE
                except BaseException as exc:
                    future.set_exception(exc)
                    return future
            else:
                if self._loop is not None:
                    self._schedule(self._ensure_cancel_task)
                    return future
                if self.backend_id is None:
                    future.set_exception(RuntimeError("No execution reference available for cancellation"))
                    return future
                self._cancel_task = future  # dispatched outside the observation loop
                backend_id = self.backend_id

        if before_submission:
            try:
                if idle:
                    self._finish_failed_submission(asyncio.CancelledError("Run was cancelled before submission"))
            except BaseException as exc:
                future.set_exception(exc)
            else:
                future.set_result(None)
            return future

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            try:
                future.set_result(run_coro_sync(self._cancel_and_publish(backend_id)))
            except BaseException as exc:
                future.set_exception(exc)
            finally:
                with self._lock:
                    if self._cancel_future is future:
                        self._cancel_task = None
        else:
            task = loop.create_task(self._cancel_and_publish(backend_id))
            with self._lock:
                self._cancel_task = task
            task.add_done_callback(lambda task: self._cancel_completed(task, future))
        return future

    def _schedule(self, action):
        loop = self._loop
        if loop is not None:
            try:
                loop.call_soon_threadsafe(action)
            except RuntimeError:
                pass  # Observation has already closed its loop.

    def _can_stop_observation(self):
        # A reattached observer does not own the original process lifetime,
        # even if that producer was launched in attached mode.
        return self.detached or self.spec is None

    def stop_observation(self):
        """Stop listeners; interrupt observation only if the execution survives."""
        with self._lock:
            if self._observation_stopped.is_set():
                return
            self._observation_stopped.set()
            observer = self._observer
        self._output_listeners_changed()
        if observer is not None and self._can_stop_observation():
            self._schedule(observer.cancel)


__all__ = ["Run"]
