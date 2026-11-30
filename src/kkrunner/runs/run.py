"""One client-side Run lifecycle, with optional durable RunRecord storage.

Backend jobs own execution; Run owns observation completion and application
postprocessing.  RunRecord is the authority for committed execution and file facts.
"""

from __future__ import annotations

import asyncio
import os
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from threading import Event, RLock

from kkrunner.backends.contracts import ObservationUnavailable
from kkrunner.client.contracts import OutputSubscription
from kkrunner.client.output import OutputObservers

from kkrunner.execution import ExecutionStatus, FailurePhase, RunFileState, RunState
from kkrunner.files.streams import _close_distinct
from kkrunner.files.transport import requires_file_transfer
from kkrunner.runs.base import (
    ExecutionOutcome,
    SubmissionNotStarted,
)
from kkrunner.runs.files import acknowledge_receipts
from kkrunner.runs.processing import (
    ProcessingPending, captured_outcome, check_processing, collection_failure_phase, collect_result_files,
    process_captured_outcome, skipped_collection_fields, verify_processing_files,
)
from kkrunner.runs.records import RunRecord
from kkrunner.runs.stores import resolve_record
from kkrunner.support.async_utils import finish_blocking, run_blocking
from kkrunner.support.client_loop import (
    run_on_client_loop, run_on_client_loop_sync, schedule_on_client_loop,
)


class Run:
    """Client-side execution with one completion and processing state machine.

    Every Run owns a RunRecord. Only tracked runs register it in a store.
    Native execution, observation and file completion share one owner.
    The caller serializes run(), submit(), wait() and close() and consumes
    the result once. Use a fresh handle for another observation or retry.
    cancel(), stop_observation() and listener changes may run concurrently.
    The backend binding supplies backend-specific operations.

    preprocess is an optional zero-argument client callback, invoked before
    staging or backend submission. Tracked runs reserve their file footprint
    before invoking it; untracked runs do not participate in conflict checking.
    Its writes must be declared as writable inputs or outputs in ExecutionSpec.

    Application files and working directories remain caller-owned. A Run
    releases only I/O handles acquired by its own execution operations.
    """

    def __init__(
        self, execution, *, client, record, manager=None, spec=None,
        process_result=None, callback=None,
        preprocess=None, observation_lock=None,
        initial_status=None, output_listener=None, submission_staging=None,
    ):
        if record.store is not None and manager is None:
            raise ValueError("A stored record requires its RunManager")
        if process_result is not None and not record.processing_required:
            raise ValueError("Result processing was not declared in RunRecord")
        self._submission_staging = submission_staging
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
        # Record transactions may block on the store; observer control must
        # not wait for the submission or observation commits.
        self._lock = RLock()
        self._control_lock = RLock()
        self._observation_lock = observation_lock
        self._binding = execution
        self._native_active = False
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
        callback=None, output_listener=None, preprocess=None,
        metadata=None, processing_required=None, run_id=None, project_id=None,
    ):
        """Create an unstarted Run using a new execution client."""
        from kkrunner.client.execution_client import ExecutionClient

        return cls._create(
            ExecutionClient(backend, target=target), spec,
            tracked=tracked, detached=detached, process_result=process_result,
            callback=callback, output_listener=output_listener,
            preprocess=preprocess, metadata=metadata, processing_required=processing_required,
            run_id=run_id, project_id=project_id,
        )

    @classmethod
    def _create(
        cls, client, spec, *, tracked=False, detached=None, process_result=None,
        callback=None, output_listener=None, preprocess=None,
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
        if (detached != client.default_detached
                and not client.backend.implementation.flexible_detachment):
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

        directory, files = client._submission_files(spec)
        staging = spec.staging.canonicalized(client.target)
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
            submission_staging=staging,
            process_result=process_result, callback=callback,
            preprocess=preprocess,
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

    def _set_file_state(self, file_state, *, files=None, file_failure_phase=None, file_message=None):
        """Publish classified file progress against the current RunRecord."""
        with self._lock:
            self._record = self._record.update_files(
                files=files, file_state=file_state,
                file_failure_phase=file_failure_phase, file_message=file_message,
            )
            if self._exception is None and self._record.file_state == RunFileState.FAILED:
                self._exception = OSError(self._record.file_message or "Run file processing failed")

    def _record_native(self, status, *, before=None, backend_id=None):
        with self._lock:
            self._record = self._record.update_native(status, before=before, backend_id=backend_id)
            return self._record

    def _failed_files(self, exc, *, files=None, phase=None):
        """Classify a completion error without discarding collected evidence."""
        if phase is None:
            record = self._record
            if record.file_state == RunFileState.POSTPROCESSING:
                phase = FailurePhase.POSTPROCESSING
            else:
                transfers = requires_file_transfer(
                    record.execution.target, shared_filesystem=record.files.shared_filesystem,
                )
                phase = collection_failure_phase(transfers, record.file_state)
        fields = dict(file_state=RunFileState.FAILED, file_failure_phase=phase,
                      file_message=str(exc))
        if files is not None:
            fields["files"] = files
        return fields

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

    async def _finish_async(self, *, request=None, handles=(), on_submitted=None, local_io=None, follow_options=None):
        """Observe execution once, then independently finalize its files."""
        receipt = None
        pending = None
        accepted = request is None
        if accepted:
            # A failed observation setup must release the claimed files without
            # classifying an unobserved producer or notifying completion.
            try:
                record = self._record
                observe = record.is_active and self._needs_native_observation(record)
                if observe:
                    follow_options = self._configure_observation()
            except BaseException as exc:
                self._exception = exc
                await run_blocking(self._release_observation)
                raise
        else:
            record = self._record
            observe = True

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
                    self.result = await run_blocking(captured_outcome, record.files, record)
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
                # Release application output handles before collecting files.
                closing, handles = handles, ()
                close_error = None
                try:
                    _, interrupted = await finish_blocking(_close_distinct, closing)
                    if interrupted is not None and self._exception is None:
                        self._exception = interrupted
                except Exception as exc:
                    close_error = exc
                fields, error = await collect_result_files(
                    record, close_error=close_error, publish_progress=self._set_file_state,
                )
                receipt, interrupted = await finish_blocking(self._complete_collection, fields, error)
                if interrupted is not None and self._exception is None:
                    self._exception = interrupted
                if receipt is None or receipt.file_state != RunFileState.READY or interrupted is not None:
                    return
            else:
                receipt = record
            if self._process_result is None:
                pending = ProcessingPending("Postprocessing requires a client callback")
                return
            (receipt, pending), interrupted = await finish_blocking(self._complete_processing)
            if interrupted is not None and self._exception is None:
                self._exception = interrupted
        except BaseException as exc:
            if not accepted:
                if await run_blocking(self._finish_failed_submission, exc, handles=handles):
                    raise self._exception from exc
                raise
            self._exception = exc
            if self.state.is_terminal and self._record.is_active:
                # Interrupted collection already published any partial progress.
                closing, handles = handles, ()
                if closing:
                    try:
                        await finish_blocking(_close_distinct, closing)
                    except BaseException:
                        pass  # The original failure takes precedence.
                receipt, _ = await finish_blocking(self._publish_completion, **self._failed_files(exc))
        finally:
            if accepted:
                await self._settle_async(receipt, handles=handles, pending=pending)

    def _complete_collection(self, fields, error):
        """Consume and publish the collection result while still owning the files."""
        state = fields["file_state"]
        if state == RunFileState.FAILED:
            self._exception = error if error is not None else OSError(fields["file_message"])
        elif state == RunFileState.DONE:
            try:
                self.result = captured_outcome(fields["files"], self._record)
            except BaseException as exc:
                self._exception = exc
                fields = self._failed_files(exc, files=fields["files"])
        return self._publish_completion(**fields)

    def _complete_processing(self):
        """Claim, execute and publish one processor attempt under file ownership."""
        try:
            check_processing(self._record)
            verify_processing_files(self._record)
        except ProcessingPending as exc:
            self.result = None
            receipt = self._record if self.file_state == RunFileState.READY else None
            return receipt, exc
        except BaseException as exc:
            self.result = None
            self._exception = exc
            fields = self._failed_files(exc, phase=FailurePhase.POSTPROCESSING)
        else:
            if self._publish_completion(file_state=RunFileState.POSTPROCESSING) is None:
                return None, None
            try:
                self.result, fields, error = process_captured_outcome(self._record, self._process_result)
            except BaseException as exc:
                self.result = None
                self._exception = exc
                fields = self._failed_files(exc, phase=FailurePhase.POSTPROCESSING)
            else:
                if error is not None:
                    self._exception = error
        return self._publish_completion(**fields), None

    def _publish_completion(self, **fields):
        """Return only a confirmed commit; uncertain writes must not be acknowledged."""
        if not self._record.is_active:
            return None
        try:
            self._set_file_state(**fields)
        except BaseException as exc:
            if self._exception is None:
                self._exception = exc
            # Reconcile the uncertain write at its own operation boundary.
            if self._record.store is not None:
                try:
                    with self._lock:
                        self._record = resolve_record(self._record, self._record.store)
                except BaseException:
                    pass  # Keep the original publication failure.
            return None
        return self._record

    def _settle_files(self, receipt, handles):
        """Close remaining streams and release file ownership."""
        try:
            with self._end_file_ownership(handles) as close_error:
                if close_error is not None:
                    if self._exception is None:
                        self._exception = close_error
                    if self.state.is_terminal and self._record.is_active:
                        receipt = self._publish_completion(**self._failed_files(close_error))
        except BaseException as exc:
            if self._exception is None:
                self._exception = exc
        return receipt

    async def _settle_async(self, receipt, *, handles=(), pending=None):
        receipt, interrupted = await finish_blocking(self._settle_files, receipt, handles)
        if interrupted is not None and self._exception is None:
            self._exception = interrupted
        # Receipt cleanup is independent of file ownership. A slow or
        # unavailable backend must not prevent another client claiming
        # already captured files for processing.
        if receipt is not None:
            try:
                await acknowledge_receipts(receipt, result=True, client=self.client)
            except BaseException as exc:
                if self._exception is None:
                    self._exception = exc
        # An operational failure takes precedence over an unavailable result.
        if self._exception is None:
            self._exception = pending
        try:
            if self.callback is not None:
                await run_blocking(self.callback, self.result)
        except Exception:
            import logging
            logging.getLogger(__name__).exception("Completion observer failed")

    def submit(self, *, validate_inputs=None, on_submitted=None):
        """Launch independently; do not start an observer."""
        return run_on_client_loop_sync(
            self._submit_only, validate_inputs=validate_inputs, on_submitted=on_submitted,
        )

    async def submit_async(self, *, validate_inputs=None, on_submitted=None):
        return await run_on_client_loop(
            self._submit_only, validate_inputs=validate_inputs, on_submitted=on_submitted,
        )

    async def _submit_only(self, *, validate_inputs=None, on_submitted=None):
        if not self.detached:
            from kkrunner.backends.contracts import UnsupportedCapability
            raise UnsupportedCapability("This execution requires run() or run_async()")
        await self._submit_impl(validate_inputs, observe=False, on_submitted=on_submitted)

    async def _submit_impl(self, validate_inputs=None, *, observe=True, on_submitted=None):
        # The caller serializes lifecycle entry and close(). Cancellation
        # can publish a new immutable record, but does not consume staging.
        record = self._record
        if self._spec is None:
            raise SubmissionNotStarted("An observation-only Run cannot submit")
        if (record.state not in (RunState.NEW, RunState.CANCELLED)
                or record.file_state != RunFileState.NEW or record.execution.backend_id is not None):
            raise RuntimeError(f"Run is already {record.state.value}")
        staging = self._submission_staging
        if staging is None:
            raise RuntimeError("Run has no submission declaration")
        self._submission_staging = None
        manager = self.manager
        session = None
        handles = ()
        try:
            if self.state == RunState.CANCELLED:
                raise asyncio.CancelledError("Run was cancelled before submission")
            from kkrunner.client.file_session import FileSession

            session = FileSession(self.client.target, self.files, self.execution.directory,
                                  staging=staging)
            del staging
            if manager is not None:
                directory, files = await session.submission_footprint_async()
                record = self._record
                if record.state == RunState.CANCELLED:
                    raise asyncio.CancelledError("Run was cancelled before reservation")
                # The prospective mapping is not a committed RunRecord.
                # Adopt it only after the store has accepted the reservation.
                proposed = replace(
                    record, files=files,
                    execution=replace(record.execution, directory=directory),
                )
                # Keep staging ownership from the instant the reservation becomes visible.
                await run_blocking(self._claim_observation)
                # The worker must adopt its committed reservation before async
                # cancellation can unwind the caller and release ownership.
                await manager._reserve_recovering(partial(self._reserve_submission, proposed))
            else:
                self._set_file_state(RunFileState.PREPROCESSING)
            if self.state == RunState.CANCELLED:
                raise asyncio.CancelledError("Run was cancelled before preprocessing")
            if self._preprocess is not None:
                await run_blocking(self._preprocess)
            if self.state == RunState.CANCELLED:
                raise asyncio.CancelledError("Run was cancelled during preprocessing")
            # The active submission owns output handles from the first file use.
            handles = tuple(
                value for value in (self._spec.output_file, self._spec.error_file)
                if value is not None and not isinstance(value, (str, bytes, os.PathLike, int))
            )
            # Only disk-backed history requires a durability barrier.
            request = await session.prepare_submission_async(
                spec=self._spec,
                allow_live_streams=hasattr(self.client.backend.implementation, "stream"),
                sync=self._record.durable,
                digest_inputs=self._record.requires_file_digests or validate_inputs is not None,
            )
            if self._record.store is None:
                with self._lock:
                    self._record = replace(self._record, execution=replace(
                        self._record.execution, directory=session.working_directory,
                    ))
            await run_blocking(self._set_file_state, RunFileState.PREPROCESSING, files=session.files)

            if self.state == RunState.CANCELLED:
                raise asyncio.CancelledError("Run was cancelled before submission")
            try:
                local_io = None
                session = None
                if not self.client.target.is_local:
                    # Remote producers never borrow client output handles.
                    closing, handles = handles, ()
                    await run_blocking(_close_distinct, closing)
                elif hasattr(self.client.backend.implementation, "stream"):
                    from kkrunner.client.execution_request import local_call_io

                    local_io = partial(local_call_io, self._spec, self.execution.directory)
                follow_options = self._configure_observation(starting=True)
            except SubmissionNotStarted:
                raise
            except Exception as exc:
                raise SubmissionNotStarted(str(exc)) from exc
            if validate_inputs is not None:
                await run_blocking(validate_inputs, self.files)
                if self.state == RunState.CANCELLED:
                    raise asyncio.CancelledError("Run was cancelled before submission")

            async def accepted():
                if manager is not None:
                    await acknowledge_receipts(self._record, submission=True, client=self.client)
                if on_submitted is not None:
                    # Notification is not part of the launch transaction.
                    try:
                        await run_blocking(on_submitted, self)
                    except Exception:
                        import logging
                        logging.getLogger(__name__).exception("Submission observer failed")

            if not observe:
                await self._execute_native(
                    request=request, on_submitted=accepted, submit_only=True, local_io=local_io,
                    follow_options=follow_options,
                )
                closing, handles = handles, ()
                await run_blocking(_close_distinct, closing)
                await run_blocking(self._release_observation)
        except BaseException as exc:
            files = self.files if session is None else session.files
            if await run_blocking(self._finish_failed_submission, exc, files=files, handles=handles):
                raise self._exception from exc
            raise
        if observe:
            # From here the observation owns cleanup, including a rejected
            # native submission. Do not catch its errors as staging failures.
            await self._finish_async(request=request, handles=handles, on_submitted=accepted,
                                     local_io=local_io, follow_options=follow_options)

    def _reserve_submission(self, proposed):
        """Reserve and adopt the resulting record in the same blocking operation."""
        reserved = self.manager.reserve(proposed, preprocessing=True)
        with self._lock:
            cancelled = self.state == RunState.CANCELLED
            self._record = reserved
            if cancelled:
                self._record_native(ExecutionStatus(RunState.CANCELLED))

    def _finish_failed_submission(self, exc, *, files=None, handles=()):
        """Settle a rejected, cancelled or uncertain submission without notifying completion."""
        record = self._record
        submitted = (record.state != RunState.NEW
                     and not (record.state == RunState.CANCELLED
                              and record.execution.backend_id is None))
        definitely_absent = isinstance(exc, SubmissionNotStarted) or not submitted
        cancelled = definitely_absent and record.state == RunState.CANCELLED
        self._exception = asyncio.CancelledError("Run was cancelled before submission") if cancelled else exc
        if files is None:
            files = record.files
        with self._end_file_ownership(handles) as close_error:
            if close_error is not None:
                import logging
                logging.getLogger(__name__).warning(
                    "File cleanup after failed submission also failed: %s", close_error,
                )
            if definitely_absent:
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
                self._set_file_state(**fields)
            # Otherwise retain the files needed by a possibly live producer.
        return cancelled

    @contextmanager
    def _end_file_ownership(self, handles):
        """Close owned streams and release the reservation after the final commit."""
        try:
            try:
                _close_distinct(handles)
            except BaseException as exc:
                close_error = exc
            else:
                close_error = None
            yield close_error
        finally:
            self._release_observation()

    def _claim_observation(self):
        if self.manager is not None and self._observation_lock is None:
            _, self._observation_lock = self.manager._claim_client_files(self._record)
        # A prospective submission has no stored snapshot yet. An existing
        # run must read its authoritative record under the claimed ownership.
        try:
            if self._record.store is not None:
                with self._lock:
                    self._record = resolve_record(self._record, self._record.store)
        except BaseException as exc:
            self._exception = exc
            self._release_observation()
            raise

    def _release_observation(self):
        lock = self._observation_lock
        self._observation_lock = None
        if lock is not None:
            lock.release()

    def _result_or_raise(self):
        if self._exception is not None:
            raise self._exception
        return self.result

    def wait(self):
        """Observe and finalize an already submitted execution."""
        return run_on_client_loop_sync(self._wait)

    async def wait_async(self):
        return await run_on_client_loop(self._wait)

    async def _wait(self):
        if self.backend_id is None:
            raise RuntimeError("Run has not been submitted")
        # A rejected claim has not started an observation and must not consume
        # this handle's resources. Only the owner may proceed.
        try:
            await run_blocking(self._claim_observation)
        except asyncio.CancelledError:
            await run_blocking(self._release_observation)
            raise
        await self._finish_async()
        return self._result_or_raise()

    def run(self, *, validate_inputs=None, on_submitted=None):
        """Execute and wait for completion without starting a per-Run loop."""
        return run_on_client_loop_sync(
            self._run, validate_inputs=validate_inputs, on_submitted=on_submitted,
        )

    async def run_async(self, *, validate_inputs=None, on_submitted=None):
        """Stage, observe and finalize on the internal client loop."""
        return await run_on_client_loop(
            self._run, validate_inputs=validate_inputs, on_submitted=on_submitted,
        )

    async def _run(self, *, validate_inputs=None, on_submitted=None):
        if self.backend_id is not None:
            return await self._wait()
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
                observed, = self.client.status(record.execution)
                self._record_native(observed, before=record)
        return self.state

    def close(self):
        """Discard an unused submission and release any observation reservation."""
        self._submission_staging = None
        self._release_observation()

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
        if self._native_active:
            schedule_on_client_loop(self._update_output_subscription, immediate=True)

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
                await finish_blocking(self._record_native, exc.status or ExecutionStatus(
                    RunState.FAILED, failure_phase=FailurePhase.SUBMISSION, message=str(exc),
                ))
                raise
            except ObservationUnavailable as exc:
                await finish_blocking(self._observation_lost, str(exc), before=before, backend_id=exc.backend_id)
                raise
            except BaseException as exc:
                await finish_blocking(self._observation_lost, str(exc), before=before)
                raise
            _, interrupted = await finish_blocking(
                self._record_native, status, before=before, backend_id=identity,
            )
            # The backend accepted submission. Publish that fact and notify
            # its owner even if the caller cancelled during the store write.
            try:
                if on_submitted is not None:
                    await on_submitted()
                if interrupted is not None:
                    raise interrupted
            except BaseException:
                # Acceptance is known. A queued native cancellation must
                # still be dispatched before binding cleanup.
                self._ensure_cancel_task(starting=True)
                raise
        before = self.record
        with self._control_lock:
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
            await run_blocking(self._observation_lost, "Observation detached", before=before)
            return
        try:
            status, output_error = await self._observer
        except asyncio.CancelledError as exc:
            if not self._observation_stopped.is_set():
                await finish_blocking(self._observation_lost, str(exc), before=before)
                raise
            await run_blocking(self._observation_lost, "Observation detached", before=before)
            return
        except Exception as exc:
            self._output_error = self._output_error or exc
            queried = self.record
            observed = queried.observed_status()
            if (queried.execution.backend_id is not None
                    and (not observed.state.is_terminal or observed.output_pending)):
                try:
                    status, = await self.client.status_async(queried.execution)
                except Exception:
                    status = None
                if status is not None and (status.state.is_terminal or status.file_error is not None):
                    await run_blocking(self._record_native, status, before=queried)
            await finish_blocking(self._observation_lost, str(exc), before=before)
            return
        except BaseException as exc:
            await finish_blocking(self._observation_lost, str(exc), before=before)
            raise
        self._output_error = self._output_error or output_error
        if not status.state.is_terminal and not self.state.is_terminal:
            status = replace(status, state=RunState.UNKNOWN, failure_phase=None,
                             message=status.message or "Observation ended without terminal backend status")
        await run_blocking(self._record_native, status, before=before)

    async def _execute_native(self, *, follow_options, request=None, on_submitted=None, submit_only=False, local_io=None):
        """Submit or observe, committing native facts to the owning RunRecord."""
        if submit_only and not self.detached:
            from kkrunner.backends.contracts import UnsupportedCapability
            raise UnsupportedCapability("This execution requires run() or run_async()")
        with self._control_lock:
            if self._native_active:
                raise RuntimeError("Run already has an active caller")
            starting = submit_only or request is not None or self.backend_id is None
            if starting:
                if self.state == RunState.CANCELLED:
                    raise SubmissionNotStarted("Run was cancelled before submission")
                if (self.state != RunState.NEW or request is None
                        or self.backend_id is not None):
                    raise RuntimeError("Run is not prepared for submission")
            # Register the native scope before its durable submission boundary.
            # Cancellation from now on queues a native request, even while the
            # record is still NEW. No backend call precedes the store commit.
            prelaunch = self._cancel_future if starting else None
            self._native_active = True
            self._output_requested = None if submit_only else OutputSubscription(self._has_output_listeners)
        completed = False
        try:
            try:
                if starting:
                    _, interrupted = await finish_blocking(self._begin_native_submission, prelaunch)
                    if interrupted is not None:
                        # No producer has been called: this is a confirmed local
                        # cancellation, not an ambiguous remote submission.
                        await finish_blocking(self._record_native, ExecutionStatus(
                            RunState.CANCELLED, message="Cancelled before backend submission",
                        ))
                        raise interrupted
                await self._monitor_native(request, on_submitted, submit_only=submit_only,
                                           local_io=local_io, follow_options=follow_options)
            finally:
                with self._control_lock:
                    self._observer = None
                    self._output_requested = None
                    # Only dispatched requests may be awaited here. A queued
                    # request will be resolved when this native scope closes.
                    cancellation = self._cancel_future if self._cancel_task is not None else None
                try:
                    if cancellation is not None and not cancellation.done():
                        # Wait for committed cancellation before closing the binding.
                        completion = asyncio.wrap_future(cancellation)
                        interrupted = None
                        while not completion.done():
                            try:
                                await asyncio.wait((completion,))
                            except asyncio.CancelledError as exc:
                                interrupted = exc
                        # Cancellation failures belong to the cancellation
                        # requester, not to the observer closing the binding.
                        completion.exception()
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
            with self._control_lock:
                self._native_active = False
                future = self._cancel_future if self._cancel_task is None else None
                terminal = self.state.is_terminal
            if future is not None and not future.done():
                if terminal:
                    future.set_result(None)
                else:
                    future.set_exception(RuntimeError(
                        "Observation ended before cancellation was dispatched"
                    ))

    def _begin_native_submission(self, prelaunch=None):
        # A request registered before the native scope owns the local
        # cancellation decision. Wait only for that existing transaction,
        # not for requests queued during native submission.
        if prelaunch is not None:
            try:
                prelaunch.result()
            except BaseException:
                # The cancellation requester receives the publication error.
                # Submission may proceed if the record is still NEW.
                pass
        with self._lock:
            if self.state == RunState.CANCELLED:
                raise SubmissionNotStarted("Run was cancelled before submission")
            self._record = self._record.begin_submission()

    def _ensure_cancel_task(self, *, starting=False):
        with self._control_lock:
            future = self._cancel_future
            record = self.record
            if (future is None or future.done() or self._cancel_task is not None
                    or record.execution.backend_id is None
                    or (self._native_active and not starting and self._observer is None)):
                return
            if not record.state.is_terminal:
                task = asyncio.create_task(self._cancel_and_publish())
                self._cancel_task = task
                task.add_done_callback(lambda task: self._cancel_completed(task, future))
                return
        future.set_result(None)

    def _cancel_completed(self, task, future):
        try:
            result, error = task.result()
        except BaseException as exc:
            result, error = None, exc
        # The task no longer owns dispatch when its completion is published.
        with self._control_lock:
            if self._cancel_future is future:
                self._cancel_task = None
        if error is None:
            future.set_result(result)
        else:
            future.set_exception(error)

    async def _cancel_and_publish(self):
        try:
            before = self.record
            if before.state.is_terminal:
                return None, None
            status = await self._binding.cancel(before.execution.backend_id, detached=before.detached)
            if status is not None:
                await run_blocking(self._publish_cancellation, status, before)
            return status, None
        except BaseException as exc:
            # Even SystemExit and KeyboardInterrupt belong to this request,
            # never to the process-wide loop.
            return None, exc

    def _publish_cancellation(self, status, before):
        with self._lock:
            record = self._record_native(status, before=before)
            if self.manager is not None and record.store is not None and record.execution.backend_id is not None:
                self._record = self.manager._apply_file_observation(record)

    def cancel(self):
        """Request cancellation and return a future for the committed result."""
        with self._control_lock:
            future = self._cancel_future
            if future is not None and not future.done():
                return future
            future = Future()
            future.set_running_or_notify_cancel()
            if self.state.is_terminal:
                future.set_result(None)
                return future
            self._cancel_future = future
            if self._native_active or self.state != RunState.NEW:
                if not self._native_active and self.record.execution.backend_id is None:
                    future.set_exception(RuntimeError("No execution reference available for cancellation"))
                else:
                    schedule_on_client_loop(self._ensure_cancel_task)
                return future
        # The request is already visible to the native scope. Publish its
        # local decision without holding the observer control lock.
        # Submission (or the caller's close()) owns resource cleanup.
        try:
            with self._lock:
                if not self.file_state.is_terminal:
                    self._record_native(replace(self._record.observed_status(), state=RunState.CANCELLED))
        except BaseException as exc:
            future.set_exception(exc)
        else:
            future.set_result(None)
        return future

    def _can_stop_observation(self):
        # A reattached observer does not own the original process lifetime,
        # even if that producer was launched in attached mode.
        return self.detached or self.spec is None

    def stop_observation(self):
        """Stop listeners; interrupt observation only if the execution survives."""
        with self._control_lock:
            if self._observation_stopped.is_set():
                return
            self._observation_stopped.set()
            observer = self._observer
        self._output_listeners_changed()
        if observer is not None and self._can_stop_observation():
            schedule_on_client_loop(observer.cancel)


__all__ = ["Run"]
