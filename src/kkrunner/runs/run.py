"""One client-side Run lifecycle, with optional durable RunRecord storage.

Backend jobs own execution; Run owns observation completion and application
postprocessing.  RunRecord is the authority for committed execution and file facts.
"""

from __future__ import annotations

import asyncio
import logging
import os
from concurrent.futures import Future, wait
from dataclasses import replace
from threading import Condition, Event, RLock

from kkrunner.backends.contracts import ObservationUnavailable, confirm_submission, decode_job_status
from kkrunner.client import backend_execution
from kkrunner.client.output import OutputObservers, output_receiver

from kkrunner.execution import ExecutionStatus, FailurePhase, RunFileState, RunState
from kkrunner.files.streams import _close_distinct
from kkrunner.runs.base import SubmissionNotStarted
from kkrunner.runs import observation as run_observation
from kkrunner.runs.files import (
    acknowledge_receipts,
)
from kkrunner.runs.processing import (
    ProcessingPending, captured_outcome, complete_processing,
    finish_files, skipped_collection_fields,
)
from kkrunner.runs.records import RunRecord
from kkrunner.runs.stores import claim_file_ownership, resolve_record
from kkrunner.support.client_loop import require_sync_caller, run_on_client_loop_sync, wait_on_client_loop
from kkrunner.targets.contracts import Operation


_logger = logging.getLogger(__name__)


class Run:
    """Client-side execution with one completion and processing state machine.

    Every Run owns a RunRecord. Only tracked runs register it in a store.
    Native execution, observation and file completion share one owner.
    The caller serializes run(), submit(), wait(), refresh() and close() and consumes
    the result once. Use a fresh handle for another observation or retry.
    cancel(), stop_observation() and listener changes may run concurrently.

    preprocess is an optional zero-argument client callback, invoked before
    staging or backend submission. Tracked runs reserve their file footprint
    before invoking it; untracked runs do not participate in conflict checking.
    Its writes must be declared as writable inputs or outputs in ExecutionSpec.

    Application files and working directories remain caller-owned. A Run
    releases only I/O handles acquired by its own execution operations.
    """

    def __init__(
        self, *, record, manager=None, spec=None,
        process_result=None, callback=None,
        preprocess=None,
        output_listener=None,
    ):
        if process_result is not None and not record.processing_required:
            raise ValueError("Result processing was not declared in RunRecord")
        # Only a pending remote submission needs a frozen local mapping root.
        target = record.execution.target
        self._submission_mapping = (spec.mapping.canonicalized(target)
                                    if spec is not None and record.store is None and record.state == RunState.NEW
                                    and not target.is_local
                                    else None)
        self._spec = spec
        self._owns_execution = spec is not None
        self.manager = manager
        self._record = record
        if preprocess is not None and not callable(preprocess):
            raise TypeError("preprocess must be callable")
        self._preprocess = preprocess
        self._process_result = process_result
        self.callback = callback
        self.result = None
        self._exception = None
        self._settled = False
        # Record transactions may block on the store; observer control must
        # not wait for the submission or observation commits.
        self._lock = RLock()
        self._control_lock = Condition()
        self._observation_lock = None
        self._call = None
        self._observer = None
        self._native_scope = None
        self._cancel_future = None
        self._observation_stopped = Event()
        self._output_observers = OutputObservers(
            output_listener, stopped=self._observation_stopped.is_set,
        )

    @staticmethod
    def create(
        spec, *, target=None, backend=None, tracked=False, detached=None, process_result=None,
        callback=None, output_listener=None, preprocess=None,
        metadata=None, processing_required=None, run_id=None, project_id=None,
    ):
        """Create an unstarted Run directly from its backend and target configuration."""
        from uuid import uuid4

        from kkrunner.runs.base import ExecutionSpec
        from kkrunner.runs.manager import RunManager
        from kkrunner.runs.model import WorkingDirectory
        from kkrunner.backends import configured_backend
        from kkrunner.targets import configured_target, require_persistable_target

        backend = configured_backend(backend)
        target = configured_target(target)
        default_detached = backend.implementation.default_detached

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
            detached = default_detached
        if type(detached) is not bool:
            raise TypeError("detached must be None or bool")
        if (detached != default_detached
                and not backend.implementation.flexible_detachment):
            raise ValueError("Detached policy is fixed by the selected backend")

        if manager is not None:
            if manager.store is None:
                raise ValueError("A tracked Run requires a RunManager with a store")
            require_persistable_target(target)
        elif project_id is not None:
            raise ValueError("Project membership requires a tracked Run")
        if processing_required is False and process_result is not None:
            raise ValueError("A result callback requires processing_required=True")

        submission_key = uuid4().hex if manager is not None else None

        files = spec.files
        directory = WorkingDirectory(spec.directory)
        if not target.is_local:
            spec.require_named_files(files, message="Remote execution requires named files")
        record = RunRecord.new(
            files=files, metadata=metadata,
            processing_required=process_result is not None if processing_required is None else processing_required,
            directory=directory, target=target, backend=backend,
            run_id=run_id, project_id=project_id, submission_key=submission_key,
            detached=detached,
        )
        return Run(
            manager=manager, record=record, spec=spec,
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
        """Pending submission declaration, consumed at native launch."""
        return self._spec

    @property
    def backend_id(self):
        return self._record.execution.backend_id

    @property
    def detached(self):
        return self._record.detached

    @property
    def exception(self):
        return self._exception

    @property
    def state(self):
        """Native execution facts; file preparation and parsing never change them."""
        return self._record.state

    @property
    def file_state(self):
        return self._record.file_state

    def _commit_record(self, operation, *args, **kwargs):
        """Adopt a record transition; reconcile an uncertain store publication."""
        with self._lock:
            try:
                self._record = operation(self._record, *args, **kwargs)
            except BaseException:
                if self._record.store is not None:
                    try:
                        self._record = resolve_record(self._record, self._record.store)
                    except BaseException:
                        pass  # Keep the original publication failure.
                raise
            return self._record

    def _set_file_state(self, file_state, *, files=None, file_failure_phase=None, file_message=None):
        return self._commit_record(
            RunRecord.update_files, files=files, file_state=file_state,
            file_failure_phase=file_failure_phase, file_message=file_message,
        )

    def _record_native(self, status, *, before=None, backend_id=None):
        return self._commit_record(
            RunRecord.update_native, status, before=before, backend_id=backend_id,
            recover_unobserved=self._call is None and (self._record.store is None or self._observation_lock is not None),
        )

    def _configure_observation(self, *, starting=False):
        record = self._record
        stdout, stderr = record.files.outputs.stream_paths(remote=not record.execution.target.is_local)
        return {
            "stdout_path": stdout,
            "stderr_path": stderr,
            "stdout_offset": 0 if starting or stdout is not None else None,
            "stderr_offset": 0 if starting or stderr is not None else None,
        }

    def _finish(self, *, request=None, handles=(), on_submitted=None):
        """Observe execution once, then independently finalize its files."""
        self._exception = None  # A failed pre-observation claim is retryable.
        result = error = pending = receipt = None
        accepted = request is None
        record = self._record
        # Explicit output replay is independent of native completion.
        observe = not accepted or record.is_active and (
            record.native_observation_pending or (
                record.file_state.is_finalizing and self._output_observers.enabled
                and record.execution.available and record.execution.backend_id is not None
            )
        )

        def mark_accepted():
            nonlocal accepted
            accepted = True
            if on_submitted is not None:
                on_submitted()

        try:
            if observe:
                try:
                    self._execute_native(
                        request=request, on_submitted=mark_accepted if request is not None else None,
                    )
                except BaseException as exc:
                    if not accepted:
                        raise
                    error = exc
            # Close application streams before any file collection.
            close_error = None
            if handles:
                try:
                    _close_distinct(handles)
                except Exception as exc:
                    close_error = exc
            record = confirmed = self._record
            file_error = close_error
            if record.file_completion_pending:
                confirmed, file_error = finish_files(
                    record, publish=self._set_file_state, close_error=close_error,
                )
                if record.file_state.is_finalizing:
                    receipt = confirmed
            if (confirmed.state.is_terminal and file_error is None
                    and confirmed.file_state == RunFileState.READY
                    and self._process_result is not None):
                claimed = self._set_file_state(RunFileState.POSTPROCESSING)
                confirmed, result, file_error = complete_processing(
                    claimed, self._process_result, publish=self._set_file_state,
                )

            if record.is_active and not record.state.is_terminal and error is None:
                result = captured_outcome(record)
            # Collection/processing errors take precedence over observation
            # errors, but stream closure alone must not hide an existing error.
            if file_error is not None and (
                    error is None or close_error is None
                    or (record.file_completion_pending and record.file_state.is_finalizing)):
                error = file_error

            if confirmed.file_state == RunFileState.DONE:
                result = captured_outcome(confirmed)
            elif error is None:
                if record.file_state == RunFileState.FAILED:
                    error = RuntimeError(record.file_message or "Run file processing failed")
                elif record.file_state == RunFileState.POSTPROCESSED:
                    pending = ProcessingPending("Another observer processed this Run")
                elif confirmed.state.is_terminal:
                    if confirmed.file_state in (RunFileState.NEW, RunFileState.WAITING):
                        pending = ProcessingPending("Backend output is still being published")
                    elif confirmed.file_state == RunFileState.PREPROCESSING:
                        pending = ProcessingPending("Interrupted preprocessing requires refresh()")
                    elif confirmed.file_state.is_finalizing:
                        pending = ProcessingPending("File collection requires an available target")
                    elif confirmed.file_state == RunFileState.POSTPROCESSING:
                        pending = ProcessingPending("Interrupted processing requires explicit retry")
                    elif confirmed.file_state == RunFileState.READY:
                        pending = ProcessingPending("Postprocessing requires a client callback")
        except BaseException as exc:
            if not accepted:
                if self._finish_failed_submission(exc, handles=handles):
                    raise self._exception from exc
                raise
            # Unconfirmed publications and interrupted stream closure must
            # leave the committed file checkpoint recoverable.
            error = exc
        finally:
            if accepted:
                self._settle(receipt, result=result, error=error, pending=pending)

    def _settle(self, receipt, *, result, error, pending):
        try:
            self._release_observation()
            # Receipt cleanup must not hold file ownership.
            if receipt is not None:
                acknowledge_receipts(receipt, result=True)
        except BaseException as exc:
            if error is None:
                error = exc
        # An operational failure takes precedence over an unavailable result.
        self.result = result
        self._exception = pending if error is None else error
        self._settled = True
        try:
            if self.callback is not None:
                self.callback(result)
        except Exception:
            _logger.exception("Completion observer failed")

    def submit(self, *, validate_inputs=None, on_submitted=None):
        """Launch independently; do not start an observer."""
        if not self.detached:
            from kkrunner.backends.contracts import UnsupportedCapability
            raise UnsupportedCapability("This execution requires run()")
        self._submit_impl(validate_inputs, observe=False, on_submitted=on_submitted)

    def _submit_impl(self, validate_inputs=None, *, observe=True, on_submitted=None):
        # The caller serializes lifecycle entry and close(). Cancellation
        # can publish a new immutable record, but does not consume staging.
        record = self._record
        if self._spec is None or record.store is not None:
            raise SubmissionNotStarted("An observation-only Run cannot submit")
        if record.state == RunState.CANCELLED and record.execution.backend_id is None:
            raise asyncio.CancelledError("Run was cancelled before submission")
        if (record.state != RunState.NEW
                or record.file_state != RunFileState.NEW or record.execution.backend_id is not None):
            raise RuntimeError(f"Run is already {record.state.value}")
        mapping = self._submission_mapping
        if not record.execution.target.is_local and mapping is None:
            raise RuntimeError("Run has no submission declaration")
        self._submission_mapping = None
        manager = self.manager
        handles = ()
        try:
            if self.state == RunState.CANCELLED:
                raise asyncio.CancelledError("Run was cancelled before submission")
            from kkrunner.client.file_session import map_submission, prepare_submission

            if manager is not None:
                directory, files = map_submission(
                    record.execution.target, record.files, record.execution.directory, mapping,
                )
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
                self._claim_observation()
                self._reserve_submission(proposed)
            else:
                self._set_file_state(RunFileState.PREPROCESSING)
            if self.state == RunState.CANCELLED:
                raise asyncio.CancelledError("Run was cancelled before preprocessing")
            if self._preprocess is not None:
                self._preprocess()
            if self.state == RunState.CANCELLED:
                raise asyncio.CancelledError("Run was cancelled during preprocessing")
            # The active submission owns output handles from the first file use.
            handles = tuple(
                value for value in (self._spec.stdout, self._spec.stderr)
                if value is not None and not isinstance(value, int)
            )
            record = self._record
            if manager is None and not record.execution.target.is_local and record.execution.directory.remote is None:
                try:
                    directory, files = map_submission(
                        record.execution.target, record.files, record.execution.directory, mapping,
                    )
                except Exception as exc:
                    raise SubmissionNotStarted(str(exc)) from exc
                # Publish the resolved namespace together, even if staging fails.
                with self._lock:
                    self._record = replace(
                        self._record, files=files,
                        execution=replace(self._record.execution, directory=directory),
                    )
                if self.state == RunState.CANCELLED:
                    raise asyncio.CancelledError("Run was cancelled before staging")
            # Stage exclusively from the adopted namespace, not the proposal.
            record = self._record
            execution = record.execution
            selected, files = prepare_submission(
                execution.target, record.files, execution.directory, spec=self._spec,
                allow_live_streams=execution.backend.implementation.accepts_local_io,
                sync=record.durable,
                digest_inputs=record.requires_file_digests or validate_inputs is not None,
            )
            try:
                request = self._spec.to_request(
                    execution.directory, record.files, selected=selected,
                    backend_options=execution.backend.options,
                    submission_key=execution.submission_key, detached=record.detached,
                )
            except Exception as exc:
                if execution.target.is_local and not isinstance(exc, OSError):
                    raise
                raise SubmissionNotStarted(str(exc)) from exc
            del selected
            self._set_file_state(RunFileState.PREPROCESSING, files=files)

            if self.state == RunState.CANCELLED:
                raise asyncio.CancelledError("Run was cancelled before submission")
            try:
                if not self._record.execution.target.is_local:
                    # Remote producers never borrow client output handles.
                    closing, handles = handles, ()
                    if closing:
                        _close_distinct(closing)
            except SubmissionNotStarted:
                raise
            except Exception as exc:
                raise SubmissionNotStarted(str(exc)) from exc
            if validate_inputs is not None:
                validate_inputs(self._record.files)
                if self.state == RunState.CANCELLED:
                    raise asyncio.CancelledError("Run was cancelled before submission")

            def accepted():
                if manager is not None:
                    acknowledge_receipts(self._record, submission=True)
                if on_submitted is not None:
                    # Notification is not part of the launch transaction.
                    try:
                        on_submitted(self)
                    except Exception:
                        import logging
                        logging.getLogger(__name__).exception("Submission observer failed")

            if not observe:
                self._execute_native(
                    request=request, on_submitted=accepted, submit_only=True,
                )
                closing, handles = handles, ()
                if closing:
                    _close_distinct(closing)
                if self._observation_lock is not None:
                    self._release_observation()
        except BaseException as exc:
            if self._finish_failed_submission(exc, handles=handles):
                raise self._exception from exc
            raise
        if observe:
            # From here the observation owns cleanup, including a rejected
            # native submission. Do not catch its errors as staging failures.
            self._finish(request=request, handles=handles, on_submitted=accepted)

    def _reserve_submission(self, proposed):
        """Reserve and adopt the resulting record in the same blocking operation."""
        reserved = None
        try:
            reserved = self.manager.reserve(proposed)
        except (OSError, KeyboardInterrupt, asyncio.CancelledError):
            # A write may have succeeded before its acknowledgement failed.
            # Reconcile under the existing file ownership; never retry reserve.
            try:
                current = resolve_record(proposed, self.manager.store)
                if current.execution.submission_key == proposed.execution.submission_key:
                    reserved = current
            except BaseException:
                pass  # Preserve the original reservation failure.
            raise
        finally:
            if reserved is not None:
                with self._lock:
                    cancelled = self.state == RunState.CANCELLED
                    self._record = reserved
                    if cancelled:
                        self._record_native(ExecutionStatus(RunState.CANCELLED))

    def _finish_failed_submission(self, exc, *, handles=()):
        """Settle a rejected, cancelled or uncertain submission without notifying completion."""
        self._spec = None
        record = self._record
        submitted = (record.state != RunState.NEW
                     and not (record.state == RunState.CANCELLED
                              and record.execution.backend_id is None))
        definitely_absent = isinstance(exc, SubmissionNotStarted) or not submitted
        cancelled = definitely_absent and record.state == RunState.CANCELLED
        self._exception = asyncio.CancelledError("Run was cancelled before submission") if cancelled else exc
        files = record.files
        try:
            try:
                _close_distinct(handles)
            except BaseException as close_error:
                import logging
                logging.getLogger(__name__).warning(
                    "File cleanup after failed submission also failed: %s", close_error,
                )
            if definitely_absent:
                self._set_file_state(**skipped_collection_fields(
                    record.execution.target, files,
                    preprocessing_error=str(exc) if not submitted and not cancelled else None,
                ))
            # Otherwise retain the files needed by a possibly live producer.
        finally:
            self._release_observation()
        return cancelled

    def _claim_observation(self):
        if self._observation_lock is None:
            default = None if self.manager is None else self.manager.store
            _, self._observation_lock = claim_file_ownership(self._record, default)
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
        """Observe or finish an existing execution without submitting it."""
        if self._settled:
            raise RuntimeError("Run observation already completed; use a fresh handle")
        # A rejected claim has not started an observation and must not consume
        # this handle's resources. Only the owner may proceed.
        if self._record.store is not None:
            self._claim_observation()
        record = self._record
        try:
            if record.is_active and record.native_observation_pending:
                if record.execution.backend_id is None:
                    raise RuntimeError("Run has not been submitted")
                if not record.execution.available:
                    raise ValueError("Unsupported backend or transport; only local history is available")
        except BaseException:
            self._release_observation()
            raise
        self._finish()
        return self._result_or_raise()

    def run(self, *, validate_inputs=None, on_submitted=None):
        """Execute and wait in the calling thread."""
        if self._settled or self._spec is None or self.backend_id is not None:
            return self.wait()
        self._submit_impl(validate_inputs, on_submitted=on_submitted)
        return self._result_or_raise()

    def refresh(self):
        """Observe native facts and settle confirmed local files without invoking the processor."""
        record = self._record
        if record.store is not None:
            refreshed, = run_observation.refresh_records((record,))
            # A local observation may have committed newer facts during the query.
            with self._lock:
                self._record = (refreshed if self._record is record else
                                resolve_record(record, record.store))
        else:
            if record.native_status_queryable:
                observed, = backend_execution.status_executions(record.execution)
                record = self._record_native(observed, before=record)
            run_observation.apply_file_observation(record, collect=True, publish=self._set_file_state)
        return self.state

    def close(self):
        """Discard an unused submission and release any observation reservation."""
        self._submission_mapping = None
        self._spec = None
        self._release_observation()

    def _observation_lost(self, message, *, before=None, backend_id=None):
        with self._lock:
            record = self.record
            if not record.state.is_terminal:
                # A lost submission reply without an identity remains recoverable.
                state = (RunState.SUBMITTING
                         if record.submission_recovery_pending and backend_id is None
                         else RunState.UNKNOWN)
                self._record_native(
                    ExecutionStatus(
                        state, message=message,
                        # Losing observation is not new producer publication evidence.
                        file_error=record.file_message if record.file_failure_phase == FailurePhase.OUTPUT else None,
                    ),
                    before=before, backend_id=backend_id,
                )

    def add_output_listener(self, callback):
        self._output_observers.add(callback)

    def remove_output_listener(self, callback):
        """Unsubscribe without stopping observation of the calculation."""
        self._output_observers.remove(callback)

    def _record_received(self, status, **facts):
        # Reapply an already confirmed native reply if its synchronous
        # publication was interrupted; never retry the backend operation.
        try:
            self._record_native(status, **facts)
        except KeyboardInterrupt as interrupted:
            self._record_native(status, **facts)
            return interrupted
        return None

    def _submit_native(self, record, request, *, follow_options, submit_only=False):
        """Submit on the caller; return accepted identity, status and any deferred interruption."""
        execution = record.execution
        backend = execution.backend.implementation
        streaming = hasattr(backend, "stream") and (not submit_only or not hasattr(backend, "submit"))
        operation = Operation.for_backend(backend, "stream" if streaming else "submit")
        stream_options = {}
        spec, self._spec = self._spec, None
        if spec is not None and streaming and backend.accepts_local_io and execution.target.is_local:
            files = {kind: value for kind, value in (("out", spec.stdout), ("err", spec.stderr))
                     if value is not None}
            if files:
                stream_options["files"] = files
            if spec.stdin is not None:
                stream_options["stdin"] = spec.stdin
        del spec
        interrupted = None
        if streaming:
            async def open_submission():
                output = not submit_only and self._output_observers.enabled
                self._call = await execution.target.open_call(
                    operation, request, output_receiver(self._output_observers.emit_bytes, follow_options),
                    observe_only=not backend.stream_accepts_cancel, output=output,
                    **stream_options,
                )
                return await self._call.wait(acceptance=True)

            facts, error, interrupted = wait_on_client_loop(open_submission)
            if error is not None:
                if interrupted is not None and not isinstance(error, (SubmissionNotStarted, ObservationUnavailable)):
                    raise interrupted from error
                raise error
        else:
            facts = execution.target.call(operation, request)
        identity, status = confirm_submission(facts)
        return identity, status, interrupted

    async def _observe_native(self, record, *, follow_options):
        """Return confirmed status, delivery error and any remaining named replay."""
        execution = record.execution
        subscription = self._output_observers
        if self._call is None:
            facts = await backend_execution.follow_native(
                execution, output_receiver(subscription.emit_bytes, follow_options),
                subscription=subscription, **follow_options,
            )
        else:
            facts = await self._call.wait(subscription)
        status = decode_job_status(facts)
        if facts.get("output_error") is not None:
            return status, OSError(facts["output_error"]), False
        # A subscription can cross the terminal frame, including a fast
        # submission that completes before the live follower starts. Replay
        # named streams only when their delivery has not been confirmed.
        replay = (
            status.state.is_terminal and not status.output_pending
            and facts.get("output_drained") is not True
            and status.failure_phase not in (FailurePhase.LAUNCH, FailurePhase.SUBMISSION)
            and bool(follow_options["stdout_path"] or follow_options["stderr_path"])
        )
        return status, None, replay

    def _close_call(self):
        """Close an owned invocation, preserving native error and caller interruption."""
        call = self._call
        if call is None:
            return None, None
        facts, error, interrupted = wait_on_client_loop(
            call.close, cancel_on_interrupt=False,
        )
        self._call = None
        record = self.record
        if (facts is not None and record.execution.backend_id is not None
                and (record.native_observation_pending or record.return_code is None)):
            try:
                status = decode_job_status(facts)
            except (TypeError, ValueError) as exc:
                return error or exc, interrupted
            if status.state.is_terminal:
                publication_interrupt = self._record_received(status, before=record)
                interrupted = interrupted or publication_interrupt
        return error, interrupted

    def _cancel_native(self, record):
        """Return native status, native error and any deferred caller interruption.

        Only the process-owning live call requires the client loop. An
        independent request uses the ordinary synchronous transport.
        """
        call = self._call
        if call is None or call.observe_only:
            return backend_execution.cancel_native(record.execution), None, None
        if not record.detached:
            return wait_on_client_loop(call.cancel, cancel_on_interrupt=False)

        async def cancel_detached():
            # The process-owning invocation must confirm its outcome before
            # the detached caller can close it, even if the control write fails.
            try:
                await call.cancel()
            except OSError:
                pass
            return decode_job_status(await call.wait())

        return wait_on_client_loop(cancel_detached, cancel_on_interrupt=False)

    def _monitor_native(self, request, on_submitted=None, *, follow_options, submit_only=False):
        before = self.record
        if request is not None:
            interrupted = None
            try:
                identity, status, interrupted = self._submit_native(
                    before, request, submit_only=submit_only, follow_options=follow_options,
                )
            except SubmissionNotStarted as exc:
                # A definite rejection is a confirmed native fact too. Keep
                # that failure primary even if publishing it was interrupted.
                self._record_received(exc.status or ExecutionStatus(
                    RunState.FAILED, failure_phase=FailurePhase.SUBMISSION, message=str(exc),
                ))
                raise
            except ObservationUnavailable as exc:
                self._observation_lost(str(exc), before=before, backend_id=exc.backend_id)
                raise
            except BaseException as exc:
                cause = exc.__cause__ if isinstance(exc, KeyboardInterrupt) else None
                self._observation_lost(str(cause or exc), before=before)
                raise
            publication_interrupt = self._record_received(status, before=before, backend_id=identity)
            # Requests queued before the accepted identity was known must be
            # dispatched before a submission callback can wait for them.
            with self._control_lock:
                self._control_lock.notify_all()
            if on_submitted is not None:
                on_submitted()
            if interrupted is not None or publication_interrupt is not None:
                raise interrupted or publication_interrupt
        if submit_only:
            return

        before = self.record
        stop = self._observation_stopped if self._can_stop_observation() else None

        async def observe(operation, *args, **kwargs):
            self._observer = asyncio.current_task()
            try:
                # A concurrent stop either prevents observation or interrupts
                # the registered task, never the caller's publication.
                if stop is None or not stop.is_set():
                    return await operation(*args, **kwargs)
            finally:
                self._observer = None

        reply = failure = interrupted = None
        try:
            if stop is None or not stop.is_set():
                reply, failure, interrupted = wait_on_client_loop(
                    observe, self._observe_native, before, follow_options=follow_options,
                )
        except BaseException as exc:
            failure = exc
        if failure is not None:
            reply = None
            if isinstance(failure, Exception) and self._call is None:
                queried = self.record
                if queried.native_status_queryable:
                    try:
                        status, = backend_execution.status_executions(queried.execution)
                    except Exception:
                        status = None
                    if status is not None and (status.state.is_terminal or status.file_error is not None):
                        publication_interrupt = self._record_received(status, before=queried)
                        interrupted = interrupted or publication_interrupt
        if reply is None:
            # The caller settles its owned invocation before declaring loss.
            stopped = failure is None or (
                isinstance(failure, asyncio.CancelledError) and self._observation_stopped.is_set()
            )
            return before, failure, interrupted, stopped
        status, output_error, replay = reply
        if not status.state.is_terminal and not self.state.is_terminal:
            status = replace(status, state=RunState.UNKNOWN, failure_phase=None,
                             message=status.message or "Observation ended without terminal backend status")
        publication_interrupt = self._record_received(status, before=before)
        interrupted = interrupted or publication_interrupt
        if output_error is not None:
            _logger.warning("Output delivery failed: %s", output_error)
        # Output delivery is optional and cannot invalidate a committed
        # native receipt. A caller interruption must still be propagated.
        if interrupted is None and replay and self._output_observers.enabled:
            from kkrunner.support.growing_file_tail import controlled_named_files

            try:
                delivered = run_on_client_loop_sync(
                    observe, before.execution.target.follow,
                    Operation.standalone(controlled_named_files), {},
                    output_receiver(self._output_observers.emit_bytes, follow_options),
                    subscription=self._output_observers, **follow_options,
                )
                if delivered is not None and delivered.get("output_error") is not None:
                    raise OSError(delivered["output_error"])
            except asyncio.CancelledError:
                if stop is None or not stop.is_set():
                    raise
            except Exception as exc:
                _logger.warning("Output delivery failed: %s", exc)
        if interrupted is not None:
            raise interrupted

    def _close_native(self):
        with self._control_lock:
            self._native_scope = "closing"
            cancellation = self._cancel_future
            self._control_lock.notify_all()
        interrupted = None
        try:
            if cancellation is not None:
                # The requesting caller owns publication. Keep the live invocation
                # alive until that caller has settled the shared result.
                while not cancellation.done():
                    try:
                        wait((cancellation,))
                    except KeyboardInterrupt as exc:
                        interrupted = interrupted or exc
        finally:
            error, close_interrupt = self._close_call()
            if error is not None:
                _logger.warning("Backend observation cleanup failed: %s", error)
        return interrupted or close_interrupt

    def _execute_native(self, *, request=None, on_submitted=None, submit_only=False):
        """Own the native lifecycle on the synchronous calling thread."""
        if submit_only and not self.detached:
            from kkrunner.backends.contracts import UnsupportedCapability
            raise UnsupportedCapability("This execution requires run()")
        with self._control_lock:
            if self._native_scope is not None:
                raise RuntimeError("Run already has an active caller")
            starting = submit_only or request is not None or self.backend_id is None
            if starting:
                if self.state == RunState.CANCELLED:
                    raise SubmissionNotStarted("Run was cancelled before submission")
                if (self.state != RunState.NEW or request is None
                        or self.backend_id is not None):
                    raise RuntimeError("Run is not prepared for submission")
            follow_options = self._configure_observation(starting=starting)
            # Register the native scope before its durable submission boundary.
            prelaunch = self._cancel_future if starting else None
            self._native_scope = "open"
        try:
            try:
                if starting:
                    try:
                        self._begin_native_submission(prelaunch)
                    except (KeyboardInterrupt, asyncio.CancelledError):
                        # No producer has been called, even if the store write
                        # succeeded before the caller was interrupted.
                        self._record_native(ExecutionStatus(
                            RunState.CANCELLED, message="Cancelled before backend submission",
                        ))
                        raise
                loss = self._monitor_native(request, on_submitted, submit_only=submit_only,
                                            follow_options=follow_options)
            finally:
                # The scope owns pending cancellation from its registration,
                # not just from the first invocation of the backend.
                interrupted = self._close_native()
            if loss is not None:
                before, failure, observation_interrupt, stopped = loss
                if not self.state.is_terminal:
                    self._observation_lost("Observation detached" if stopped else str(failure), before=before)
                elif isinstance(failure, Exception):
                    _logger.warning("Output observation interrupted: %s", failure)
                if observation_interrupt is not None:
                    raise observation_interrupt from failure
                if not stopped and not isinstance(failure, Exception):
                    raise failure
            # A cleanup interruption must not hide an earlier primary error.
            if interrupted is not None:
                raise interrupted
        finally:
            try:
                if not submit_only and not self._observation_stopped.is_set():
                    self._output_observers.finish_bytes()
            except BaseException as exc:
                _logger.warning("Output decoder cleanup failed: %s", exc)
            finally:
                with self._control_lock:
                    if starting:
                        self._spec = None
                    self._native_scope = None
                    self._control_lock.notify_all()

    def _begin_native_submission(self, prelaunch=None):
        # A request registered before the native scope owns the local
        # cancellation decision. Wait only for that existing transaction,
        # not for requests queued during native submission.
        if prelaunch is not None:
            # Wait for completion without consuming the requester's error.
            # An interruption of this caller must still abort submission.
            wait((prelaunch,))
        with self._lock:
            if self.state == RunState.CANCELLED:
                raise SubmissionNotStarted("Run was cancelled before submission")
            self._commit_record(RunRecord.begin_submission)

    def _publish_cancellation(self, status, before):
        with self._lock:
            if self.record.store is not None and self._observation_lock is None:
                self._commit_record(run_observation.apply_file_observation, status=status, before=before)
                return
            record = self._record_native(status, before=before)
            if record.file_completion_pending and self._native_scope is None:
                run_observation.apply_file_observation(record, publish=self._set_file_state)

    def cancel(self):
        """Cancel synchronously, sharing the result of a concurrent request."""
        require_sync_caller()
        with self._control_lock:
            future = self._cancel_future
            if future is not None:
                owner = False
            else:
                record = self._record
                if record.state.is_terminal:
                    return None
                if self._native_scope == "closing":
                    raise RuntimeError("Observation ended before cancellation was dispatched")
                local = self._native_scope is None and record.state == RunState.NEW
                future = Future()
                future.set_running_or_notify_cancel()
                self._cancel_future = future
                owner = True
        if not owner:
            return future.result()

        status = interrupted = failure = None
        try:
            if local:
                # Submission waits for this local transaction before launch.
                with self._lock:
                    if not self.file_state.is_terminal:
                        self._record_native(ExecutionStatus(RunState.CANCELLED))
            else:
                with self._control_lock:
                    self._control_lock.wait_for(
                        lambda: (record := self._record).execution.backend_id is not None
                        or record.state.is_terminal or self._native_scope != "open"
                    )
                    before = self.record
                if not before.state.is_terminal:
                    if before.execution.backend_id is None:
                        raise RuntimeError("No execution reference available for cancellation")
                    status, error, interrupted = self._cancel_native(before)
                    if error is not None:
                        raise error
                    if status is not None:
                        try:
                            self._publish_cancellation(status, before)
                        except KeyboardInterrupt as exc:
                            self._publish_cancellation(status, before)
                            interrupted = interrupted or exc
        except BaseException as exc:
            failure = exc
            if interrupted is not None:
                raise interrupted from exc
            raise
        finally:
            # Joiners receive the operation's outcome, not the owner's deferred interrupt.
            with self._control_lock:
                self._cancel_future = None
                if failure is None:
                    future.set_result(status)
                else:
                    future.set_exception(failure)
        if interrupted is not None:
            raise interrupted
        return status

    def _can_stop_observation(self):
        # A reattached observer does not own the original process lifetime,
        # even if that producer was launched in attached mode.
        return self.detached or not self._owns_execution

    def stop_observation(self):
        """Stop listeners; interrupt observation only if the execution survives."""
        with self._control_lock:
            if self._observation_stopped.is_set():
                return
            self._observation_stopped.set()
        self._output_observers.notify()
        if self._can_stop_observation():
            observer = self._observer
            if observer is not None:
                observer.get_loop().call_soon_threadsafe(observer.cancel)


__all__ = ["Run"]
