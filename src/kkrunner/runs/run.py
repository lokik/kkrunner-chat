"""A Run owns one client observation and its file reservation.

Native execution facts live in RunRecord; transport and file operations are
provided by the existing client services. The lifecycle caller owns cleanup.
"""
from __future__ import annotations

import asyncio
import logging
from concurrent.futures import Future, wait
from contextlib import suppress
from dataclasses import replace
from functools import partial
from threading import Condition, RLock

from kkrunner.backends.contracts import ObservationUnavailable, confirm_submission
from kkrunner.client import backend_execution
from kkrunner.client.output import OutputObservers, output_receiver, output_options
from kkrunner.execution import ExecutionStatus, FailurePhase, RunFileState, RunState
from kkrunner.files.streams import _close_distinct
from kkrunner.runs.base import SubmissionNotStarted
from kkrunner.runs import observation as run_observation
from kkrunner.runs.files import acknowledge_receipt
from kkrunner.runs.processing import ProcessingPending, captured_outcome, complete_processing, finish_files
from kkrunner.runs.records import RunRecord
from kkrunner.runs.stores import claim_file_ownership, resolve_record
from kkrunner.support.client_loop import require_sync_caller, run_on_client_loop_sync, wait_on_client_loop
from kkrunner.targets.contracts import Operation

_logger = logging.getLogger(__name__)


def _drain_cancellation(future):
    interrupted = None
    while future is not None and not future.done():
        try:
            wait((future,))
        except KeyboardInterrupt as exc:
            interrupted = interrupted or exc
    return interrupted


def _notify(callback, message, *args):
    if callback is not None:
        try:
            callback(*args)
        except Exception:
            _logger.exception(message)


class Run:
    """One-use observation handle. Lifecycle calls are serialized by the caller.

    Cancellation, refresh and subscriptions can overlap the lifecycle. File
    operations require exclusive ownership; publishing native facts does not.
    """

    def __init__(self, *, record, manager=None, spec=None, process_result=None,
                 callback=None, preprocess=None, output_listener=None):
        if process_result is not None and not record.processing_required:
            raise ValueError("A result callback requires processing_required=True")
        if preprocess is not None and not callable(preprocess):
            raise TypeError("preprocess must be callable")
        self._record, self.manager, self._spec = record, manager, spec
        self._preprocess, self._process_result = preprocess, process_result
        self.callback = callback
        self.result = self._exception = None
        self._settled = False
        self._lock = RLock()
        self._release_files = None
        # The transport may block independently of publishing a record.
        self._control_lock = Condition()
        self._native_scope = self._call = self._observer = self._cancel_future = None
        self._observation_stopped = False
        self._output_observers = OutputObservers(output_listener, stopped=lambda: self._observation_stopped)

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
            spec = ExecutionSpec.from_declarations(spec)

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
        submission_key = uuid4().hex if manager is not None else None

        if not target.is_local:
            spec.require_named_files(message="Remote execution requires named files")
        record = RunRecord.new(
            files=spec.files, metadata=metadata,
            processing_required=process_result is not None if processing_required is None else processing_required,
            directory=WorkingDirectory(spec.directory), target=target, backend=backend,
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
        with self._lock:
            try:
                self._record = operation(self._record, *args, **kwargs)
            except BaseException:
                if self.record.store is not None:
                    with suppress(BaseException):
                        self._record = resolve_record(self.record, self.record.store)
                raise
            return self.record

    def _publish_status(self, status, *, before=None, backend_id=None):
        return self._commit_record(RunRecord.update_native, status, before=before,
                                   backend_id=backend_id, recover_unobserved=(
                                       self._call is None and self._release_files is not None))

    @staticmethod
    def _record_received(publish, status, *, interrupted=None, **facts):
        # A known native reply must survive interruption of its publication.
        try:
            publish(status, **facts)
        except KeyboardInterrupt as exc:
            publish(status, **facts)
            return interrupted or exc
        return interrupted

    # File ownership and independent status observation.

    def _claim_observation(self):
        with self._lock:
            record = self.record
            if self._release_files is None:
                store = record.store
                if store is None and self.manager is not None:
                    store = self.manager.store
                self._release_files = (claim_file_ownership(record, store)[1].release
                                       if store is not None else lambda: None)
            if record.store is not None:
                try:
                    self._record = resolve_record(record, record.store)
                except BaseException as exc:
                    self._exception = exc
                    self._release_observation()
                    raise
            return self.record

    def _release_observation(self):
        with self._lock:
            release, self._release_files = self._release_files, None
            if release is not None:
                release()

    def close(self):
        self._spec = self._preprocess = None
        self._release_observation()

    def _apply_observation(self, status, before, *, collect=False):
        with self._lock:
            idle = self._release_files is None
            if idle and self.record.store is not None:
                return self._commit_record(run_observation.apply_file_observation,
                                           status=status, before=before, collect=collect)
            if status is not None:
                self._commit_record(RunRecord.update_native, status, before=before,
                                    recover_unobserved=idle)
            if idle and self.record.collection_pending():
                run_observation.finish_observed_files(self.record, collect=collect,
                                                      commit=self._commit_record)

    def refresh(self):
        before = self.record
        if before.store is not None:
            current, = run_observation.refresh_records((before,))
            with self._lock:
                self._record = current if self.record is before else resolve_record(before, before.store)
        else:
            status = None
            if before.native_query == "status":
                (_, status), = backend_execution.status_executions(before.execution)
            self._apply_observation(status, before, collect=True)
        return self.state

    # Submission: reserve -> preprocess -> stage -> publish launch boundary.

    def _check_cancelled(self, phase):
        if self.state == RunState.CANCELLED:
            raise asyncio.CancelledError(f"Run was cancelled {phase}")

    def _adopt_submission_namespace(self):
        from kkrunner.client.file_session import map_submission

        record = self.record
        directory, files = map_submission(record.execution.target, record.files,
                                          record.execution.directory, self._spec.mapping)
        with self._lock:
            self._check_cancelled("before adopting its namespace")
            record = self.record
            if files is not record.files:
                record = replace(record, files=files, execution=replace(record.execution, directory=directory))
            if self.manager is None:
                self._record = record
                return
            self._claim_observation()
        # Do not block cancellation on a store reservation. Reconcile a
        # reservation that committed before its caller received an exception.
        reserved = None
        try:
            reserved = self.manager.reserve(record)
        except BaseException:
            with suppress(BaseException):
                current = resolve_record(record, self.manager.store)
                if current.execution.submission_key == record.execution.submission_key:
                    reserved = current
            raise
        finally:
            if reserved is not None:
                with self._lock:
                    cancelled = self.state == RunState.CANCELLED
                    self._record = reserved
                    if cancelled:
                        self._publish_status(ExecutionStatus(RunState.CANCELLED))

    def submit(self, *, validate_inputs=None, on_submitted=None):
        if not self.detached:
            from kkrunner.backends.contracts import UnsupportedCapability
            raise UnsupportedCapability("This execution requires run()")
        self._operate(start=True, observe=False, validate_inputs=validate_inputs, on_submitted=on_submitted)

    def run(self, *, validate_inputs=None, on_submitted=None):
        return self._operate(start=self._spec is not None and self.backend_id is None, observe=True,
                             validate_inputs=validate_inputs, on_submitted=on_submitted)

    def wait(self):
        return self._operate(start=False, observe=True)

    def _operate(self, *, start, observe, validate_inputs=None, on_submitted=None):
        """One lifecycle entry and one settlement, whether launching or attaching.

        Rejected entry does not consume a handle. Once admitted, the caller
        owns all staging handles, the observation, and file settlement.
        """
        if start:
            if self._spec is None or self.record.store is not None:
                raise SubmissionNotStarted("An observation-only Run cannot submit")
            if not self.record.can_submit:
                if self.backend_id is None and self.state == RunState.CANCELLED:
                    self._preprocess = None
                    self._check_cancelled("before submission")
                raise RuntimeError(f"Run is already {self.state.value}")
        else:
            if self._settled:
                raise RuntimeError("Run observation already completed; use a fresh handle")
            record = self._claim_observation()
            follow = record.is_active and record.native_observation_pending
            if follow and (record.execution.backend_id is None or not record.execution.available):
                self._release_observation()
                if record.execution.backend_id is None:
                    raise RuntimeError("Run has not been submitted")
                raise ValueError("Unsupported backend or transport; only local history is available")
            observe = follow or (record.file_state.is_finalizing and self._output_observers.enabled
                                 and record.execution.target.available)
        handles = ()
        request = error = None
        complete = not start
        try:
            if start:
                from kkrunner.client.file_session import prepare_submission

                if self.manager is not None:
                    self._adopt_submission_namespace()
                else:
                    with self._lock:
                        self._check_cancelled("before submission")
                        self._claim_observation()
                        self._commit_record(RunRecord.update_files, file_state=RunFileState.PREPROCESSING)
                self._check_cancelled("before preprocessing")
                if self._preprocess is not None:
                    self._preprocess()
                    self._preprocess = None
                self._check_cancelled("during preprocessing")
                spec = self._spec
                handles = tuple(x for x in (spec.stdout, spec.stderr) if x is not None and not isinstance(x, int))
                if not self.record.execution.target.is_local and self.record.execution.directory.remote is None:
                    self._adopt_submission_namespace()
                self._check_cancelled("before staging")
                record = self.record
                request, files = prepare_submission(
                    record, spec=spec, sync=record.durable,
                    digest_inputs=record.requires_file_digests or validate_inputs is not None,
                )
                self._commit_record(RunRecord.update_files, files=files)
                if not record.execution.target.is_local:
                    remote_handles, handles = handles, ()
                    _close_distinct(remote_handles)
                self._check_cancelled("before submission")
                if validate_inputs is not None:
                    validate_inputs(self.record.files)
                accepted, error = self._execute(request=request, submit_only=not observe, on_submitted=on_submitted)
                complete = accepted and observe
            elif observe:
                _, error = self._execute()
        except BaseException as exc:
            error = exc
        return self._finish(handles=handles, error=error, complete=complete)

    # Transport: an invocation may survive submission, but never its observer.

    def _send_submission(self, record, request, *, follow_options, submit_only=False):
        execution = record.execution
        backend, target = execution.backend.implementation, execution.target
        streaming = hasattr(backend, "stream") and (not submit_only or not hasattr(backend, "submit"))
        operation = Operation.for_backend(backend, "stream" if streaming else "submit")
        spec, self._spec = self._spec, None
        if not streaming:
            return (*confirm_submission(target.call(operation, request)), None)
        options = {}
        if spec is not None and backend.accepts_local_io and target.is_local:
            files = {kind: handle for kind, handle in (("out", spec.stdout), ("err", spec.stderr))
                     if handle is not None}
            if files:
                options["files"] = files
            if spec.stdin is not None:
                options["stdin"] = spec.stdin

        async def submit():
            self._call = await target.open_call(
                operation, request, output_receiver(self._output_observers.emit_bytes, follow_options),
                output=not submit_only and self._output_observers.enabled, **options)
            return await self._call.wait(acceptance=True)

        facts, error, interrupted = wait_on_client_loop(submit)
        if error is not None:
            if interrupted is not None and not isinstance(error, (SubmissionNotStarted, ObservationUnavailable)):
                raise interrupted from error
            raise error
        return (*confirm_submission(*facts), interrupted)

    def _launch(self, request, *, follow_options, submit_only):
        try:
            self._commit_record(RunRecord.begin_submission)
        except (KeyboardInterrupt, asyncio.CancelledError):
            self._publish_status(ExecutionStatus(RunState.CANCELLED, message="Cancelled before backend submission"))
            raise
        before = self.record
        try:
            identity, status, interrupted = self._send_submission(
                before, request, follow_options=follow_options, submit_only=submit_only)
        except SubmissionNotStarted as exc:
            self._record_received(self._publish_status, exc.status or ExecutionStatus(
                RunState.FAILED, failure_phase=FailurePhase.LAUNCH, message=str(exc)))
            raise
        except BaseException as exc:
            cause = exc.__cause__ if isinstance(exc, KeyboardInterrupt) else None
            self._commit_record(RunRecord.observation_lost, before=before, message=str(cause or exc),
                                backend_id=exc.backend_id if isinstance(exc, ObservationUnavailable) else None)
            raise
        interrupted = self._record_received(self._publish_status, status, before=before,
                                            backend_id=identity, interrupted=interrupted)
        with self._control_lock:
            self._control_lock.notify_all()
        return status, interrupted

    async def _observe(self, operation, *args, **kwargs):
        stoppable = self.detached or self._call is None
        if stoppable:
            with self._control_lock:
                if self._observation_stopped:
                    return None
                self._observer = asyncio.current_task()
        try:
            return await operation(*args, **kwargs)
        finally:
            with self._control_lock:
                self._observer = None

    def _retire_observation(self):
        with self._control_lock:
            self._native_scope = "closing"
            cancellation = self._cancel_future
            self._control_lock.notify_all()
        try:
            interrupted = _drain_cancellation(cancellation)
        finally:
            facts = close_interrupt = None
            if self._call is not None:
                facts, error, close_interrupt = wait_on_client_loop(self._call.close, cancel_on_interrupt=False)
                self._call = None
                if error is not None:
                    _logger.warning("Backend observation cleanup failed: %s", error)
        return facts, interrupted or close_interrupt

    def _reconcile_observation(self, before, reply, failure, retired, *, monitor, accepted,
                               follow_options, interrupted, close_interrupt, stoppable, live):
        # Prefer evidence already received over a recovery query.
        lost = False
        if reply is None and retired is not None and self.backend_id is not None:
            before, reply = self.record, retired
        if reply is None and monitor and isinstance(failure, Exception) and self.record.native_query == "status":
            with suppress(Exception):
                current = self.record
                reply = backend_execution.recover_observation(current.execution, failure, observe_status=not live)
                if reply is not None:
                    before, lost = current, True
        stopped = failure is None or (isinstance(failure, asyncio.CancelledError)
                                      and stoppable and self._observation_stopped)
        status, delivery = reply or (None, None)
        if status is not None and status.state.is_terminal:
            if status is not before and (status is not accepted or status.output_pending is None):
                interrupted = self._record_received(self._publish_status, status, before=before,
                                                    interrupted=interrupted)
        elif status is not None or (monitor and not self.state.is_terminal):
            message = "Observation detached" if status is None and stopped else str(failure) if failure else None
            interrupted = self._record_received(
                partial(self._commit_record, RunRecord.observation_lost, message=message),
                status, before=before, interrupted=interrupted)
        if monitor and delivery is not None:
            try:
                backend_execution.complete_output(
                    before.execution.target, status, delivery, self._output_observers.emit_bytes,
                    output_pending=False if status is before else status.output_pending,
                    subscription=self._output_observers, follow_options=follow_options, lost=lost,
                    replay=interrupted is close_interrupt is None and (failure is None or isinstance(failure, Exception)),
                    wait=partial(run_on_client_loop_sync, self._observe))
            except asyncio.CancelledError:
                if not self._observation_stopped:
                    raise
        output_error = delivery.get("output_error") if delivery else None
        if not output_error and monitor and delivery is None and isinstance(failure, ObservationUnavailable):
            output_error = failure.output_error
        if output_error:
            _logger.warning("Output delivery failed: %s", output_error)
        elif monitor and delivery is None and self.state.is_terminal and isinstance(failure, Exception):
            _logger.warning("Output observation interrupted: %s", failure)
        if monitor and interrupted is not None:
            raise interrupted from failure
        if monitor and not stopped and not isinstance(failure, Exception):
            raise failure
        return interrupted or close_interrupt

    def _execute(self, *, request=None, on_submitted=None, submit_only=False):
        """Native scope only. The lifecycle owner settles files afterwards."""
        starting = request is not None
        accepted = error = self._exception = None
        try:
            record = self.record
            options = output_options(*record.files.outputs.stream_paths(
                remote=not record.execution.target.is_local), from_start=True, live=starting)
            monitor = False
            with self._control_lock:
                self._native_scope = "open"
            try:
                if starting:
                    accepted, interrupted = self._launch(request, follow_options=options, submit_only=submit_only)
                    _notify(on_submitted, "Submission observer failed", self)
                    if interrupted is not None:
                        raise interrupted
                monitor = not submit_only
            finally:
                try:
                    before, call = self.record, self._call
                    stoppable = self.detached or call is None
                    reply = failure = interrupted = None
                    try:
                        if monitor:
                            if call is None and not before.native_observation_pending:
                                reply = before, {}
                            elif not (stoppable and self._observation_stopped):
                                reply, failure, interrupted = wait_on_client_loop(
                                    self._observe, backend_execution.follow_native, before.execution,
                                    self._output_observers.emit_bytes, subscription=self._output_observers,
                                    follow_options=options, call=call)
                    except BaseException as exc:
                        failure = exc
                    finally:
                        retired, close_interrupt = self._retire_observation()
                    interrupted = self._reconcile_observation(
                        before, reply, failure, retired, monitor=monitor, accepted=accepted,
                        follow_options=options, interrupted=interrupted, close_interrupt=close_interrupt,
                        stoppable=stoppable, live=call is not None)
                finally:
                    try:
                        if not submit_only and not self._observation_stopped:
                            self._output_observers.finish_bytes()
                    except BaseException as exc:
                        _logger.warning("Output decoder cleanup failed: %s", exc)
                    finally:
                        with self._control_lock:
                            self._native_scope = None
        except BaseException as exc:
            error = exc
        return accepted is not None, error

    # File completion is performed exactly once by the lifecycle owner.

    def _finish(self, *, handles=(), error=None, complete=True):
        """Retire client resources, settle files, and publish one result."""
        record, result = self.record, None
        close_error = pending = None
        acknowledge = False
        try:
            try:
                _close_distinct(handles)
            except BaseException as exc:
                if complete and isinstance(exc, Exception):
                    close_error = exc
                elif complete:
                    raise
                elif error is None:
                    error = exc
                else:
                    _logger.warning("File cleanup after failed submission also failed: %s", exc)
            if complete:
                with self._control_lock:
                    cancellation = self._cancel_future if self.state.is_terminal else None
                interrupted = _drain_cancellation(cancellation)
                error = error or interrupted
                record = self.record
                if record.collection_pending():
                    collecting = record.file_state.is_finalizing
                    record, close_error = finish_files(record, commit=self._commit_record, close_error=close_error)
                    acknowledge = collecting
                if close_error is None and record.file_state == RunFileState.READY and self._process_result is not None:
                    record, result = complete_processing(
                        self._commit_record(RunRecord.update_files, file_state=RunFileState.POSTPROCESSING),
                        self._process_result, publish=partial(self._commit_record, RunRecord.update_files))
                elif record.file_state == RunFileState.DONE or (
                        record.is_active and not record.state.is_terminal and error is None):
                    result = captured_outcome(record)
                elif error is None and close_error is None:
                    pending = {
                        RunFileState.POSTPROCESSED: "Another observer processed this Run",
                        RunFileState.WAITING: "Backend output is still being published",
                        RunFileState.PREPROCESSING: "Interrupted preprocessing requires refresh()",
                        RunFileState.FINALIZING: "File collection requires an available target",
                        RunFileState.POSTPROCESSING: "Interrupted processing requires explicit retry",
                        RunFileState.READY: "Postprocessing requires a client callback",
                    }.get(record.file_state)
                if close_error is not None and (acknowledge or error is None):
                    error = close_error
                if error is None and record.file_state == RunFileState.FAILED:
                    error = RuntimeError(record.file_message or "Run file processing failed")
            elif error is not None and self.backend_id is None and (
                    self.state in (RunState.NEW, RunState.CANCELLED) or self.record.failure_phase == FailurePhase.LAUNCH):
                if self.record.is_active:
                    self._commit_record(RunRecord.settle_collection, skip=True, collection_error=error)
                if self.state == RunState.CANCELLED:
                    raise asyncio.CancelledError("Run was cancelled before submission") from error
        except BaseException as exc:
            record, error = self.record, exc
        finally:
            try:
                self.close()
                if acknowledge:
                    acknowledge_receipt(record)
            except BaseException as exc:
                error = error or exc
        self._exception = ProcessingPending(pending) if error is None and pending is not None else error
        if complete:
            self.result, self._settled = result, True
            _notify(self.callback, "Completion observer failed", record, result)
        if self._exception is not None:
            raise self._exception
        return result

    # Concurrent controls. Native cancellation is shared until its publication.

    def _request_cancel(self, record):
        call = self._call
        if call is None or not record.execution.backend.implementation.stream_accepts_cancel:
            return backend_execution.cancel_native(record.execution), None, None

        async def cancel():
            try:
                await call.cancel()
            except OSError:
                if not record.detached:
                    raise
            if record.detached:
                return (await call.wait())[0]

        return wait_on_client_loop(cancel, cancel_on_interrupt=False)

    def cancel(self):
        require_sync_caller()
        with self._control_lock:
            pending = self._cancel_future
            if pending is None:
                if self.state.is_terminal:
                    return None
                if self._native_scope == "closing":
                    raise RuntimeError("Observation ended before cancellation was dispatched")
                self._cancel_future = future = Future()
        if pending is not None:
            return pending.result()
        status = interrupted = failure = None
        try:
            if self.state == RunState.NEW:
                with self._lock:
                    if self.state == RunState.NEW:
                        if not self.file_state.is_terminal:
                            self._publish_status(ExecutionStatus(RunState.CANCELLED))
                        return None
            with self._control_lock:
                self._control_lock.wait_for(lambda: self.backend_id is not None
                                            or self.state.is_terminal or self._native_scope != "open")
                before = self.record
            if not before.state.is_terminal:
                if before.execution.backend_id is None:
                    raise RuntimeError("No execution reference available for cancellation")
                status, error, interrupted = self._request_cancel(before)
                if error is not None:
                    raise error
                if status is not None:
                    interrupted = self._record_received(self._apply_observation, status, before=before,
                                                        interrupted=interrupted)
        except BaseException as exc:
            failure = exc
            if interrupted is not None:
                raise interrupted from exc
            raise
        finally:
            with self._control_lock:
                self._cancel_future = None
                if failure is None:
                    future.set_result(status)
                else:
                    future.set_exception(failure)
        if interrupted is not None:
            raise interrupted
        return status

    def stop_observation(self):
        with self._control_lock:
            if self._observation_stopped:
                return
            self._observation_stopped = True
            if (observer := self._observer) is not None:
                observer.get_loop().call_soon_threadsafe(observer.cancel)
        self._output_observers.notify()

    def add_output_listener(self, callback):
        self._output_observers.add(callback)

    def remove_output_listener(self, callback):
        self._output_observers.remove(callback)


__all__ = ["Run"]
