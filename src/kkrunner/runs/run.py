"""One client-side Run lifecycle, with optional durable RunRecord storage.

Backend jobs own execution; Run owns observation completion and application
postprocessing.  RunManager is the sole authority for durable state changes.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from dataclasses import replace
from threading import Lock

from kkrunner.execution import ExecutionStatus, FailurePhase, NO_EXECUTION_FAILURES, RunFileState, RunState
from kkrunner.runs.base import (
    ExecutionOutcome,
    ExecutionResources,
    SubmissionNotStarted,
)
from kkrunner.runs.processing import (
    ProcessingPending, captured_outcome, collection_failure_phase, collect_result_files,
    process_captured_outcome,
)
from kkrunner.runs.records import RunRecord, _changed_record, _native_changes, record_file_progress
from kkrunner.runs.stores import resolve_record


class Run:
    """Client-side execution with one completion and processing state machine.

    Every Run owns a RunRecord. Only tracked runs register it in a store.
    The supplied job handles raw execution and observation, not client
    postprocessing or persistence.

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
        self, job, file_session, *, client, manager=None, record=None,
        process_result=None, callback=None, owned_resources=None,
        preprocess=None, detached=False, observation_lock=None,
    ):
        if record is None:
            if manager is not None:
                raise ValueError("A tracked Run requires a record")
            directory = file_session.working_directory
            record = RunRecord.new(
                directory=directory.local, remote_directory=directory.remote,
                target=client.target, backend=client.backend, files=file_session.files,
                detached=detached, processing_required=process_result is not None,
            )
            if job.backend_id is not None:
                record = _changed_record(
                    record, file_state=RunFileState.WAITING,
                    **_native_changes(record, record, job.status(), backend_id=job.backend_id),
                )
        if record.store is not None and manager is None:
            raise ValueError("A stored record requires its RunManager")
        if process_result is not None and not record.processing_required:
            raise ValueError("Result processing was not declared in RunRecord")
        if owned_resources is not None and not isinstance(owned_resources, ExecutionResources):
            raise TypeError("owned_resources must be ExecutionResources or None")
        self._owned_resources = owned_resources
        self._busy = False
        self._closed = False
        self._job = job
        self._file_session = file_session
        self.client = client
        self.detached = record.detached
        self.manager = manager
        self._record = record
        if preprocess is not None and not callable(preprocess):
            raise TypeError("preprocess must be callable")
        self._preprocess = preprocess
        self._process_result = process_result
        self.callback = callback
        self.result = None
        self._exception = None
        self._result_exception = None
        self._settled = False
        self._started = False
        self._lock = Lock()
        self._completion_lock = Lock()
        self._observation_lock = observation_lock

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

        if manager is not None:
            if manager.store is None:
                raise ValueError("A tracked Run requires a RunManager with a store")
            require_persistable_target(client.target)
        elif project_id is not None:
            raise ValueError("Project membership requires a tracked Run")
        if processing_required is False and process_result is not None:
            raise ValueError("A result callback requires processing_required=True")

        submission_key = uuid4().hex if manager is not None else None
        job, file_session = client.create_run_parts(spec, submission_key=submission_key)
        record = RunRecord.new(
            files=file_session.files, metadata=metadata,
            processing_required=process_result is not None if processing_required is None else processing_required,
            directory=spec.directory, target=client.target, backend=client.backend,
            run_id=run_id, project_id=project_id, submission_key=submission_key,
            detached=detached,
        )
        job.configure_detached(detached)
        if output_listener is not None:
            job.add_output_listener(output_listener)
        return cls(
            job, file_session, client=client, manager=manager, record=record,
            process_result=process_result, callback=callback, detached=detached,
            owned_resources=owned_resources, preprocess=preprocess,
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
        return self._file_session.spec

    @property
    def backend_id(self):
        return self._job.backend_id

    @property
    def execution(self):
        return self._record.execution

    @property
    def files(self):
        if not self._record.is_active or self._record.files.captured_at is not None:
            return self._record.files
        return self._file_session.files

    @property
    def exception(self):
        return self._exception or self._job.exception

    def _native_source(self):
        """Choose one source for all execution facts, without I/O.

        The live Job may observe an exit before the Run can publish it.
        A settled tracked handle instead follows the record, including
        explicit refresh by this client. Preparation failures belong to the
        file lifecycle, not to the native execution state.
        """
        record = self._record
        if record.state.is_terminal or (self._settled and record.file_state != RunFileState.NEW):
            return record
        status = self._job.status()
        if record.store is not None and record.state != RunState.NEW and not status.state.is_terminal:
            return record
        return status

    @property
    def failure_phase(self):
        return self._native_source().failure_phase

    @property
    def failure_message(self):
        return self._native_source().message

    @property
    def return_code(self):
        return self._native_source().return_code

    @property
    def state(self):
        """Native execution facts; file preparation and parsing never change them."""
        return self._native_source().state

    @property
    def file_state(self):
        return self._record.file_state

    @property
    def file_failure_phase(self):
        return self._record.file_failure_phase

    @property
    def file_message(self):
        return self._record.file_message

    @property
    def _durable(self):
        return self._record.store is not None and self._record.store.durable

    def _set_file_state(self, state, *, files=None):
        with self._completion_lock:
            record = self._record
            self._record = record.update(lambda latest: record_file_progress(
                record, latest, file_state=state, files=files,
            ))

    def _record_native(self, status, *, backend_id=None):
        record = self._record
        self._record = record.update(lambda latest: _changed_record(
            latest, **_native_changes(record, latest, status, backend_id=backend_id),
        ))

    def _publish_execution(self, *, accepted=False):
        """Publish observed native facts, preferring confirmed stored cancellation."""
        status = self._job.status()
        with self._completion_lock:
            self._record_native(status, backend_id=self.backend_id if accepted else None)
            pending = status.output_pending or (
                self._record.state.is_terminal and not status.state.is_terminal
                and status.file_error is None
                and self._record.file_state in (RunFileState.NEW, RunFileState.WAITING)
            )
            return ExecutionStatus.from_record(
                self._record, output_pending=pending, file_error=status.file_error,
            )

    def _failed_files(self, phase, exc):
        self._exception = exc
        return dict(file_state=RunFileState.FAILED, file_failure_phase=phase,
                    file_message=str(exc))

    def add_output_listener(self, callback):
        return self._job.add_output_listener(callback)

    def remove_output_listener(self, callback):
        return self._job.remove_output_listener(callback)

    def snapshot_file(self, file, *, destination=None):
        from kkrunner.client.file_access import FileAccess
        return FileAccess(self.client.target).snapshot_file(self, file, destination=destination)

    async def _finish_async(self, *, on_submitted=None):
        """Observe execution once, then independently finalize its files."""
        completion = None
        try:
            record = self._record
            if on_submitted is None and not record.is_active:
                if record.file_state == RunFileState.FAILED:
                    self._exception = RuntimeError(record.file_message or "Run file processing failed")
                elif record.file_state == RunFileState.POSTPROCESSED:
                    self._result_exception = ProcessingPending("Another observer processed this Run")
                else:
                    self.result = captured_outcome(record.files, record)
                return
            # A previously confirmed terminal record needs no backend query.
            # Fresh execution still owns its live call and must drain it.
            if (on_submitted is None and record.state.is_terminal
                    and record.file_state in (RunFileState.COLLECTING, RunFileState.READY, RunFileState.POSTPROCESSING)):
                status = ExecutionStatus.from_record(record)
            else:
                try:
                    if on_submitted is None:
                        await self._job.wait_async()
                    else:
                        await self._job.run_async(on_submitted=on_submitted)
                except BaseException as exc:
                    if on_submitted is not None and not self._started:
                        raise
                    self._exception = exc
                status = self._publish_execution()
            self.result = ExecutionOutcome.from_files(self._file_session.files, status)
            if not status.state.is_terminal:
                if self._exception is not None:
                    self.result = None
                return
            if status.output_pending:
                self._result_exception = ProcessingPending("Backend output is still being published")
                self.result = None
                return
            if self.file_state == RunFileState.POSTPROCESSING:
                self._result_exception = ProcessingPending("Interrupted processing requires explicit retry")
                return

            if self.file_state != RunFileState.READY:
                if status.file_error is None and status.failure_phase not in NO_EXECUTION_FAILURES:
                    self._set_file_state(RunFileState.COLLECTING)

                def persist_plan(files):
                    with self._completion_lock:
                        record = self._record
                        self._record = record.update(lambda latest: record_file_progress(record, latest, files=files))

                fields, error = await collect_result_files(
                    self._file_session, status,
                    processing_required=self._record.processing_required,
                    on_resolved=persist_plan,
                    sync=self._durable,
                )
                state = fields["file_state"]
                if state == RunFileState.FAILED:
                    completion = self._failed_files(fields["file_failure_phase"], error or OSError(fields["file_message"]))
                    completion["files"] = fields["files"]
                    return
                if state == RunFileState.DONE:
                    self.result = captured_outcome(fields["files"], status)
                    completion = fields
                    return
                self._set_file_state(RunFileState.READY, files=fields["files"])
            if self._process_result is None:
                self._result_exception = ProcessingPending("Postprocessing requires a client callback")
                self.result = None
                return
            try:
                if self.manager is not None:
                    self._record = await self.manager._begin_processing_async(self._record)
                else:
                    self._set_file_state(RunFileState.POSTPROCESSING)
                self.result = process_captured_outcome(self._record, self._process_result)
            except ProcessingPending as exc:
                self._result_exception = exc
                self.result = None
                return
            except BaseException as exc:
                self.result = None
                completion = self._failed_files(FailurePhase.POSTPROCESSING, exc)
                return
            completion = dict(file_state=RunFileState.POSTPROCESSED)
        except BaseException as exc:
            if on_submitted is not None and not self._started:
                raise
            self._exception = exc
            if self.state.is_terminal:
                completion = self._failed_files(collection_failure_phase(not self._file_session.files_are_local), exc)
        finally:
            if on_submitted is None or self._started:
                await self._settle_async(completion)

    async def _settle_async(self, completion):
        """Release resources, publish completion, and then release file ownership."""
        receipt = None
        try:
            self._file_session.close()
        except BaseException as exc:
            if self._exception is None:
                self._exception = exc
            if (self.state.is_terminal and self._record.is_active
                    and (completion is None or completion["file_state"] != RunFileState.FAILED)):
                completion = self._failed_files(collection_failure_phase(not self._file_session.files_are_local), exc)
        try:
            with self._completion_lock:
                record = self._record
                if record.is_active and completion is not None:
                    completion.setdefault("files", self._file_session.files)
                    try:
                        cleanup_error = self._persist_completion(record, **completion)
                    except BaseException:
                        if record.store is not None:
                            self._record = resolve_record(record, record.store)
                        raise
                    if cleanup_error is not None and self._exception is None:
                        self._exception = cleanup_error
                    if record.store is not None:
                        receipt = self._record
                elif record.store is not None:
                    self._record = resolve_record(record, record.store)
                    if self._record.file_state == RunFileState.READY:
                        receipt = self._record
        except BaseException as exc:
            if self._exception is None:
                self._exception = exc
        finally:
            if self._owned_resources is not None:
                self._release_resources(preserve=True, suppress_errors=True)
        try:
            self._release_observation()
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
            try:
                if self.callback is not None:
                    self.callback(self.result)
            except BaseException as exc:
                self._result_exception = exc
            finally:
                self._settled = True

    def _close_files_after_failed_submission(self):
        """Cleanup must not replace the submission error or skip its record."""
        try:
            self._file_session.close()
        except BaseException as cleanup_error:
            import logging
            logging.getLogger(__name__).warning(
                "File cleanup after failed submission also failed: %s", cleanup_error,
            )

    def submit(self, *, validate_inputs=None, on_submitted=None):
        """Launch independently; do not start an observer."""
        from kkrunner.support.async_utils import run_coro_sync
        return run_coro_sync(self.submit_async(
            validate_inputs=validate_inputs, on_submitted=on_submitted,
        ))

    async def submit_async(self, *, validate_inputs=None, on_submitted=None):
        if not self.detached:
            from kkrunner.backends.contracts import UnsupportedCapability
            raise UnsupportedCapability("This execution requires run() or run_async()")
        self._begin_submission()
        try:
            await self._submit_impl(validate_inputs, observe=False, on_submitted=on_submitted)
        finally:
            with self._lock:
                self._busy = False

    def _begin_submission(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("Run is closed")
            if self._settled and isinstance(self._exception, asyncio.CancelledError):
                raise self._exception
            if self._busy or self._started or self._settled:
                raise RuntimeError("Run already submitted")
            if self._record.state != RunState.NEW or self._record.file_state != RunFileState.NEW:
                raise RuntimeError(f"Run is already {self._record.state.value}")
            if self._job.state != RunState.NEW:
                raise RuntimeError(f"Job is already {self._job.state.value}")
            self._busy = True
 
    async def _submit_impl(self, validate_inputs=None, *, observe=True, on_submitted=None):
        manager = self.manager
        submitted = False
        try:
            if manager is not None:
                directory, files = await self._file_session.submission_footprint_async()
                self._record = replace(
                    self._record, files=files,
                    execution=replace(self._record.execution, directory=directory),
                )
                # Keep staging ownership from the instant the reservation becomes visible.
                self._claim_observation()
                # Reservation and duplicate-submit checks are atomic at the store.
                self._record = await manager.reserve_async(self._record, preprocessing=True, recover_conflicts=True)
            else:
                self._set_file_state(RunFileState.PREPROCESSING)
            if self._job.state == RunState.CANCELLED:
                raise asyncio.CancelledError("Run was cancelled before preprocessing")
            if self._preprocess is not None:
                self._preprocess()
            if self._job.state == RunState.CANCELLED:
                raise asyncio.CancelledError("Run was cancelled during preprocessing")
            # Only disk-backed history requires a durability barrier.
            request = await self._file_session.prepare_submission_async(
                sync=self._durable,
            )
            if self._record.store is None:
                self._record = replace(self._record, execution=replace(
                    self._record.execution, directory=self._file_session.working_directory,
                ))
            self._set_file_state(RunFileState.PREPROCESSING, files=self._file_session.files)

            if self._job.state == RunState.CANCELLED:
                raise asyncio.CancelledError("Run was cancelled before submission")
            try:
                if not self._file_session.is_local:
                    # Release client handles before the remote producer starts.
                    self._file_session.close()
                self._job.configure_submission(request, **self._file_session.observation())
            except SubmissionNotStarted:
                raise
            except Exception as exc:
                raise SubmissionNotStarted(str(exc)) from exc
            if validate_inputs is not None:
                validate_inputs(self.files)
                if self._job.state == RunState.CANCELLED:
                    raise asyncio.CancelledError("Run was cancelled before submission")

            if manager is not None:
                self._record = manager._begin_submission_owned(self._record)
            else:
                self._record = _changed_record(self._record, state=RunState.SUBMITTING,
                                               file_state=RunFileState.WAITING)
            submitted = True

            async def accepted():
                self._publish_execution(accepted=True)
                self._started = True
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
                await self._finish_async(on_submitted=accepted)
            else:
                await self._job.submit_async(on_submitted=accepted)
                self._publish_execution()
                self._file_session.close()
                self._release_observation()
        except BaseException as exc:
            # A preflight error is provably before Job.submit(). Once the
            # boundary has been crossed, only SubmissionNotStarted proves
            # that nothing launched. Every other failure is uncertain.
            definitely_absent = isinstance(exc, SubmissionNotStarted) or not submitted
            self._close_files_after_failed_submission()
            cancelled = definitely_absent and self._job.state == RunState.CANCELLED
            self._exception = asyncio.CancelledError("Run was cancelled before submission") if cancelled else exc
            try:
                if definitely_absent:
                    failed = not submitted and not cancelled
                    cleanup_error = self._persist_completion(
                        self._record, status=self._job.status(),
                        file_state=RunFileState.FAILED if failed else RunFileState.DONE,
                        file_failure_phase=FailurePhase.PREPROCESSING if failed else None,
                        file_message=str(exc) if failed else None,
                        files=self._file_session.files.skip_pending_files(),
                    )
                    if cleanup_error is not None:
                        raise cleanup_error
                else:
                    # Job owns native submission and observation facts. A
                    # local cleanup failure after acceptance cannot invalidate
                    # an already observed execution state.
                    self._release_resources(preserve=True, suppress_errors=True)
                    if not self._started:
                        backend_id = self.backend_id
                        state = RunState.SUBMITTING if backend_id is None else RunState.UNKNOWN
                        with self._completion_lock:
                            self._record_native(ExecutionStatus(state, message=str(exc)), backend_id=backend_id)

            finally:
                self._release_observation()
                self._settled = True
            if cancelled:
                raise self._exception from exc
            raise

    def _claim_observation(self):
        if self.manager is not None and self._observation_lock is None:
            self._observation_lock = self.manager._claim_client_files(self._record)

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

    def _persist_completion(self, record, *, file_state, files,
                            file_failure_phase=None, file_message=None, status=None):
        """Release resources and record file completion before ending reservation."""
        try:
            files = record.files.merge_result(files)
            # Classify the actual manifest before choosing resource cleanup.
            # FileSession has already recorded output publication failures.
            if files.failed_files and file_failure_phase is None:
                file_state = RunFileState.FAILED
                file_failure_phase = collection_failure_phase(
                    record.execution.target.transfers_files(shared_filesystem=files.shared_filesystem),
                )
                file_message = files.availability_message or file_message
        except BaseException:
            self._release_resources(preserve=True, suppress_errors=True)
            raise
        preserve = record.store is not None and (
            record.store.durable or file_failure_phase in (FailurePhase.DOWNLOAD, FailurePhase.POSTPROCESSING)
        )
        cleanup_error = None
        try:
            self._release_resources(preserve=preserve,
                                    suppress_errors=(file_state == RunFileState.FAILED
                                                     or (record.store is None and self.exception is not None)))
        except BaseException as exc:
            cleanup_error = exc
            file_state, file_failure_phase, file_message = RunFileState.FAILED, FailurePhase.FILES, str(exc)
        self._record = record.update(lambda latest: record_file_progress(
            record, latest, status=status, files=files, file_state=file_state,
            file_failure_phase=file_failure_phase, file_message=file_message,
        ))
        if cleanup_error is None and self._record.file_state == RunFileState.FAILED and self._exception is None:
            cleanup_error = OSError(self._record.file_message or "Run file processing failed")
        return cleanup_error

    def _result_or_raise(self):
        if self._exception is not None:
            raise self._exception
        if self._result_exception is not None:
            raise self._result_exception
        return self.result

    def wait(self):
        """Observe and finalize an already submitted execution in this thread."""
        from kkrunner.support.async_utils import run_coro_sync
        if self._settled:
            return self._result_or_raise()
        return run_coro_sync(self.wait_async())

    async def wait_async(self):
        with self._lock:
            if self._settled:
                return self._result_or_raise()
            if self._closed:
                raise RuntimeError("Run is closed")
            if self._busy:
                raise RuntimeError("Run already has an active caller")
            if self.backend_id is None:
                raise RuntimeError("Run has not been submitted")
            self._busy = True
        try:
            self._claim_observation()
            # A rejected claim has not started an observation and must not
            # consume this handle's resources. Only the owner may proceed.
            try:
                if self._record.store is not None:
                    self._record = resolve_record(self._record, self._record.store)
                    if self._record.is_active and (
                        self._record.files != self._file_session.files
                        or self._record.execution.directory != self._file_session.working_directory
                    ):
                        # Another owner may have frozen a collection plan or
                        # captured files since submit() released ownership.
                        # Resume that manifest, not the submission snapshot.
                        from kkrunner.client.file_session import FileSession

                        self._file_session.close()
                        self._file_session = FileSession.from_attachment(
                            self.client.target, self._record.execution, self._record.files,
                        )
                if (not self._record.state.is_terminal
                        or self._record.file_state in (RunFileState.NEW, RunFileState.WAITING)):
                    self._job.configure_observation(**self._file_session.observation())
                self._started = True
                await self._finish_async()
            except BaseException:
                if not self._settled:
                    try:
                        self._file_session.close()
                    finally:
                        try:
                            self._release_resources(preserve=True, suppress_errors=True)
                        finally:
                            self._release_observation()
                raise
        finally:
            with self._lock:
                self._busy = False
        return self._result_or_raise()

    def run(self, *, validate_inputs=None, on_submitted=None):
        """Execute in the caller's thread, without starting client monitors."""
        from kkrunner.support.async_utils import run_coro_sync
        if self._settled:
            return self._result_or_raise()
        return run_coro_sync(self.run_async(
            validate_inputs=validate_inputs, on_submitted=on_submitted,
        ))

    async def run_async(self, *, validate_inputs=None, on_submitted=None):
        """Stage, observe and finalize in the caller's asyncio loop."""
        if self._settled:
            return self._result_or_raise()
        if self._started or self._job.state != RunState.NEW:
            if self.backend_id is not None:
                return await self.wait_async()
        self._begin_submission()
        try:
            await self._submit_impl(validate_inputs, on_submitted=on_submitted)
        finally:
            with self._lock:
                self._busy = False
        return self._result_or_raise()

    def refresh(self):
        """Explicitly refresh native execution and tracked file progress."""
        with self._completion_lock:
            if self._record.store is not None:
                self._record = self.manager.refresh((self._record,))[0]
                return self.state
            if self.backend_id is not None:
                self._job.refresh_status()
                self._record_native(self._job.status(), backend_id=self.backend_id)
            return self.state

    def stop_observation(self):
        return self._job.stop_observation()

    def close(self):
        """Close the client handle after its own work settles, without cancelling the job."""
        with self._lock:
            if self._closed:
                return
            if self._busy and not self._settled:
                raise RuntimeError(f"Cannot close resources while Run is {self.state.value}")
            self._closed = True
        try:
            self._file_session.close()
        finally:
            try:
                self._release_resources(preserve=self.backend_id is not None)
            finally:
                self._release_observation()

    def cancel(self):
        with self._lock:
            if self._record.state.is_terminal:
                result = Future()
                result.set_result(None)
                return result
        result = self._job.cancel()
        with self._lock:
            cancelled_before_submit = (
                not self._busy and not self._started and not self._settled
                and self.backend_id is None and self._job.state == RunState.CANCELLED
            )
            if cancelled_before_submit:
                self._exception = asyncio.CancelledError("Run was cancelled before submission")
                self._settled = True
        if cancelled_before_submit:
            self._close_files_after_failed_submission()
            self._release_resources(suppress_errors=True)
            record = self._record
            self._record = record.update(lambda latest: record_file_progress(
                record, latest, status=self._job.status(), file_state=RunFileState.DONE,
                files=self._file_session.files.skip_pending_files(),
            ))
            return result
        # Publish confirmed cancellation before the cancellation future resolves.
        published = Future()

        def persist(source):
            try:
                status = source.result()
                if status is not None and (status.state.is_terminal or status.file_error is not None) and self._started:
                    with self._completion_lock:
                        if self._record.store is not None:
                            self._record = self.manager.update(self._record, status)
                        else:
                            self._record_native(status, backend_id=self.backend_id)
                published.set_result(status)
            except BaseException as exc:
                published.set_exception(exc)

        result.add_done_callback(persist)
        return published


__all__ = ["Run"]
