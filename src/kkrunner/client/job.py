"""Generic client handle for a backend execution.

Job owns client submission/observation state and listeners. Its backend binding
owns execution semantics; the transport owns invocation resources. No process
identity, return-code interpretation or backend-mode selection lives here.
"""

from __future__ import annotations

import asyncio
import codecs
import warnings
from concurrent.futures import Future
from dataclasses import replace
from threading import Event, Lock, RLock

from kkrunner.backends.contracts import SubmissionNotStarted
from kkrunner.client.backend_execution import DirectExecution, ManagedExecution
from kkrunner.client.contracts import OutputSubscription
from kkrunner.execution import ExecutionStatus, FailurePhase, RunFileState, RunState, merge_terminal_outcome
from kkrunner.support.async_utils import run_coro_sync as _run_sync


class OutputObserverWarning(RuntimeWarning):
    """An output observer failed while the calculation itself keeps running."""


class OutputObservers:
    """Deliver raw output without allowing observers to affect execution."""

    def __init__(self, listener=None):
        self._listeners = [] if listener is None else [listener]
        self._lock = Lock()
        self._decoders = {}

    @property
    def has_listeners(self):
        with self._lock:
            return bool(self._listeners)

    def add(self, callback):
        with self._lock:
            self._listeners.append(callback)

    def remove(self, callback):
        """Remove a registration, if it is still present."""
        with self._lock:
            try:
                self._listeners.remove(callback)
            except ValueError:
                return
            if not self._listeners:
                self._decoders.clear()

    def emit_bytes(self, data, kind):
        """Preserve UTF-8 characters spanning successive byte chunks."""
        if not data:
            return
        with self._lock:
            if not self._listeners:
                return
            decoder = self._decoders.get(kind)
            if decoder is None:
                decoder = self._decoders[kind] = codecs.getincrementaldecoder("utf8")(errors="replace")
            text = decoder.decode(data)
        if text:
            self._emit(text, kind)

    def finish_bytes(self):
        """Flush incomplete UTF-8 sequences once at the end of observation."""
        with self._lock:
            pending = [(kind, decoder.decode(b"", final=True)) for kind, decoder in self._decoders.items()]
            self._decoders.clear()
        for kind, text in pending:
            if text:
                self._emit(text, kind)

    def _emit(self, text, kind):
        with self._lock:
            listeners = tuple(self._listeners)
        for callback in listeners:
            try:
                callback(text, kind)
            except Exception as exc:
                self.remove(callback)
                warnings.warn(
                    f"Output observer {callback!r} failed: {exc}",
                    OutputObserverWarning,
                    stacklevel=4,
                )


class Job:
    """One client handle for any selected execution backend."""

    def __init__(self, execution: DirectExecution | ManagedExecution, *, initial_status=None, output_listener=None):
        self.execution = execution
        self._standalone_status = (initial_status if initial_status is not None else
                                   ExecutionStatus(RunState.NEW if execution.backend_id is None else RunState.UNKNOWN))
        self._run = None
        self._publication = (None, None)
        self._lock = RLock()
        self._settled = False
        self._exception = None
        self._loop = None
        self._request = None
        self._cancel_future = None
        self._cancel_task = None
        self._observer = None
        self._observation_stopped = Event()
        self._output_observers = OutputObservers(output_listener)
        self._output_requested = None
        self._output_error = None

    @property
    def backend_id(self):
        return self.execution.backend_id

    @property
    def observing(self):
        return self._loop is not None

    @property
    def output_error(self):
        """A client delivery error is independent of the backend's outcome."""
        return self._output_error

    @property
    def state(self):
        """Last observed state; inspecting a Job never performs I/O."""
        with self._lock:
            return self._standalone_status.state if self._run is None else self._run.state

    @property
    def exception(self):
        return self._exception

    def bind_run(self, run):
        """Transfer native state ownership to the Run before it can be used."""
        with self._lock:
            if self._run is not None or self.observing or self._settled:
                raise RuntimeError("Cannot bind an active or already bound Job")
            initial = self._standalone_status
            self._run = run
            del self._standalone_status
            if initial.state != RunState.NEW:
                self._apply_status(initial)

    def status(self):
        with self._lock:
            if self._run is None:
                return self._standalone_status
            record = self._run.record
            pending, error = self._publication
            return ExecutionStatus.from_record(
                record,
                output_pending=record.state.is_terminal and (
                    record.file_state in (RunFileState.NEW, RunFileState.WAITING)
                    and (pending if pending is not None else
                         record.file_state == RunFileState.WAITING and error is None)
                ),
                file_error=error,
            )

    def _record_before_observation(self):
        return None if self._run is None else self._run.record

    def refresh_status(self):
        with self._lock:
            before = self.status()
            record = self._record_before_observation()
            if before.state.is_terminal and before.return_code is not None and not before.output_pending:
                return before
        observed = _run_sync(self.execution.status())
        with self._lock:
            if observed is not None and (
                observed.state.is_terminal or observed.file_error is not None or self.status() == before
            ):
                self._apply_status(observed, before=record)
            return self.status()

    def _apply_status(self, status, *, before=None):
        with self._lock:
            current = self.status()
            if self._run is not None:
                # The record transition is the only merge of native facts.
                # Publication belongs to this observer, not to the native exit.
                committed = self._run._record_native(status, before=before, backend_id=self.backend_id)
                if not current.state.is_terminal or current.output_pending:
                    if status.state.is_terminal or status.file_error is not None:
                        self._publication = (status.output_pending, status.file_error)
                    elif ExecutionStatus.from_record(committed) == status:
                        self._publication = (None, None)
                return
            if current.state.is_terminal:
                # A publication reply can settle output without relabeling
                # a confirmed execution outcome.
                if current.output_pending and (
                    (status.state.is_terminal and not status.output_pending)
                    or (status.state == RunState.UNKNOWN and status.file_error is not None)
                ):
                    current = replace(current, output_pending=False, file_error=status.file_error)
                state, code = merge_terminal_outcome(
                    current.state, current.return_code, status.state, status.return_code,
                )
                if (state, code) == (current.state, current.return_code):
                    status = current
                elif state != status.state:
                    status = replace(current, return_code=code)
                else:
                    status = replace(status, output_pending=current.output_pending, file_error=current.file_error)
            self._standalone_status = status

    def _observation_lost(self, message, *, before=None):
        with self._lock:
            if not self.state.is_terminal:
                self._apply_status(replace(self.status(), state=RunState.UNKNOWN,
                                           failure_phase=None, message=message), before=before)

    def add_output_listener(self, callback):
        self._output_observers.add(callback)
        self._schedule(self._update_output_subscription)

    def remove_output_listener(self, callback):
        """Unsubscribe without stopping observation of the calculation."""
        self._output_observers.remove(callback)
        self._schedule(self._update_output_subscription)

    def _update_output_subscription(self):
        if self._output_requested is not None:
            self._output_requested.set(
                not self._observation_stopped.is_set() and self._output_observers.has_listeners,
            )

    def configure_detached(self, detached):
        if type(detached) is not bool:
            raise TypeError("detached must be bool")
        if self.state != RunState.NEW:
            raise RuntimeError("Cannot change execution policy after submission")
        self.execution.configure_detached(detached)

    def configure_observation(self, *, stream_offsets, stream_paths):
        if self.observing or self._settled:
            raise RuntimeError("Cannot reconfigure a running or settled observer")
        self.execution.configure_observation(stream_offsets=stream_offsets, stream_paths=stream_paths)

    def configure_submission(self, request, **observation):
        if self.state != RunState.NEW or self._request is not None or self.backend_id is not None:
            raise RuntimeError("Job submission is already configured")
        self.configure_observation(**observation)
        self._request = request

    def _observed_output(self, data, kind):
        if not self._observation_stopped.is_set():
            try:
                self._output_observers.emit_bytes(data, kind)
            finally:
                # A failed last callback is removed by OutputObservers.
                self._update_output_subscription()

    def submit(self):
        """Submit independently, without observing the accepted calculation."""
        return _run_sync(self.submit_async())

    async def submit_async(self, *, on_submitted=None):
        if not self.execution.can_stop_observation:
            from kkrunner.backends.contracts import UnsupportedCapability
            raise UnsupportedCapability("This execution requires run() or run_async()")
        await self._execute(on_submitted=on_submitted, submit_only=True)
        return self.status()

    async def _monitor(self, on_submitted=None, *, submit_only=False):
        with self._lock:
            # Standalone submission does not subscribe, even if listeners
            # have been registered for a later explicit wait().
            self._output_requested = None if submit_only else OutputSubscription(
                not self._observation_stopped.is_set() and self._output_observers.has_listeners,
            )
        before = self._record_before_observation()
        try:
            if self._request is not None:
                request, self._request = self._request, None
                try:
                    status = await self.execution.submit(
                        request, self._observed_output, output_requested=self._output_requested,
                        submit_only=submit_only,
                    )
                except SubmissionNotStarted as exc:
                    self._apply_status(exc.status or ExecutionStatus(
                        RunState.FAILED, failure_phase=FailurePhase.SUBMISSION, message=str(exc),
                    ))
                    raise
                except BaseException as exc:
                    self._observation_lost(str(exc), before=before)
                    raise
                self._apply_status(status, before=before)
                if on_submitted is not None:
                    await on_submitted()
            before = self._record_before_observation()
            # A cancellation queued during submission must survive a request
            # to detach observation before the observer is created.
            self._ensure_cancel_task(starting=True)
            if submit_only:
                return
            with self._lock:
                detached = self._observation_stopped.is_set() and self.execution.can_stop_observation
                if not detached:
                    self._observer = asyncio.create_task(self.execution.observe(
                        self._observed_output, output_requested=self._output_requested,
                    ))
            if detached:
                self._observation_lost("Observation detached", before=before)
                return
            self._ensure_cancel_task()
            try:
                status = await self._observer
            except asyncio.CancelledError as exc:
                if not self._observation_stopped.is_set():
                    self._observation_lost(str(exc), before=before)
                    raise
                self._observation_lost("Observation detached", before=before)
                return
            except Exception as exc:
                self._output_error = self._output_error or exc
                if not self.state.is_terminal or self.status().output_pending:
                    queried = self._record_before_observation()
                    try:
                        status = await self.execution.status()
                    except Exception:
                        status = None
                    if status is not None and (status.state.is_terminal or status.file_error is not None):
                        self._apply_status(status, before=queried)
                if not self.state.is_terminal:
                    self._observation_lost(str(exc), before=before)
                return
            except BaseException as exc:
                self._observation_lost(str(exc), before=before)
                raise
            self._output_error = self._output_error or self.execution.output_error
            if not status.state.is_terminal and not self.state.is_terminal:
                status = replace(status, state=RunState.UNKNOWN, failure_phase=None,
                                 message=status.message or "Observation ended without terminal backend status")
            self._apply_status(status, before=before)
        finally:
            with self._lock:
                self._observer = None
                self._output_requested = None
                cancel_task = self._cancel_task
            try:
                if cancel_task is not None:
                    # An idle cancellation may already have been dispatched
                    # when this caller starts observing the same execution.
                    # wrap_future also accepts an existing asyncio Task unchanged.
                    await asyncio.gather(asyncio.wrap_future(cancel_task), return_exceptions=True)
                try:
                    await self.execution.close()
                except BaseException as exc:
                    self._output_error = self._output_error or exc
            finally:
                with self._lock:
                    if self._cancel_task is cancel_task and isinstance(cancel_task, asyncio.Task):
                        self._cancel_task = None

    async def _execute(self, *, on_submitted=None, submit_only=False):
        with self._lock:
            if not submit_only and self._settled:
                return self._result()
            if self._loop is not None:
                raise RuntimeError("Job already has an active caller")
            if submit_only or self.backend_id is None:
                if self.state == RunState.CANCELLED:
                    raise SubmissionNotStarted("Job was cancelled before submission")
                expected = RunState.NEW if self._run is None else RunState.SUBMITTING
                if self.state != expected or self._request is None or self.backend_id is not None:
                    raise RuntimeError("Job is not prepared for submission")
                if self._run is None:
                    self._apply_status(ExecutionStatus(RunState.SUBMITTING))
            self._loop = asyncio.get_running_loop()
        try:
            await self._monitor(on_submitted, submit_only=submit_only)
        except BaseException as exc:
            self._exception = exc
        finally:
            if not submit_only or self._exception is not None:
                try:
                    if not self._observation_stopped.is_set():
                        self._output_observers.finish_bytes()
                except BaseException as exc:
                    self._output_error = self._output_error or exc
                self._settled = True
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
        return self._result()

    def _result(self):
        if self._exception is not None:
            raise self._exception
        return self.status()

    def _ensure_cancel_task(self, *, starting=False):
        with self._lock:
            future = self._cancel_future
            if (future is None or future.done() or self._cancel_task is not None
                    or self.backend_id is None or (not starting and self._observer is None)):
                return
            if not self.state.is_terminal:
                task = asyncio.create_task(self.execution.cancel())
                self._cancel_task = task
                task.add_done_callback(lambda task: self._cancel_completed(task, future))
                return
        future.set_result(None)

    def _cancel_completed(self, task, future):
        # Resolve the particular request, not whichever request is current
        # when this callback runs. A caller may immediately submit another.
        try:
            result = task.result()
            self._confirm_cancellation(result)
        except BaseException as exc:
            future.set_exception(exc)
        else:
            future.set_result(result)

    def _confirm_cancellation(self, status):
        # A cancel request can discover that execution has already ended.
        # Acceptance of the request alone is not proof of termination.
        if status is not None and (status.state.is_terminal or status.file_error is not None):
            self._apply_status(status)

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
            if self.state == RunState.NEW:
                try:
                    self._apply_status(replace(self.status(), state=RunState.CANCELLED))
                except BaseException as exc:
                    future.set_exception(exc)
                else:
                    future.set_result(None)
                return future
            if self._loop is not None:
                self._schedule(self._ensure_cancel_task)
                return future
            if self.backend_id is None:
                # The Run has committed SUBMITTING but its caller may not have
                # entered the native loop yet. Dispatch once identity is known.
                if self._run is not None and self.state == RunState.SUBMITTING and self._request is not None:
                    return future
                future.set_exception(RuntimeError("No execution reference available for cancellation"))
                return future
            self._cancel_task = future  # dispatched outside the observation loop

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            try:
                status = _run_sync(self.execution.cancel())
                self._confirm_cancellation(status)
                future.set_result(status)
            except BaseException as exc:
                future.set_exception(exc)
        else:
            task = loop.create_task(self.execution.cancel())
            task.add_done_callback(lambda task: self._cancel_completed(task, future))
        return future

    async def cancel_async(self):
        return await asyncio.wrap_future(self.cancel())

    def _schedule(self, action):
        loop = self._loop
        if loop is not None:
            try:
                loop.call_soon_threadsafe(action)
            except RuntimeError:
                pass  # Observation has already closed its loop.

    def stop_observation(self):
        """Stop listeners; interrupt observation only if the execution survives."""
        with self._lock:
            if self._observation_stopped.is_set():
                return
            self._observation_stopped.set()
            observer = self._observer
        self._schedule(self._update_output_subscription)
        if observer is not None and self.execution.can_stop_observation:
            self._schedule(observer.cancel)

    def wait(self):
        """Explicitly observe an accepted execution in the caller's thread."""
        if self._settled:
            return self._result()
        return _run_sync(self.wait_async())

    async def wait_async(self):
        if self._settled:
            return self._result()
        if self.state == RunState.CANCELLED and self.backend_id is None:
            return self.status()
        if self.backend_id is None:
            raise RuntimeError("Job has not been submitted")
        return await self._execute()

    def run(self):
        return _run_sync(self.run_async())

    async def run_async(self, *, on_submitted=None):
        """Drive native submission and observation in the caller's event loop."""
        if self._settled:
            return self._result()
        return await self._execute(on_submitted=on_submitted)
