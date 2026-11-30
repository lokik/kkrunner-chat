"""Generic client handle for a backend execution.

Job owns active native operations and listeners; Run owns client completion.
Its backend binding
owns execution semantics; the transport owns invocation resources. No process
identity, return-code interpretation or backend-mode selection lives here.
"""

from __future__ import annotations

import asyncio
import codecs
import warnings
from concurrent.futures import Future
from dataclasses import replace
from threading import Event, Lock

from kkrunner.backends.contracts import ObservationUnavailable, SubmissionNotStarted
from kkrunner.client.backend_execution import DirectExecution, ManagedExecution
from kkrunner.client.contracts import OutputSubscription
from kkrunner.execution import ExecutionStatus, FailurePhase, RunState
from kkrunner.support.async_utils import run_coro_sync as _run_sync


class OutputObserverWarning(RuntimeWarning):
    """An output observer failed while the calculation itself keeps running."""


class OutputObservers:
    """Deliver raw output without allowing observers to affect execution."""

    def __init__(self, listener=None, *, on_subscription_change=None):
        # Immutable registration snapshot; only subscription changes copy it.
        self._listeners = () if listener is None else (listener,)
        self._lock = Lock()
        self._decoders = {}
        self._on_subscription_change = on_subscription_change

    @property
    def has_listeners(self):
        with self._lock:
            return bool(self._listeners)

    def add(self, callback):
        with self._lock:
            first = not self._listeners
            self._listeners += (callback,)
        if first and self._on_subscription_change is not None:
            self._on_subscription_change()

    def remove(self, callback):
        """Remove a registration, if it is still present."""
        with self._lock:
            try:
                index = self._listeners.index(callback)
            except ValueError:
                return
            self._listeners = self._listeners[:index] + self._listeners[index + 1:]
            if self._listeners:
                return
            self._decoders.clear()
        if self._on_subscription_change is not None:
            self._on_subscription_change()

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
            listeners = self._listeners
        if text:
            self._emit(text, kind, listeners)

    def finish_bytes(self):
        """Flush incomplete UTF-8 sequences once at the end of observation."""
        with self._lock:
            pending = [(kind, decoder.decode(b"", final=True)) for kind, decoder in self._decoders.items()]
            self._decoders.clear()
        for kind, text in pending:
            if text:
                # A callback may change the registrations between streams.
                with self._lock:
                    listeners = self._listeners
                self._emit(text, kind, listeners)

    def _emit(self, text, kind, listeners):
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
    """Native operations of one owning Run, never an independent lifecycle."""

    def __init__(self, run, execution: DirectExecution | ManagedExecution, *, output_listener=None):
        self.execution = execution
        self._run = run
        self._lock = run._lock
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

    @property
    def backend_id(self):
        return self._run.backend_id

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
            return self._run.state

    def status(self):
        with self._lock:
            return self._run.record.observed_status()

    @property
    def has_output_listeners(self):
        return self._output_observers.has_listeners and not self._observation_stopped.is_set()

    def refresh_status(self):
        with self._lock:
            record = self._run.record
            before = record.observed_status()
            if before.state.is_terminal and before.return_code is not None and not before.output_pending:
                return before
        observed = _run_sync(self.execution.status(record.execution.backend_id))
        with self._lock:
            if observed is not None:
                self._run._record_native(observed, before=record)
            return self._run.record.observed_status()

    def _observation_lost(self, message, *, before=None, backend_id=None):
        with self._lock:
            record = self._run.record
            if not record.state.is_terminal:
                # A lost submission reply without an identity remains recoverable.
                state = (RunState.SUBMITTING
                         if record.state == RunState.SUBMITTING and record.execution.backend_id is None and backend_id is None
                         else RunState.UNKNOWN)
                self._run._record_native(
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
            self._output_requested.set(self.has_output_listeners)

    def configure_observation(self, *, stream_offsets, stream_paths):
        if self.observing:
            raise RuntimeError("Cannot reconfigure a running observer")
        self.execution.configure_observation(stream_offsets=stream_offsets, stream_paths=stream_paths)

    def _observed_output(self, data, kind):
        if not self._observation_stopped.is_set():
            self._output_observers.emit_bytes(data, kind)

    async def _monitor(self, request, on_submitted=None, *, submit_only=False, local_io=None):
        with self._lock:
            # Standalone submission does not subscribe, even if listeners
            # have been registered for a later explicit wait().
            self._output_requested = None if submit_only else OutputSubscription(self.has_output_listeners)
        before = self._run.record
        try:
            if request is not None:
                try:
                    identity, status = await self.execution.submit(
                        dict(request, submission_key=before.execution.submission_key),
                        self._observed_output, output_requested=self._output_requested,
                        submit_only=submit_only, local_io=local_io,
                    )
                except SubmissionNotStarted as exc:
                    self._run._record_native(exc.status or ExecutionStatus(
                        RunState.FAILED, failure_phase=FailurePhase.SUBMISSION, message=str(exc),
                    ))
                    raise
                except ObservationUnavailable as exc:
                    self._observation_lost(str(exc), before=before, backend_id=exc.backend_id)
                    raise
                except BaseException as exc:
                    self._observation_lost(str(exc), before=before)
                    raise
                self._run._record_native(status, before=before, backend_id=identity)
                if on_submitted is not None:
                    await on_submitted()
            before = self._run.record
            with self._lock:
                # Dispatch queued cancellation and register the observer atomically.
                # A detached or submit-only call still dispatches queued requests.
                self._ensure_cancel_task(starting=True)
                if submit_only:
                    return
                detached = self._observation_stopped.is_set() and self.execution.can_stop_observation
                if not detached:
                    self._observer = asyncio.create_task(self.execution.observe(
                        self.backend_id, self._observed_output, output_requested=self._output_requested,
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
                queried = self._run.record
                observed = queried.observed_status()
                if not observed.state.is_terminal or observed.output_pending:
                    try:
                        status = await self.execution.status(queried.execution.backend_id)
                    except Exception:
                        status = None
                    if status is not None and (status.state.is_terminal or status.file_error is not None):
                        self._run._record_native(status, before=queried)
                self._observation_lost(str(exc), before=before)
                return
            except BaseException as exc:
                self._observation_lost(str(exc), before=before)
                raise
            self._output_error = self._output_error or output_error
            if not status.state.is_terminal and not self.state.is_terminal:
                status = replace(status, state=RunState.UNKNOWN, failure_phase=None,
                                 message=status.message or "Observation ended without terminal backend status")
            self._run._record_native(status, before=before)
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

    async def execute(self, *, request=None, on_submitted=None, submit_only=False, local_io=None):
        """Submit or observe, committing native facts to the owning RunRecord."""
        if submit_only and not self.execution.can_stop_observation:
            from kkrunner.backends.contracts import UnsupportedCapability
            raise UnsupportedCapability("This execution requires run() or run_async()")
        with self._lock:
            if self._loop is not None:
                raise RuntimeError("Job already has an active caller")
            if submit_only or request is not None or self.backend_id is None:
                if self.state == RunState.CANCELLED:
                    raise SubmissionNotStarted("Job was cancelled before submission")
                if (self.state != RunState.NEW or request is None
                        or self.backend_id is not None):
                    raise RuntimeError("Job is not prepared for submission")
                # Publish SUBMITTING and register its active caller atomically.
                # A cancelled or uncertain submission cannot be replayed.
                self._run._commit_submission()
            self._loop = asyncio.get_running_loop()
        completed = False
        try:
            await self._monitor(request, on_submitted, submit_only=submit_only, local_io=local_io)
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

    async def _cancel_and_publish(self, backend_id):
        before = self._run.record
        status = await self.execution.cancel(backend_id)
        self._run._record_cancellation(status, before=before)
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
                    idle = self._run._cancel_before_submission()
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
                    self._run._finish_idle_cancellation()
            except BaseException as exc:
                future.set_exception(exc)
            else:
                future.set_result(None)
            return future

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            try:
                future.set_result(_run_sync(self._cancel_and_publish(backend_id)))
            except BaseException as exc:
                future.set_exception(exc)
        else:
            task = loop.create_task(self._cancel_and_publish(backend_id))
            task.add_done_callback(lambda task: self._cancel_completed(task, future))
        return future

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
        self._output_listeners_changed()
        if observer is not None and self.execution.can_stop_observation:
            self._schedule(observer.cancel)
