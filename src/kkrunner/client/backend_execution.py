"""Bind native backend operations to a transport for one client execution.

Run uses this single interface. Session-bound execution retains a live call;
managed execution receives an opaque reference and may observe its initial
submission through a live call. The binding does not own Run persistence
or file synchronization.
"""

from __future__ import annotations

import asyncio
import warnings
from subprocess import SubprocessError

from kkrunner.backends.contracts import (
    ObservationUnavailable,
    SubmissionNotStarted, UnsupportedCapability, decode_job_status,
)
from kkrunner.backends.support.messages import status_reply
from kkrunner.targets.contracts import Operation
from kkrunner.support.client_loop import run_on_client_loop_sync, wait_on_client_loop
from kkrunner.execution import ExecutionStatus, FailurePhase, MpiNotFoundWarning, RunState


def _unavailable_status_replies(identities, exc):
    reply = status_reply(RunState.UNKNOWN, error=f"Cannot query execution status: {exc}")
    return [reply] * len(identities)


def _validate_status_replies(identities, replies):
    if not isinstance(replies, (list, tuple)) or len(replies) != len(identities):
        raise ValueError("Backend status batch cardinality mismatch")
    return replies


def query_native_status(backend, target, identities):
    """Return decoded native facts, using shared polling for Slurm."""
    if not identities:
        return []
    if backend.name == "slurm":
        from kkrunner.client.slurm import status_slurm
        return run_on_client_loop_sync(status_slurm, target, identities)
    try:
        replies = target.call(Operation.for_backend(backend, "status"), identities)
    except (OSError, SubprocessError) as exc:
        replies = _unavailable_status_replies(identities, exc)
    return [decode_job_status(reply) for reply in _validate_status_replies(identities, replies)]


def status_executions(*executions):
    """Query distinct identities in one configuration and return typed facts in input order."""
    if not executions:
        return ()
    first = executions[0]
    if not first.available:
        raise ValueError("Unsupported backend or transport; only local history is available")
    for execution in executions:
        if execution.target != first.target or execution.backend != first.backend:
            raise ValueError("Status batch requires one transport and backend")
        if not execution.backend_id:
            raise ValueError("Run lacks a backend identity")
    identities = [execution.backend_id for execution in executions]
    unique = list(dict.fromkeys(identities))
    observed = dict(zip(unique, query_native_status(first.backend.implementation, first.target, unique)))
    return tuple(observed[identity] for identity in identities)


def receipt_identity(execution, operation):
    """Return the saved identity for a supported acknowledgement operation."""
    backend = execution.backend
    if not backend.available or not hasattr(backend.implementation, operation):
        return None
    return execution.submission_key if operation == "acknowledge_submission" else execution.backend_id


def acknowledge_native(execution, operation):
    identity = receipt_identity(execution, operation)
    if identity is None or not execution.target.available:
        return False
    return execution.target.call(Operation.for_backend(execution.backend.implementation, operation), identity)


def recover_submission(execution, *, submitted_at=None):
    """Recover a submission receipt without constructing a client or resubmitting."""
    if not execution.available:
        raise ValueError("Unsupported backend or transport; only local history is available")
    require_submission_recovery(execution.backend, execution.submission_key)
    try:
        state = execution.target.call(
            Operation.for_backend(execution.backend.implementation, "recover"),
            execution.submission_key, dict(execution.backend.options),
            submitted_at=submitted_at,
        )
    except NotImplementedError as exc:
        raise UnsupportedCapability(str(exc)) from exc
    if state is None:
        return None
    remote_id = state.get("remote_id")
    if not isinstance(remote_id, str) or not remote_id:
        raise RuntimeError("Recovered submission has no valid remote_id")
    return state


def require_submission_recovery(backend, submission_key):
    """Check recovery prerequisites without constructing a client or contacting a target."""
    if not hasattr(backend.implementation, "recover"):
        raise UnsupportedCapability("The selected backend has no submission recovery")
    if submission_key is None:
        raise UnsupportedCapability("No saved submission key")


def cancel_native(backend, target, backend_id):
    """Request native cancellation through the synchronous transport."""
    if backend_id is None:
        raise UnsupportedCapability("No independent cancellation is available for this execution")
    operation = Operation.for_backend(backend.implementation, "cancel")
    try:
        facts = target.call(operation, backend_id)
    except NotImplementedError as exc:
        raise UnsupportedCapability(f"This backend cannot cancel this run: {exc}") from exc
    return decode_job_status(facts)


async def follow_native(backend, target, backend_id, on_output, *, subscription=None, **options):
    """Observe one backend; Slurm completion is shared on the client."""
    if backend.name == "slurm":
        from kkrunner.client.slurm import follow_slurm
        return await follow_slurm(target, backend_id, on_output,
                                  subscription=subscription, **options)
    operation = Operation.for_backend(backend, "follow")
    if subscription is not None:
        options["subscription"] = subscription
    return await target.follow(operation, backend_id, on_output, **options)


class ExecutionBinding:
    """One client owner of an optional live backend invocation."""

    def __init__(self, backend, transport):
        self.backend = backend
        self.target = transport
        self._call = None
        self._observer = None

    def submit(self, request, on_output, *, detached, follow_options, output_requested=None, submit_only=False, local_io=None):
        """Submit on the caller; return accepted identity, status and any deferred interruption."""
        request = {
            "submission_key": None, **request,
            "backend_options": dict(self.backend.options), "detached": detached,
        }
        direct = self.backend.name == "direct"
        method = ("stream" if direct else "submit_and_follow"
                  if self.backend.name == "kkrunner" and not submit_only else "submit")
        if direct:
            try:
                if any(follow_options[key] not in (None, 0)
                       for key in ("stdout_offset", "stderr_offset")):
                    raise ValueError("Session-bound execution requires empty output streams")
                local_io = local_io(detached) if local_io is not None else None
            except Exception as exc:
                status = ExecutionStatus(RunState.FAILED, failure_phase=FailurePhase.LAUNCH, message=str(exc))
                raise SubmissionNotStarted(str(exc), status=status) from exc
        operation = Operation.for_backend(self.backend.implementation, method)
        interrupted = None
        if method != "submit":
            async def open_submission():
                # Read subscription on the loop at the actual invocation boundary.
                output = not submit_only and (output_requested is None or output_requested.enabled)
                self._call = await self.target.open_call(
                    operation,
                    request, self._output_receiver(on_output, follow_options),
                    observe_only=not direct, output=output, local_io=local_io if direct else None,
                )
                return await self._call.submission()

            facts, error, interrupted = wait_on_client_loop(open_submission)
            if error is not None:
                if interrupted is not None and not isinstance(error, (SubmissionNotStarted, ObservationUnavailable)):
                    raise interrupted from error
                raise error
        else:
            facts = self.target.call(operation, request)
        # An identity confirms acceptance even if execution has already failed.
        # Without it, only an explicit pre-execution failure proves rejection.
        token = facts.get("remote_id")
        try:
            status = decode_job_status(facts)
        except (TypeError, ValueError) as exc:
            if token:
                raise ObservationUnavailable(str(exc), backend_id=str(token)) from exc
            raise
        if token:
            if facts.get("mpi_warning") is not None:
                try:
                    warnings.warn(facts["mpi_warning"], MpiNotFoundWarning, stacklevel=2)
                except Exception as exc:
                    raise ObservationUnavailable(str(exc), backend_id=str(token)) from exc
            return str(token), status, interrupted
        if status.state == RunState.FAILED and status.failure_phase in (
            FailurePhase.LAUNCH, FailurePhase.SUBMISSION,
        ):
            raise SubmissionNotStarted(status.message or "Backend rejected submission", status=status)
        raise ObservationUnavailable("Backend returned no execution identity")

    @staticmethod
    def _output_receiver(on_output, follow_options):
        def receive(data, kind):
            key = f"std{kind}_offset"
            offset = follow_options[key]
            if offset is not None:
                follow_options[key] = offset + len(data)
            on_output(data, kind)
        return receive

    def observe(self, backend_id, on_output, *, detached, follow_options,
                output_requested=None, stop_requested=None):
        """Observe on the shared loop and retain its reply, error and interruption."""
        if stop_requested is not None and stop_requested():
            return None, None, None
        return wait_on_client_loop(
            self._observe_live, backend_id, on_output, detached=detached,
            follow_options=follow_options, output_requested=output_requested,
            stop_requested=stop_requested,
        )

    async def _observe_live(self, backend_id, on_output, *, stop_requested, **options):
        self._observer = asyncio.current_task()
        try:
            # Register before testing the stop flag so a concurrent stop
            # either prevents observation or interrupts the registered task.
            if stop_requested is not None and stop_requested():
                return None
            return await self._observe(backend_id, on_output, **options)
        finally:
            self._observer = None

    def stop_observation(self):
        """Interrupt an existing follower without starting an event loop."""
        observer = self._observer
        if observer is not None:
            observer.get_loop().call_soon_threadsafe(observer.cancel)

    async def _observe(self, backend_id, on_output, *, detached, follow_options, output_requested=None):
        """Return native facts and a separate, operation-local delivery error."""
        if self._call is None:
            facts = await follow_native(
                self.backend.implementation, self.target, backend_id,
                self._output_receiver(on_output, follow_options), **follow_options,
                subscription=output_requested,
            )
        else:
            facts = await self._call.wait(output_requested)
        status = decode_job_status(facts)
        if facts.get("output_error") is not None:
            return status, OSError(facts["output_error"])
        # A subscription can cross the terminal frame, including a fast
        # submission that completes before the live follower starts. Replay
        # named streams only when their delivery has not been confirmed.
        # Attached native pipes are live-only even when a file sink is present.
        if (output_requested is not None and output_requested.enabled
                and not (self._call is not None and not detached and not self._call.observe_only)
                and status.state.is_terminal
                and facts.get("output_drained") is not True
                and status.failure_phase not in (FailurePhase.LAUNCH, FailurePhase.SUBMISSION)):
            if follow_options["stdout_path"] or follow_options["stderr_path"]:
                from kkrunner.support.growing_file_tail import controlled_named_files
                try:
                    replay = await self.target.follow(
                        Operation.standalone(controlled_named_files), facts, self._output_receiver(on_output, follow_options),
                        **follow_options, subscription=output_requested,
                    )
                except Exception as exc:
                    return status, exc
                if replay.get("output_error") is not None:
                    return status, OSError(replay["output_error"])
        return status, None

    def close(self):
        """Close an owned invocation, preserving native error and caller interruption."""
        call = self._call
        if call is None:
            return None, None
        _, error, interrupted = wait_on_client_loop(
            call.close, cancel_on_interrupt=False,
        )
        self._call = None
        return error, interrupted

    def cancel(self, backend_id, *, detached):
        """Return native status, native error and any deferred caller interruption.

        Only the process-owning live call requires the client loop. An
        independent request uses the ordinary synchronous transport.
        """
        call = self._call
        if call is None or call.observe_only:
            return cancel_native(self.backend, self.target, backend_id), None, None
        return wait_on_client_loop(
            self._cancel_live, call, detached=detached, cancel_on_interrupt=False,
        )

    @staticmethod
    async def _cancel_live(call, *, detached):
        if not detached:
            return await call.cancel()
        # A detached caller may close this invocation immediately after
        # cancellation returns. Keep it alive until the process-owning
        # operation has handled the request and produced its native outcome.
        # This also works when independent PID-based cancellation is unavailable.
        try:
            await call.cancel()
        except (ConnectionError, OSError):
            # The process may already have completed. Read its reply rather
            # than reporting a failed write as a failed cancellation.
            pass
        return decode_job_status(await call.wait())
