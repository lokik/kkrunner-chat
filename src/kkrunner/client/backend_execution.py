"""Stateless native operations and reply interpretation."""

from __future__ import annotations

import warnings
from subprocess import SubprocessError

from kkrunner.backends.contracts import (
    ObservationUnavailable,
    SubmissionNotStarted, UnsupportedCapability, decode_job_status,
)
from kkrunner.backends.support.messages import status_reply
from kkrunner.targets.contracts import Operation
from kkrunner.support.client_loop import run_on_client_loop_sync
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
    if not isinstance(state, dict) or not isinstance(state.get("remote_id"), str) or not state["remote_id"]:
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


def prepare_native_submission(execution, request, *, detached, follow_options, submit_only, local_io):
    """Select and validate the native submission before opening transport resources."""
    request = {
        "submission_key": None, **request,
        "backend_options": dict(execution.backend.options), "detached": detached,
    }
    direct = execution.backend.name == "direct"
    method = ("stream" if direct else "submit_and_follow"
              if execution.backend.name == "kkrunner" and not submit_only else "submit")
    if direct:
        try:
            if any(follow_options[key] not in (None, 0)
                   for key in ("stdout_offset", "stderr_offset")):
                raise ValueError("Session-bound execution requires empty output streams")
            local_io = local_io(detached) if local_io is not None else None
        except Exception as exc:
            status = ExecutionStatus(RunState.FAILED, failure_phase=FailurePhase.LAUNCH, message=str(exc))
            raise SubmissionNotStarted(str(exc), status=status) from exc
    operation = Operation.for_backend(execution.backend.implementation, method)
    return operation, request, local_io if direct else None


def confirm_submission(facts):
    """Classify a native acceptance independently of the transport lifetime."""
    # An identity confirms acceptance even if execution has already failed.
    # Without it, only an explicit pre-execution failure proves rejection.
    if not isinstance(facts, dict):
        raise ObservationUnavailable("Invalid backend submission reply")
    token = facts.get("remote_id")
    if token is not None and (not isinstance(token, str) or not token):
        raise ObservationUnavailable("Backend returned an invalid execution identity")
    try:
        status = decode_job_status(facts)
    except (TypeError, ValueError) as exc:
        if token:
            raise ObservationUnavailable(str(exc), backend_id=token) from exc
        raise
    if token:
        if facts.get("mpi_warning") is not None:
            try:
                warnings.warn(facts["mpi_warning"], MpiNotFoundWarning, stacklevel=2)
            except Exception as exc:
                raise ObservationUnavailable(str(exc), backend_id=token) from exc
        return token, status
    if status.state == RunState.FAILED and status.failure_phase in (
        FailurePhase.LAUNCH, FailurePhase.SUBMISSION,
    ):
        raise SubmissionNotStarted(status.message or "Backend rejected submission", status=status)
    raise ObservationUnavailable("Backend returned no execution identity")


def output_receiver(on_output, follow_options):
    def receive(data, kind):
        key = f"std{kind}_offset"
        offset = follow_options[key]
        if offset is not None:
            follow_options[key] = offset + len(data)
        on_output(data, kind)
    return receive


async def cancel_live(call, *, detached):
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
