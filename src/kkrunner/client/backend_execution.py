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


def _unavailable_status_reply(exc):
    return status_reply(RunState.UNKNOWN, error=f"Cannot query execution status: {exc}")


def _validate_status_replies(identities, replies):
    if not isinstance(replies, (list, tuple)) or len(replies) != len(identities):
        raise ValueError("Backend status batch cardinality mismatch")
    return replies


def status_executions(*executions):
    """Query distinct identities on one target/backend and return typed facts in input order."""
    if not executions:
        return ()
    first = executions[0]
    if not first.available:
        raise ValueError("Unsupported backend or transport; only local history is available")
    identities = []
    for execution in executions:
        if execution.target != first.target or execution.backend.name != first.backend.name:
            raise ValueError("Status batch contains a different transport or backend")
        if not execution.backend_id:
            raise ValueError("Run lacks a backend identity")
        identities.append(execution.backend_id)
    unique = list(dict.fromkeys(identities))
    backend, target = first.backend.implementation, first.target
    try:
        if backend.name == "slurm":
            from kkrunner.client.slurm import status_slurm
            statuses = run_on_client_loop_sync(status_slurm, target, unique)
        else:
            replies = target.call(Operation.for_backend(backend, "status"), unique)
            statuses = map(decode_job_status, _validate_status_replies(unique, replies))
    except UnsupportedCapability as exc:
        status = ExecutionStatus(RunState.UNKNOWN, message=str(exc) or "No independent status query")
        return (status,) * len(executions)
    except (OSError, SubprocessError) as exc:
        return (decode_job_status(_unavailable_status_reply(exc)),) * len(executions)
    observed = dict(zip(unique, statuses))
    return tuple(observed[identity] for identity in identities)


def acknowledge_native(execution, operation):
    """Acknowledge an existing receipt only through a supported native operation."""
    identity = execution.submission_key if operation == "acknowledge_submission" else execution.backend_id
    if identity is None or not execution.available:
        return False
    backend = execution.backend.implementation
    if not hasattr(backend, operation):
        return False
    return execution.target.call(Operation.for_backend(backend, operation), identity)


def recover_submission(execution, *, submitted_at=None):
    """Recover a submission receipt without constructing a client or resubmitting."""
    if not execution.available:
        raise ValueError("Unsupported backend or transport; only local history is available")
    backend = execution.backend.implementation
    if not hasattr(backend, "recover"):
        raise UnsupportedCapability("The selected backend has no submission recovery")
    if execution.submission_key is None:
        raise UnsupportedCapability("No saved submission key")
    try:
        state = execution.target.call(
            Operation.for_backend(backend, "recover"),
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


def cancel_native(execution):
    """Request native cancellation using the saved execution configuration."""
    if not execution.available:
        raise ValueError("Unsupported backend or transport; only local history is available")
    if execution.backend_id is None:
        raise UnsupportedCapability("No independent cancellation is available for this execution")
    operation = Operation.for_backend(execution.backend.implementation, "cancel")
    try:
        facts = execution.target.call(operation, execution.backend_id)
    except NotImplementedError as exc:
        raise UnsupportedCapability(f"This backend cannot cancel this run: {exc}") from exc
    return decode_job_status(facts)


async def follow_native(execution, on_output, *, subscription, **options):
    """Observe saved execution metadata; Slurm completion is shared on the client."""
    backend = execution.backend.implementation
    if backend.name == "slurm":
        from kkrunner.client.slurm import follow_slurm
        return await follow_slurm(execution.target, execution.backend_id, on_output,
                                  subscription=subscription, **options)
    operation = Operation.for_backend(backend, "follow")
    return await execution.target.follow(operation, execution.backend_id, on_output,
                                         subscription=subscription, **options)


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
        on_output(data, kind)
        if offset is not None:
            follow_options[key] = offset + len(data)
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
