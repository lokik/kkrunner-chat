"""Shared client-side operations on saved native executions."""

from __future__ import annotations

from subprocess import SubprocessError

from kkrunner.backends.contracts import (
    UnsupportedCapability, decode_job_status, decode_status_batch,
)
from kkrunner.backends.support.messages import status_query_error
from kkrunner.targets.contracts import Operation
from kkrunner.support.client_loop import run_on_client_loop_sync
from kkrunner.execution import ExecutionStatus, RunState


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
            statuses = decode_status_batch(unique, replies)
    except UnsupportedCapability as exc:
        status = ExecutionStatus(RunState.UNKNOWN, message=str(exc) or "No independent status query")
        return (status,) * len(executions)
    except (OSError, SubprocessError) as exc:
        return (ExecutionStatus(RunState.UNKNOWN, message=status_query_error(exc)),) * len(executions)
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
    from kkrunner.remote.stream import StreamDisconnected

    try:
        return await execution.target.follow(operation, execution.backend_id, on_output,
                                             subscription=subscription, **options)
    except StreamDisconnected as loss:
        return await recover_producer(execution, on_output, subscription, loss, options)


async def recover_producer(execution, on_output, subscription, loss, options):
    """Recover a disconnected observation once, at the receiver's committed cursors."""
    options = dict(options, **{f"std{kind}_offset": offset for kind, offset in loss.offsets.items()})
    if loss.output_error is not None:
        subscription = None
        options["output"] = False
    facts = await execution.target.follow(
        Operation.for_backend(execution.backend.implementation, "follow"),
        execution.backend_id, on_output, subscription=subscription, recover=True, **options,
    )
    return dict(facts, output_error=loss.output_error) if loss.output_error is not None else facts
