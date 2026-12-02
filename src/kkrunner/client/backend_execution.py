"""Shared client-side operations on saved native executions."""

from __future__ import annotations

from subprocess import SubprocessError

from kkrunner.backends.contracts import (
    ObservationUnavailable, UnsupportedCapability, decode_job_status, decode_status_batch,
)
from kkrunner.backends.support.messages import status_query_error, status_reply
from kkrunner.targets.contracts import Operation
from kkrunner.support.client_loop import run_on_client_loop_sync
from kkrunner.execution import ExecutionStatus, FailurePhase, RunState
from kkrunner.client.output import output_receiver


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


async def replay_output(target, on_output, *, subscription, follow_options, required=False):
    """Use the same named reader after native completion or observation loss."""
    from kkrunner.support.growing_file_tail import observe_named_files

    return await target.follow(
        Operation.standalone(observe_named_files), {}, output_receiver(on_output, follow_options),
        subscription=subscription, required=required, **follow_options,
    )


async def follow_native(execution, on_output, *, subscription, follow_options):
    """Return decoded native status and independent delivery facts."""
    backend, target = execution.backend.implementation, execution.target
    receive = output_receiver(on_output, follow_options)
    if backend.name == "slurm":
        from kkrunner.client.slurm import follow_slurm
        return await follow_slurm(target, execution.backend_id, receive,
                                  subscription=subscription, **follow_options)
    facts = await target.follow(Operation.for_backend(backend, "follow"), execution.backend_id,
                                receive, subscription=subscription, **follow_options)
    return decode_job_status(facts), {key: facts[key] for key in ("output_drained", "output_error") if key in facts}


def observation_delivery(status, options, facts=None, *, lost=False):
    """Decide the remaining output delivery from confirmed native facts."""
    facts = facts or {}
    if facts.get("output_error") is not None:
        return OSError(facts["output_error"]), False
    if not status.state.is_terminal or status.output_pending or facts.get("output_drained") is True:
        return None, False
    if status.failure_phase in (FailurePhase.LAUNCH, FailurePhase.SUBMISSION):
        if lost and any(options[key] not in (0, None) for key in ("stdout_offset", "stderr_offset")):
            return OSError("Offset is beyond the spool of a calculation that never started"), False
        return None, False
    named = bool(options["stdout_path"] or options["stderr_path"])
    if lost:
        if any(options[f"std{kind}_path"] is None and options[f"std{kind}_offset"] is not None
               for kind in ("out", "err")):
            return OSError("Live-only output cannot be recovered after observation was lost"), named
        if not named:
            return OSError("Output was live-only and cannot be reattached"), False
    return None, named


def recovered_observation(execution, failure, status, options, *, output):
    """Use a caller-owned status query, never query again on the client loop."""
    if (execution.backend.name != "kkrunner" or not isinstance(failure, ObservationUnavailable)
            or not status.state.is_terminal or status.output_pending):
        return None
    return observation_delivery(status, options, lost=True) if output else (None, False)


def follow_saved_execution(execution, on_output, *, follow_options):
    """Read-only observation of a saved execution; never publish history."""
    try:
        status, delivery = run_on_client_loop_sync(follow_native, execution, on_output,
                                                   subscription=None, follow_options=follow_options)
    except ObservationUnavailable as loss:
        if execution.backend.name != "kkrunner":
            raise
        status, = status_executions(execution)
        recovered = recovered_observation(execution, loss, status, follow_options, output=True)
        if recovered is None:
            raise
        error, replay = recovered
        delivery = {}
        if replay:
            try:
                delivery = run_on_client_loop_sync(
                    replay_output, execution.target, on_output, subscription=None,
                    follow_options=follow_options, required=True,
                )
            except Exception as exc:
                delivery["output_error"] = str(exc) or type(exc).__name__
        if error is not None:
            delivery.setdefault("output_error", str(error))
    return dict(status_reply(status.state, status.return_code, failure_phase=status.failure_phase,
                             error=status.message, output_pending=status.output_pending, file_error=status.file_error),
                **delivery)
