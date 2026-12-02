"""Shared client-side operations on saved native executions."""

from __future__ import annotations

from subprocess import SubprocessError

from kkrunner.backends.contracts import (
    ObservationUnavailable, UnsupportedCapability, decode_delivery, decode_job_status, decode_status_batch,
)
from kkrunner.backends.support.messages import status_query_error, status_reply
from kkrunner.targets.contracts import Operation
from kkrunner.support.client_loop import run_on_client_loop_sync
from kkrunner.execution import ExecutionStatus, FailurePhase, RunState
from kkrunner.client.output import output_receiver


def status_executions(*executions):
    """Yield (input index, native facts) as each target/backend batch completes."""
    batches = {}
    for index, execution in enumerate(executions):
        if not execution.backend_id:
            raise ValueError("Run lacks a backend identity")
        batches.setdefault((execution.target, execution.backend.name), {})[index] = execution.backend_id
    for batch in batches.values():
        first = executions[next(iter(batch))]
        if not first.available:
            raise ValueError("Unsupported backend or transport; only local history is available")
        identities = list(dict.fromkeys(batch.values()))
        backend, target = first.backend.implementation, first.target
        try:
            if backend.name == "slurm":
                from kkrunner.client.slurm import status_slurm
                statuses = run_on_client_loop_sync(status_slurm, target, identities)
            else:
                replies = target.call(Operation.for_backend(backend, "status"), identities)
                statuses = decode_status_batch(identities, replies)
        except UnsupportedCapability as exc:
            statuses = (ExecutionStatus(RunState.UNKNOWN, message=str(exc) or "No independent status query"),) * len(identities)
        except (OSError, SubprocessError) as exc:
            statuses = (ExecutionStatus(RunState.UNKNOWN, message=status_query_error(exc)),) * len(identities)
        observed = dict(zip(identities, statuses))
        yield from ((index, observed[identity]) for index, identity in batch.items())


def acknowledge_native(execution):
    """Acknowledge the final receipt of an identified native execution."""
    if execution.backend_id is None or not execution.available:
        return False
    backend = execution.backend.implementation
    if not hasattr(backend, "acknowledge"):
        return False
    return execution.target.call(Operation.for_backend(backend, "acknowledge"), execution.backend_id)


def recover_submission(execution, *, submitted_at=None):
    """Return recovered identity, optional typed status and deferred local failure (or None)."""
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
    if not isinstance(state, dict) or not isinstance(backend_id := state.get("remote_id"), str) or not backend_id:
        raise RuntimeError("Recovered submission has no valid remote_id")
    try:
        return backend_id, decode_job_status(facts) if (facts := state.get("status")) is not None else None, None
    except (TypeError, ValueError) as exc:
        return backend_id, ExecutionStatus(RunState.UNKNOWN, message=str(exc)), None
    except BaseException as exc:
        return backend_id, None, exc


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


async def follow_native(execution, on_output, *, subscription, follow_options, call=None):
    """Observe through the existing invocation or the saved execution identity."""
    if call is not None:
        return await call.wait(subscription)
    backend, target = execution.backend.implementation, execution.target
    receive = output_receiver(on_output, follow_options)
    if backend.name == "slurm":
        from kkrunner.client.slurm import follow_slurm
        return await follow_slurm(target, execution.backend_id, receive,
                                  subscription=subscription, **follow_options)
    return await target.follow(Operation.for_backend(backend, "follow"), execution.backend_id,
                               receive, subscription=subscription, **follow_options)


def complete_output(target, delivery, on_output, *, state, failure_phase, output_pending,
                    subscription=None, follow_options, lost=False, replay=True, wait=run_on_client_loop_sync):
    """Complete delivery in place using already known native facts."""
    if (delivery.get("output_error") is not None or delivery.get("output_drained") is True
            or not state.is_terminal or output_pending
            or subscription is not None and not subscription.enabled):
        return
    options = follow_options
    if failure_phase in (FailurePhase.LAUNCH, FailurePhase.SUBMISSION):
        if lost and any(options[key] not in (0, None) for key in ("stdout_offset", "stderr_offset")):
            delivery["output_error"] = "Offset is beyond the spool of a calculation that never started"
        return
    named = bool(options["stdout_path"] or options["stderr_path"])
    error = None
    if lost:
        if any(options[f"std{kind}_path"] is None and options[f"std{kind}_offset"] is not None
               for kind in ("out", "err")):
            error = "Live-only output cannot be recovered after observation was lost"
        elif not named:
            error = "Output was live-only and cannot be reattached"
    if named and replay:
        from kkrunner.support.growing_file_tail import observe_named_files

        try:
            observed = wait(
                target.follow, Operation.standalone(observe_named_files), True, output_receiver(on_output, options),
                subscription=subscription, required=lost, decode=decode_delivery, **options,
            )
            if observed is not None:
                delivery.update(observed[1])
        except Exception as exc:
            delivery["output_error"] = str(exc) or type(exc).__name__
    if error is not None:
        delivery.setdefault("output_error", error)


def recover_observation(execution, failure):
    """Query once on the caller, preserving native facts even when replay is impossible."""
    (_, status), = status_executions(execution)
    return status, (execution.backend.name == "kkrunner" and isinstance(failure, ObservationUnavailable)
                    and status.state.is_terminal and not status.output_pending)


def follow_saved_execution(execution, on_output, *, from_start=False, stdout_path=None, stderr_path=None):
    """Read-only observation of a native identity; never publish history."""
    follow_options = dict(
        stdout_path=stdout_path, stderr_path=stderr_path,
        stdout_offset=0 if from_start and stdout_path is not None else None,
        stderr_offset=0 if from_start and stderr_path is not None else None,
    )
    lost = False
    try:
        status, delivery = run_on_client_loop_sync(follow_native, execution, on_output,
                                                   subscription=None, follow_options=follow_options)
    except ObservationUnavailable as loss:
        if execution.backend.name != "kkrunner":
            raise
        status, lost = recover_observation(execution, loss)
        if not lost:
            raise
        delivery = {}
    complete_output(execution.target, delivery, on_output, state=status.state,
                    failure_phase=status.failure_phase, output_pending=status.output_pending,
                    follow_options=follow_options, lost=lost)
    return dict(status_reply(status.state, status.return_code, failure_phase=status.failure_phase,
                             error=status.message, output_pending=status.output_pending, file_error=status.file_error),
                **delivery)
