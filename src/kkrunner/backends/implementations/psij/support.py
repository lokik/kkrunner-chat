"""Installed PSI/J operations, independent of client FileSession."""

from __future__ import annotations

import asyncio
import logging

from kkrunner.backends.support.messages import (
    status_reply,
)
from kkrunner.execution import ExecutionStatus, FailurePhase, RunState
from kkrunner.support.growing_file_tail import follow_growing_files, observe_file_subscription

from . import slurm

_STATE_MAP = {
    "NEW": RunState.NEW,
    "STAGE_IN": RunState.QUEUED,
    "QUEUED": RunState.QUEUED,
    "ACTIVE": RunState.RUNNING,
    "STAGE_OUT": RunState.RUNNING,
    "COMPLETED": RunState.FINISHED,
    "FAILED": RunState.FAILED,
    "CANCELED": RunState.CANCELLED,
}

def psij_status(status, *, attached=False):
    """Interpret native PSI/J job facts consistently across all observers.

    A newly attached job reports NEW before PSI/J has received its real
    scheduler status. That is UNKNOWN, not evidence of a new submission.
    A completed job with a nonzero exit code is an execution failure.
    """
    if status is None:
        return ExecutionStatus(RunState.UNKNOWN)
    state = _STATE_MAP.get(status.state.name, RunState.UNKNOWN)
    if attached and state == RunState.NEW:
        state = RunState.UNKNOWN
    code = status.exit_code
    if state == RunState.FINISHED and code not in (None, 0):
        state = RunState.FAILED
    return ExecutionStatus(
        state, return_code=code,
        failure_phase=FailurePhase.EXECUTION if state == RunState.FAILED else None,
        message=status.message,
    )


def observed_psij_status(facts):
    """Distinguish known PSI/J polling failures from execution failures.

    PSI/J 0.9.x exposes these internal failures through JobStatus.message,
    not a separate state or exception. Do not treat them as native exits,
    even if reading the auxiliary exit-code file happened to succeed.
    """
    if facts.state == RunState.FAILED and (facts.message or "").startswith((
        "Failed to poll for job status:", "Failed to update job status:",
        "Error updating job statuses ",
    )):
        return ExecutionStatus(RunState.UNKNOWN, message=facts.message)
    return facts


def is_local_slurm(options):
    return options.get("executor_name", "slurm").lower() == "slurm" and options.get("url") is None


def needs_slurm_confirmation(options, facts):
    """A missing or inconsistent native exit code cannot establish an outcome."""
    return (
        is_local_slurm(options) and facts.state.is_terminal
        and (facts.return_code is None or facts.state == RunState.CANCELLED
             or (facts.state == RunState.FAILED and facts.return_code == 0))
    )


def _load_psij():
    try:
        import psij
    except ImportError as exc:
        raise ImportError("PSI/J requires the optional 'psij-python' package") from exc
    return psij


def _create_executor(options):
    psij = _load_psij()
    executor = psij.JobExecutor.get_instance(options.get("executor_name", "slurm"), url=options.get("url"))
    return psij, executor


def _attach_job(handle):
    psij, executor = _create_executor(handle)
    job = psij.Job()
    executor.attach(job, str(handle["native_id"]))
    return job


def job_status(handle, *, native=None):
    """Resolve the authoritative status for both STATUS and FOLLOW.

    For local Slurm an explicit status request uses scheduler facts.
    Other executors provide their status through PSI/J.
    """
    if is_local_slurm(handle):
        return slurm.status(str(handle["native_id"]))
    if native is None:
        native = _attach_job(handle).status
    return observed_psij_status(psij_status(native, attached=True))


async def _follow_scheduler(handle, streams, paths, offsets, poll_interval, *, output=True, control=None):
    """Follow scheduler-owned files while PSI/J waits for terminal completion."""

    job = _attach_job(handle)

    loop = asyncio.get_running_loop()
    finished = loop.create_future()

    def deliver(status):
        if not finished.done():
            finished.set_result(status)

    def status_changed(_job, status):
        facts = psij_status(status, attached=True)
        if not facts.state.is_terminal:
            return
        try:
            loop.call_soon_threadsafe(deliver, facts)
        except RuntimeError:
            pass  # Observation has already closed its event loop.

    async def wait_terminal():
        facts = observed_psij_status(await finished)
        if needs_slurm_confirmation(handle, facts):
            facts = await asyncio.to_thread(job_status, handle)
            if not facts.state.is_terminal:
                # A normal nonterminal reply is not a transport failure.
                # Job must not immediately repeat the same status query.
                facts = ExecutionStatus(
                    RunState.UNKNOWN,
                    message=facts.message or "PSI/J completion was not confirmed by Slurm",
                )
        return status_reply(
            facts.state, facts.return_code,
            failure_phase=facts.failure_phase, error=facts.message,
        )

    try:
        job.set_job_status_callback(status_changed)
        status_changed(job, job.status)
        facts, drained, error = await observe_file_subscription(
            wait_terminal(), paths, streams, offsets, control, output=output,
            poll_interval=max(poll_interval, 1.0), reader=follow_growing_files,
        )
        if control is not None:
            facts = dict(facts, output_drained=drained)
        if error is not None:
            facts = dict(facts, output_error=error)
        return facts
    finally:
        finished.cancel()
        # PSI/J versions that wrap None as a callback require a callable.
        # Release the observer closure without cancelling the scheduler job.
        try:
            job.set_job_status_callback(lambda _job, _status: None)
        except Exception:
            logging.getLogger(__name__).exception("Failed to release PSI/J observation callback")
