"""Installed PSI/J operations, independent of client FileSession."""

from __future__ import annotations

import asyncio
import logging

from kkrunner.backends.contracts import (
    Backend,
    BackendCapability,
    SubmissionNotStarted,
)
from kkrunner.backends.support.messages import (
    collect_statuses,
    ExecutionRequest,
    StatusReply,
    SubmissionReply,
    normalize_request,
    native_status_reply,
)
from kkrunner.remote.handles import decode_handle, encode_handle

from kkrunner.backends.support.process import mpi_launcher_arguments
from kkrunner.backends.support.scheduler import prepare_outputs, scheduler_payload, scheduler_status
from kkrunner.execution import ExecutionStatus, RunState
from kkrunner.support.growing_file_tail import controlled_named_files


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
    return scheduler_status(state, status.exit_code, status.message)


def _create_executor(options):
    try:
        import psij
    except ImportError as exc:
        raise ImportError("PSI/J requires the optional 'psij-python' package") from exc
    executor = psij.JobExecutor.get_instance(options["executor_name"], url=options.get("url"))
    return psij, executor


def _attach_job(remote_id):
    handle = decode_handle(remote_id, expected_kind="psij")
    psij, executor = _create_executor(handle)
    job = psij.Job()
    executor.attach(job, handle["native_id"])
    return job


def _job_handle(options, native_id):
    return encode_handle({
        "kind": "psij",
        "executor_name": options["executor_name"],
        "url": options["url"],
        "native_id": str(native_id),
    })


class PsijBackend(Backend):
    """Native target operations, independent of endpoints and transport."""

    name = "psij"
    execution_mode = "managed"
    default_detached = True
    @classmethod
    def validate_options(cls, *, executor_name="slurm", url=None, **options):
        super().validate_options(**options)
        if not isinstance(executor_name, str) or not executor_name.strip():
            raise ValueError("PSI/J executor_name must be a nonempty string")
        if url is not None and (not isinstance(url, str) or not url):
            raise ValueError("PSI/J url must be a nonempty string or None")
        return {"executor_name": executor_name, "url": url}

    supports = frozenset({BackendCapability.REATTACH, BackendCapability.STATUS, BackendCapability.CANCEL,
                           BackendCapability.INDEPENDENT_OUTCOME})

    @staticmethod
    def submit(request: ExecutionRequest) -> SubmissionReply:
        try:
            options = PsijBackend.validate_options(**dict(request.get("backend_options") or {}))
            request = normalize_request(request)
            psij, executor = _create_executor(options)
            argv, stdin, mpi = scheduler_payload(request)
            resources = launcher = None
            if mpi is not None:
                if mpi["launcher"]:
                    # This builds a future compute-node command. The submission host's
                    # PATH/filesystem cannot establish whether that payload exists.
                    argv = [*mpi_launcher_arguments(mpi["launcher"], mpi["process_count"]), *argv]
                else:
                    if mpi["process_count"] is not None:
                        resources = psij.ResourceSpecV1(process_count=mpi["process_count"])
                    launcher = "mpirun"
            job_spec = psij.JobSpec(
                executable=argv[0],
                arguments=argv[1:],
                directory=request["directory"],
                stdin_path=stdin,
                stdout_path=request["output_file"],
                stderr_path=request["error_file"],
                resources=resources,
                launcher=launcher,
            )
            job = psij.Job(job_spec)
            prepare_outputs(request)
        except Exception as exc:
            raise SubmissionNotStarted(str(exc)) from exc
        # Crossing this boundary can submit a job even when the call raises.
        # Such errors must never be reported as SubmissionNotStarted.
        executor.submit(job)
        native_id = job.native_id
        if native_id is None:
            raise RuntimeError("PSI/J submission did not return a native job id")
        remote_id = _job_handle(options, native_id)
        facts = psij_status(job.status)
        return {
            "remote_id": remote_id,
            **native_status_reply(facts),
        }

    @staticmethod
    def status(remote_id: str) -> StatusReply:
        facts = psij_status(_attach_job(remote_id).status, attached=True)
        return native_status_reply(facts)

    @staticmethod
    def status_many(remote_ids):
        return collect_statuses(PsijBackend.status, remote_ids)

    @staticmethod
    def cancel(remote_id: str) -> StatusReply:
        job = _attach_job(remote_id)
        job.cancel()
        facts = psij_status(job.status, attached=True)
        return native_status_reply(facts)

    @staticmethod
    async def follow(
        remote_id, stdout, stderr, *, stdout_offset=0, stderr_offset=0,
        poll_interval=0.1, stdout_path=None, stderr_path=None, output=True, control=None,
    ):
        """Follow scheduler-owned files while PSI/J waits for completion."""
        job = _attach_job(remote_id)

        loop = asyncio.get_running_loop()
        finished = loop.create_future()

        def deliver(status):
            if not finished.done():
                finished.set_result(native_status_reply(status))

        def status_changed(_job, status):
            facts = psij_status(status, attached=True)
            if not facts.state.is_terminal:
                return
            try:
                loop.call_soon_threadsafe(deliver, facts)
            except RuntimeError:
                pass  # Observation has already closed its event loop.

        try:
            job.set_job_status_callback(status_changed)
            status_changed(job, job.status)
            return await controlled_named_files(
                finished, stdout, stderr, stdout_path=stdout_path, stderr_path=stderr_path,
                stdout_offset=stdout_offset, stderr_offset=stderr_offset,
                poll_interval=max(poll_interval, 1.0), output=output, control=control,
            )
        finally:
            finished.cancel()
            # PSI/J versions that wrap None as a callback require a callable.
            # Release the observer closure without cancelling the scheduler job.
            try:
                job.set_job_status_callback(lambda _job, _status: None)
            except Exception:
                logging.getLogger(__name__).exception("Failed to release PSI/J observation callback")
