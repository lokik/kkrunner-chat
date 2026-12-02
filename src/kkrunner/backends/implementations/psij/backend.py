"""Installed PSI/J operations, independent of client FileSession."""

from __future__ import annotations

import asyncio
import logging

from kkrunner.backends.contracts import (
    Backend,
    SubmissionNotStarted,
)
from kkrunner.backends.support.messages import (
    collect_statuses,
    ExecutionRequest,
    StatusReply,
    SubmissionReply,
    validate_request,
    status_reply,
)
from kkrunner.remote.handles import decode_handle, encode_handle

from kkrunner.backends.support.process import mpi_launcher_arguments
from kkrunner.backends.support.scheduler import prepare_outputs, scheduler_payload, scheduler_status
from kkrunner.execution import RunState
from kkrunner.support.growing_file_tail import controlled_named_files


_STATE_MAP = {
    "STAGE_IN": RunState.QUEUED,
    "QUEUED": RunState.QUEUED,
    "ACTIVE": RunState.RUNNING,
    "STAGE_OUT": RunState.RUNNING,
    "COMPLETED": RunState.FINISHED,
    "FAILED": RunState.FAILED,
    "CANCELED": RunState.CANCELLED,
}

def psij_status(status):
    """Interpret facts for a submitted native job.

    PSI/J NEW is an unobserved scheduler state, not a new KKRunner run.
    """
    if status is None:
        return status_reply(RunState.UNKNOWN)
    state = _STATE_MAP.get(status.state.name, RunState.UNKNOWN)
    return scheduler_status(state, status.exit_code, status.message)


def _create_executor(options):
    try:
        import psij
    except ImportError as exc:
        raise ImportError("PSI/J requires the optional 'psij-python' package") from exc
    executor = psij.JobExecutor.get_instance(options["executor_name"], url=options.get("url"))
    return psij, executor


def decode_psij_handle(value):
    data = decode_handle(value, "psij")
    if not isinstance(data.get("native_id"), str) or not data["native_id"]:
        raise ValueError("Invalid remote execution id")
    try:
        PsijBackend.validate_options(executor_name=data.get("executor_name"), url=data.get("url"))
    except ValueError as exc:
        raise ValueError("Invalid remote execution id") from exc
    return data


def _attach_job(remote_id):
    handle = decode_psij_handle(remote_id)
    psij, executor = _create_executor(handle)
    job = psij.Job()
    executor.attach(job, handle["native_id"])
    return job


def _job_handle(options, native_id):
    return encode_handle("psij", {
        "executor_name": options["executor_name"],
        "url": options["url"],
        "native_id": str(native_id),
    })


def _status_for_identity(remote_id):
    return psij_status(_attach_job(remote_id).status)


class PsijBackend(Backend):
    """Native target operations, independent of endpoints and transport."""

    name = "psij"
    default_detached = True
    @classmethod
    def validate_options(cls, *, executor_name="slurm", url=None, **options):
        super().validate_options(**options)
        if not isinstance(executor_name, str) or not executor_name.strip():
            raise ValueError("PSI/J executor_name must be a nonempty string")
        if url is not None and (not isinstance(url, str) or not url):
            raise ValueError("PSI/J url must be a nonempty string or None")
        return {"executor_name": executor_name, "url": url}


    @staticmethod
    def submit(request: ExecutionRequest) -> SubmissionReply:
        try:
            options = PsijBackend.validate_options(**dict(request.get("backend_options") or {}))
            validate_request(request)
            psij, executor = _create_executor(options)
            argv, stdin, mpi = scheduler_payload(request)
            resources = launcher = None
            if mpi is not None:
                if mpi.get("launcher"):
                    # This builds a future compute-node command. The submission host's
                    # PATH/filesystem cannot establish whether that payload exists.
                    argv = [*mpi_launcher_arguments(mpi.get("launcher"), mpi.get("process_count")), *argv]
                else:
                    if mpi.get("process_count") is not None:
                        resources = psij.ResourceSpecV1(process_count=mpi.get("process_count"))
                    launcher = "mpirun"
            job_spec = psij.JobSpec(
                executable=argv[0],
                arguments=argv[1:],
                directory=request["directory"],
                stdin_path=stdin,
                stdout_path=request.get("output_file"),
                stderr_path=request.get("error_file"),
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
        try:
            facts = psij_status(job.status)
        except Exception as exc:
            # The accepted identity is independent of the initial observation.
            facts = status_reply(RunState.UNKNOWN, error=f"Cannot observe submitted PSI/J job: {exc}")
        return {"remote_id": remote_id, **facts}

    @staticmethod
    def status(remote_ids):
        return collect_statuses(_status_for_identity, remote_ids)

    @staticmethod
    def cancel(remote_id: str) -> StatusReply:
        job = _attach_job(remote_id)
        job.cancel()
        return psij_status(job.status)

    @staticmethod
    async def follow(
        remote_id, *, emit, stdout_offset=0, stderr_offset=0,
        poll_interval=0.1, stdout_path=None, stderr_path=None, output=True, control=None,
    ):
        """Follow scheduler-owned files while PSI/J waits for completion."""
        job = _attach_job(remote_id)

        loop = asyncio.get_running_loop()
        finished = loop.create_future()

        def deliver(status):
            if finished.done():
                return
            try:
                facts = psij_status(status)
                if RunState(facts["state"]).is_terminal:
                    finished.set_result(facts)
            except Exception as exc:
                finished.set_exception(exc)

        def status_changed(_job, status):
            try:
                loop.call_soon_threadsafe(deliver, status)
            except RuntimeError:
                pass  # Observation has already closed its event loop.

        try:
            job.set_job_status_callback(status_changed)
            status_changed(job, job.status)
            facts = await controlled_named_files(
                finished, emit, stdout_path=stdout_path, stderr_path=stderr_path,
                stdout_offset=stdout_offset, stderr_offset=stderr_offset,
                poll_interval=max(poll_interval, 1.0), output=output, control=control,
            )
            await emit("terminal", facts)
        finally:
            finished.cancel()
            # PSI/J versions that wrap None as a callback require a callable.
            # Release the observer closure without cancelling the scheduler job.
            try:
                job.set_job_status_callback(lambda _job, _status: None)
            except Exception:
                logging.getLogger(__name__).exception("Failed to release PSI/J observation callback")
