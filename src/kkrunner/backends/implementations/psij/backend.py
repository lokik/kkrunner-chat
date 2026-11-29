"""Installed PSI/J operations, independent of client FileSession."""

from __future__ import annotations

from uuid import uuid4

from kkrunner.execution import ExecutionStatus, RunState

from kkrunner.backends.contracts import (
    Backend,
    BackendCapability,
    SubmissionNotStarted,
)
from kkrunner.backends.support.messages import (
    ExecutionRequest,
    RecoveryReply,
    RecoveryRequest,
    StatusReply,
    SubmissionReply,
    normalize_request,
    status_reply,
)
from kkrunner.remote.handles import decode_handle, encode_handle

from . import slurm
from .submission import prepare_job, prepare_outputs
from .support import (
    _attach_job,
    _create_executor,
    _follow_scheduler,
    job_status,
    needs_slurm_confirmation,
    observed_psij_status,
    psij_status,
    is_local_slurm,
)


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
    default_options = (("executor_name", "slurm"), ("url", None))
    execution_mode = "managed"
    default_detached = True
    @classmethod
    def validate_options(cls, **options):
        options = super().validate_options(**options)
        executor_name = options["executor_name"]
        url = options["url"]
        if not isinstance(executor_name, str) or not executor_name.strip():
            raise ValueError("PSI/J executor_name must be a nonempty string")
        if url is not None and (not isinstance(url, str) or not url):
            raise ValueError("PSI/J url must be a nonempty string or None")
        return options

    _supports = frozenset({BackendCapability.REATTACH, BackendCapability.STATUS, BackendCapability.CANCEL,
                           BackendCapability.INDEPENDENT_OUTCOME})

    @classmethod
    def supports_options(cls, options):
        supports = super().supports_options(options)
        if is_local_slurm(options):
            return supports | {BackendCapability.RECOVER}
        return supports

    @staticmethod
    def submit(request: ExecutionRequest) -> SubmissionReply:
        try:
            options = PsijBackend.validate_options(**dict(request.get("backend_options") or {}))
            request = normalize_request(request)
            psij, executor = _create_executor(options)
            job = prepare_job(psij, request, executor_name=options["executor_name"],
                              submission_key=request.get("submission_key") or uuid4().hex)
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
        facts = observed_psij_status(psij_status(job.status))
        if needs_slurm_confirmation(options, facts):
            # Acceptance must not persist an unverified exit. FOLLOW or an
            # explicit status request can resolve it without duplicate queries.
            facts = ExecutionStatus(
                RunState.UNKNOWN, message="PSI/J completion requires Slurm confirmation",
            )
        return {
            "remote_id": remote_id,
            **status_reply(
                facts.state, facts.return_code,
                failure_phase=facts.failure_phase, error=facts.message,
            ),
        }

    @staticmethod
    def status(remote_id: str) -> StatusReply:
        handle = decode_handle(remote_id, expected_kind="psij")
        facts = job_status(handle)
        return status_reply(
            facts.state, facts.return_code,
            failure_phase=facts.failure_phase, error=facts.message,
        )

    @staticmethod
    def cancel(remote_id: str) -> StatusReply:
        handle = decode_handle(remote_id, expected_kind="psij")
        job = _attach_job(handle)
        job.cancel()
        facts = job_status(handle, native=job.status)
        return status_reply(
            facts.state, facts.return_code,
            failure_phase=facts.failure_phase, error=facts.message,
        )

    @staticmethod
    def recover(
        run_id: str, request: RecoveryRequest, *, submitted_at: str | None = None,
    ) -> RecoveryReply:
        options = PsijBackend.validate_options(**dict(request.get("backend_options") or {}))
        if not is_local_slurm(options):
            raise NotImplementedError("Submission recovery requires a local Slurm executor")
        facts = slurm.recover(run_id, request["directory"], submitted_at=submitted_at)
        if facts is None:
            return None
        remote_id = _job_handle(options, facts["native_id"])
        return {
            "remote_id": remote_id,
            "directory": facts["directory"],
            "output_file": facts["stdout"],
            "error_file": facts["stderr"],
        }

    @staticmethod
    async def follow(
        remote_id, stdout, stderr, *, stdout_offset=0, stderr_offset=0,
        poll_interval=0.1, stdout_path=None, stderr_path=None, output=True, control=None,
    ):
        handle = decode_handle(remote_id, expected_kind="psij")
        offsets = {"out": stdout_offset, "err": stderr_offset}
        paths = {"out": stdout_path, "err": stderr_path}
        streams = {"out": stdout, "err": stderr}
        return await _follow_scheduler(
            handle, streams, paths, offsets, poll_interval, output=output, control=control,
        )
