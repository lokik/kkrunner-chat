"""Installed PSI/J operations, independent of client FileSession."""

from __future__ import annotations

from kkrunner.backends.contracts import (
    Backend,
    BackendCapability,
    SubmissionNotStarted,
)
from kkrunner.backends.support.messages import (
    ExecutionRequest,
    StatusReply,
    SubmissionReply,
    normalize_request,
    status_reply,
)
from kkrunner.remote.handles import decode_handle, encode_handle

from kkrunner.backends.support.scheduler import prepare_outputs
from .submission import prepare_job
from .support import (
    _attach_job,
    _create_executor,
    _follow_scheduler,
    psij_status,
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

    @staticmethod
    def submit(request: ExecutionRequest) -> SubmissionReply:
        try:
            options = PsijBackend.validate_options(**dict(request.get("backend_options") or {}))
            request = normalize_request(request)
            psij, executor = _create_executor(options)
            job = prepare_job(psij, request)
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
            **status_reply(
                facts.state, facts.return_code,
                failure_phase=facts.failure_phase, error=facts.message,
            ),
        }

    @staticmethod
    def status(remote_id: str) -> StatusReply:
        handle = decode_handle(remote_id, expected_kind="psij")
        facts = psij_status(_attach_job(handle).status, attached=True)
        return status_reply(
            facts.state, facts.return_code,
            failure_phase=facts.failure_phase, error=facts.message,
        )

    @staticmethod
    def cancel(remote_id: str) -> StatusReply:
        handle = decode_handle(remote_id, expected_kind="psij")
        job = _attach_job(handle)
        job.cancel()
        facts = psij_status(job.status, attached=True)
        return status_reply(
            facts.state, facts.return_code,
            failure_phase=facts.failure_phase, error=facts.message,
        )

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
