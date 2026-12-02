"""Backend execution contracts, independent of clients, agents, and persistence.

A Job is a live Python handle. An opaque backend ID, when available,
identifies an execution independently of that handle.  Submission recovery is a *backend*
operation, because the caller may have lost the submit reply and job identity.
"""

from __future__ import annotations

import warnings
from typing import (
    ClassVar, Protocol,
)

from kkrunner.execution import ExecutionStatus, FailurePhase, MpiNotFoundWarning, RunState


class SubmissionNotStarted(RuntimeError):
    """The target confirms that the native submission boundary was not crossed."""

    submission_started = False

    def __init__(self, *args, status=None):
        super().__init__(*args)
        self.status = status


def decode_job_status(reply):
    """Decode the shared JSON status reply at a backend invocation boundary."""
    if not isinstance(reply, dict) or "state" not in reply:
        raise ValueError("Invalid backend status reply")
    for name, kind in (("return_code", int), ("output_pending", bool), ("error", str), ("file_error", str)):
        value = reply.get(name)
        if value is not None and type(value) is not kind:
            raise TypeError(f"Backend status {name} must be {kind.__name__} or None")
    phase = reply.get("failure_phase")
    status = ExecutionStatus(
        RunState(reply["state"]), return_code=reply.get("return_code"),
        failure_phase=None if phase is None else FailurePhase(phase), message=reply.get("error"),
        output_pending=reply.get("output_pending", False), file_error=reply.get("file_error"),
    )
    if status.state == RunState.SUBMITTING:
        raise ValueError("Submitting is a client launch boundary, not a backend status")
    if status.failure_phase not in (None, FailurePhase.SUBMISSION, FailurePhase.LAUNCH,
                                    FailurePhase.EXECUTION, FailurePhase.OUTPUT):
        raise ValueError("Backend reply contains a client failure phase")
    return status


def decode_status_batch(identities, replies):
    """Validate and decode a native status reply for each requested identity."""
    if not isinstance(replies, (list, tuple)) or len(replies) != len(identities):
        raise ValueError("Backend status batch cardinality mismatch")
    return tuple(map(decode_job_status, replies))


class UnsupportedCapability(NotImplementedError):
    """The selected backend/job cannot provide the requested guarantee."""


class ObservationUnavailable(OSError):
    """Observation was lost; this is not a terminal backend failure."""

    def __init__(self, message, *, backend_id=None):
        super().__init__(message)
        # A submission reply may establish identity even if its status is invalid.
        self.backend_id = backend_id
        self.output_error = None


def _valid_delivery(facts):
    return type(facts.get("output_drained", False)) is bool and isinstance(facts.get("output_error", ""), str)


def decode_delivery(facts):
    if (not isinstance(facts, dict) or "output_drained" not in facts
            or not facts.keys() <= {"output_drained", "output_error"} or not _valid_delivery(facts)):
        raise ValueError("Invalid output delivery reply")
    return None, facts


def decode_reply(facts):
    status = decode_job_status(facts)
    delivery = {key: facts[key] for key in ("output_drained", "output_error") if key in facts}
    return status, delivery if _valid_delivery(delivery) else {"output_error": "Invalid output delivery reply"}


def confirm_submission(facts, status=None):
    """Classify acceptance on its owner; reuse an already decoded final status."""
    if not isinstance(facts, dict):
        raise ObservationUnavailable("Invalid backend submission reply")
    token = facts.get("remote_id")
    if token is not None and (not isinstance(token, str) or not token):
        raise ObservationUnavailable("Backend returned an invalid execution identity")
    if status is None:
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


class ControlReader(Protocol):
    async def readline(self) -> bytes: ...


class Backend:
    """Static native operation namespace and common option validation.

    Backends with a live submission operation implement asynchronous
    ``stream(request, **options)``. Backends supporting standalone submission
    implement synchronous ``submit(request)``; a live caller prefers stream
    when present. Only stream_accepts_cancel backends handle explicit
    cancellation on the submitting invocation; other cancellations use the
    native identity. This is independent of lifetime on observer loss.
    Only accepts_local_io backends borrow the caller's native file handles.
    A terminal stream reply may set output_drained=True to rule out
    additional named replay for this invocation. This is not a guarantee
    that every byte reached a listener: live-only pipes may have skipped
    bytes while unsubscribed. A delivery error is independent of native
    execution and is reported as output_error.
    Durable backends implement status and cancel,
    with recover where supported. Slurm's client-side scheduler wait uses a
    standalone output observation instead of a native follow operation.
    Receipt-owning backends expose acknowledgement operations.
    All supported backends implement status(refs) with replies in input order.
    Short operations are synchronous and exchange JSON-compatible values.
    Live operations emit application messages via emit(kind, data, offset=...)
    and borrow a control reader. Operations providing an existing wire stream
    declare @framed_operation and instead borrow write(bytes). Both emit
    acceptance (for stream) and the final reply; neither returns native facts.
    Cancelling a follow releases observation without cancelling execution.
    recover(key, request, submitted_at=...) returns a receipt, None when
    indeterminate, or raises NotImplementedError when recovery is unsupported.
    It never resubmits.
    Configuration belongs to BackendConfig; implementations are never instantiated.
    The client supplies its transport and client resources.
    """

    name: ClassVar[str] = ""
    stream_accepts_cancel = False
    accepts_local_io = False
    flexible_detachment = False
    default_detached = False

    @classmethod
    def validate_options(cls, **options):
        """Normalize and validate option values without constructing a backend."""
        if options:
            raise ValueError(f"Unknown {cls.name} backend options: {sorted(options)}")
        return {}

    @classmethod
    def cancel_unavailable_reason(cls, backend_id):
        """Additional native identity restrictions; no target I/O."""
        return None

    @classmethod
    def reattach_unavailable_reason(cls, stream_paths):
        """Additional observation restrictions; no target I/O."""
        return None

    def __new__(cls, *args, **kwargs):
        raise TypeError("Backend implementations are static; use BackendConfig")



__all__ = [
    "Backend", "ControlReader",
    "ObservationUnavailable",
    "UnsupportedCapability", "SubmissionNotStarted", "decode_job_status",
    "decode_status_batch", "confirm_submission",
]
