"""Backend execution contracts, independent of clients, agents, and persistence.

A Job is a live Python handle.  A JobRef, when available, identifies an
execution independently of that handle.  Submission recovery is a *backend*
operation, because the caller may have lost the submit reply and job identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
import json
from typing import (
    TYPE_CHECKING, Awaitable, BinaryIO, Callable, ClassVar, Mapping, Optional, Protocol, Tuple, Union,
)

if TYPE_CHECKING:
    from typing_extensions import Unpack
    from kkrunner.backends.support.messages import (
        AcknowledgeReply, ExecutionRequest, FollowOptions, ObservationReply, RecoveryReply, RecoveryRequest,
        StatusReply, SubmissionReply, PreparedExecution, ExecutionReply,
    )

from kkrunner.execution import RunState


class BackendCapability(str, Enum):
    """Native backend guarantees, independent of client transport."""

    REATTACH = "reattach"
    RECOVER = "recover"
    STATUS = "status"
    # Native terminal outcome is independent of the original live observer.
    INDEPENDENT_OUTCOME = "independent_outcome"
    CANCEL = "cancel"
    SUBMIT_AND_FOLLOW = "submit_and_follow"
    ACKNOWLEDGE = "acknowledge"
    FLEXIBLE_DETACHMENT = "flexible_detachment"


class SubmissionNotStarted(RuntimeError):
    """The target confirms that the native submission boundary was not crossed."""

    submission_started = False


class JobFailurePhase(str, Enum):
    SUBMISSION = "submission"
    LAUNCH = "launch"
    EXECUTION = "execution"
    OUTPUT = "output"


@dataclass(frozen=True)
class JobRef:
    """Backend-scoped, serializable identity; never a Run ID or file manifest."""

    backend: str
    token: str

    def __post_init__(self):
        for name in ("backend", "token"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"JobRef.{name} must be a nonempty string")


@dataclass(frozen=True)
class JobStatus:
    """Execution facts only: no download, postprocessing or observation state."""

    state: RunState
    return_code: Optional[int] = None
    failure_phase: Optional[JobFailurePhase] = None
    message: Optional[str] = None
    # Native producer has exited, but its output is not yet safe to collect.
    output_pending: bool = False
    file_error: Optional[str] = None

    def __post_init__(self):
        state = RunState(self.state)
        if state == RunState.SUBMITTING:
            raise ValueError("Submitting is a client launch boundary, not a JobStatus")
        object.__setattr__(self, "state", state)
        if type(self.output_pending) is not bool or (self.output_pending and not state.is_terminal):
            raise ValueError("Pending output requires a confirmed native exit")
        if self.file_error is not None and not isinstance(self.file_error, str):
            raise TypeError("file_error must be a string or None")
        if self.failure_phase is not None and not isinstance(self.failure_phase, JobFailurePhase):
            object.__setattr__(self, "failure_phase", JobFailurePhase(self.failure_phase))
        if self.return_code is not None and type(self.return_code) is not int:
            raise TypeError("JobStatus.return_code must be an integer or None")


class RecoveryDisposition(str, Enum):
    FOUND = "found"
    ABSENT = "absent"
    INDETERMINATE = "indeterminate"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class RecoveryResult:
    """A proof about submission, not a guess from missing receipts.

    ABSENT is reserved for cases in which the backend can prove non-submission.
    INDETERMINATE/UNSUPPORTED must not authorize a second submission.
    """

    disposition: RecoveryDisposition
    ref: Optional[JobRef] = None
    message: Optional[str] = None
    directory: Optional[str] = None
    output_file: Optional[str] = None
    error_file: Optional[str] = None

    def __post_init__(self):
        if not isinstance(self.disposition, RecoveryDisposition):
            object.__setattr__(self, "disposition", RecoveryDisposition(self.disposition))
        if (self.disposition == RecoveryDisposition.FOUND) != (self.ref is not None):
            raise ValueError("Exactly FOUND requires a JobRef")
        if self.ref is not None and not isinstance(self.ref, JobRef):
            raise TypeError("RecoveryResult.ref must be a JobRef")
        if self.disposition is not RecoveryDisposition.FOUND and any(
            path is not None for path in (self.directory, self.output_file, self.error_file)
        ):
            raise ValueError("Only FOUND may describe recovered execution paths")

    @classmethod
    def found(cls, ref: JobRef, *, directory=None, output_file=None, error_file=None) -> RecoveryResult:
        return cls(
            RecoveryDisposition.FOUND, ref, directory=directory,
            output_file=output_file, error_file=error_file,
        )

    @classmethod
    def absent(cls) -> RecoveryResult:
        return cls(RecoveryDisposition.ABSENT)

    @classmethod
    def indeterminate(cls, message: Optional[str] = None) -> RecoveryResult:
        return cls(RecoveryDisposition.INDETERMINATE, message=message)

    @classmethod
    def unsupported(cls, message: Optional[str] = None) -> RecoveryResult:
        return cls(RecoveryDisposition.UNSUPPORTED, message=message)


def job_status_from_facts(state, *, return_code=None, failure_phase=None, message=None,
                          output_pending=False, file_error=None):
    """Translate execution facts into the backend-only status vocabulary.

    Staging and postprocessing are client concerns, not Job states. This
    converter intentionally rejects those states instead of silently mapping
    them to a completed backend execution.
    """
    value = state.value if hasattr(state, "value") else state
    if value == "submitting":
        # An attempted submit without a confirmed identity is uncertainty,
        # not evidence that the job has never been launched.
        value = "unknown"
    phase = failure_phase.value if hasattr(failure_phase, "value") else failure_phase
    if phase == "artifacts":
        phase = "output"
    if phase in ("download", "postprocessing"):
        phase = None
    return JobStatus(
        state=RunState(value),
        return_code=return_code,
        failure_phase=phase,
        message=message, output_pending=output_pending, file_error=file_error,
    )


def decode_job_status(reply):
    """Decode the shared JSON status reply at a backend invocation boundary."""
    return job_status_from_facts(
        reply.get("state", "unknown"), return_code=reply.get("return_code"),
        failure_phase=reply.get("failure_phase"), message=reply.get("error"),
        output_pending=reply.get("output_pending", False), file_error=reply.get("file_error"),
    )


class UnsupportedCapability(NotImplementedError):
    """The selected backend/job cannot provide the requested guarantee."""


class ObservationUnavailable(OSError):
    """Observation was lost; this is not a terminal backend failure."""


class ByteSink(Protocol):
    """Borrowed binary output; write/flush complete before returning."""

    def write(self, data: bytes, /) -> Optional[int]: ...
    def flush(self) -> None: ...


class AsyncByteSink(Protocol):
    """Borrowed binary output whose write awaits available capacity."""

    def write(self, data: bytes, /) -> Awaitable[Optional[int]]: ...
    def flush(self) -> None: ...


class ControlReader(Protocol):
    async def readline(self) -> bytes: ...


class DirectOperations(Protocol):
    """Static namespace interface for one session-bound execution."""

    @staticmethod
    def prepare_mpi(request: ExecutionRequest, *, resolve_only: bool = False) -> PreparedExecution: ...

    @staticmethod
    def prepare_target_outputs(request: ExecutionRequest) -> None: ...

    @staticmethod
    def status(job_ref: str) -> StatusReply: ...

    @staticmethod
    async def follow(
        job_ref: str, stdout: Union[ByteSink, AsyncByteSink], stderr: Union[ByteSink, AsyncByteSink], **options: Unpack[FollowOptions],
    ) -> ObservationReply: ...

    @staticmethod
    async def stream(
        request: ExecutionRequest, *,
        stdout: Union[ByteSink, AsyncByteSink],
        stderr: Union[ByteSink, AsyncByteSink],
        control: ControlReader,
        files: Optional[Mapping[str, BinaryIO]] = None,
        started: Optional[Callable[[ExecutionReply], Union[None, Awaitable[None]]]] = None,
        stdin: Optional[BinaryIO] = None,
        output: bool = True,
    ) -> ExecutionReply: ...


class ManagedOperations(Protocol):
    """Static namespace interface for durable execution and observation.

    submit returns an opaque identity. status/cancel/follow return native
    facts. Cancelling follow closes only its observer, while cancel requests
    calculation termination. recover never starts a second calculation.
    SUBMIT_AND_FOLLOW additionally declares a streaming submission operation
    with the same acceptance and output hooks as a direct execution call,
    but cancellation remains a separate native operation.
    """

    @staticmethod
    def submit(request: ExecutionRequest) -> SubmissionReply: ...

    @staticmethod
    def status(job_ref: str) -> StatusReply: ...

    @staticmethod
    def cancel(job_ref: str) -> StatusReply: ...

    @staticmethod
    def recover(
        submission_key: str, request: RecoveryRequest, *, submitted_at: Optional[str] = None,
    ) -> RecoveryReply: ...

    @staticmethod
    def acknowledge(job_ref: str) -> AcknowledgeReply: ...

    @staticmethod
    def acknowledge_submission(submission_key: str) -> AcknowledgeReply: ...

    @staticmethod
    async def follow(
        job_ref: str, stdout: Union[ByteSink, AsyncByteSink], stderr: Union[ByteSink, AsyncByteSink], **options: Unpack[FollowOptions],
    ) -> ObservationReply: ...

    @staticmethod
    async def stream(job_ref: str, **options: Unpack[FollowOptions]) -> ObservationReply: ...

class Backend:
    """Configured native backend with a class-level static-operation interface.

    Every backend implements ``stream(subject, **options)``. Session-bound
    backends receive an execution request and return authoritative status. Durable
    backends receive a job reference and return authoritative terminal facts;
    they also declare submit, status, cancel, recover and acknowledgement.
    Short operations are synchronous and exchange JSON-compatible values.
    ``follow(ref, stdout, stderr, **options)`` is asynchronous and borrows its
    sinks; cancelling it releases observation without cancelling execution.
    stream is asynchronous too, using interpreter streams at the SSH boundary.
    recover(key, request, submitted_at=...) returns a receipt, None when
    indeterminate, or an explicit unsupported reply. It never resubmits.
    Each instance owns validated immutable options and its actual capabilities.
    Static native operations remain methods of its class.
    The client supplies its transport and client resources.
    """

    name: str
    default_options: ClassVar[Tuple[Tuple[str, Optional[str]], ...]] = ()
    resolves_mpi_launcher = False
    execution_mode = "direct"
    _supports: ClassVar[frozenset[BackendCapability]] = frozenset()
    supports: frozenset[BackendCapability]
    options: Mapping[str, object]
    default_detached = False

    @classmethod
    def validate_options(cls, **options):
        """Normalize and validate option values without constructing a backend."""
        defaults = dict(cls.default_options)
        unexpected = options.keys() - defaults.keys()
        if unexpected:
            raise ValueError(f"Unknown {cls.name} backend options: {sorted(unexpected)}")
        defaults.update(options)
        if any(not isinstance(key, str) or not isinstance(value, (str, int, float, bool, type(None)))
               for key, value in defaults.items()):
            raise TypeError("Backend options require string keys and scalar JSON values")
        json.dumps(defaults, allow_nan=False)
        return defaults

    @classmethod
    def supports_options(cls, options):
        """Capabilities for validated options, without creating an execution backend."""
        return cls._supports

    @classmethod
    def reference_unavailable_reason(cls, capability, backend_id, *, stream_paths=()):
        """Additional backend-specific restrictions on a saved job reference.

        Pure client-side eligibility check; no target I/O or liveness assertion.
        Stream paths describe saved output available for reattachment.
        """
        return None

    def __init__(self, **options):
        """Keep backend configuration in one immutable, instance-owned place."""
        self.options = MappingProxyType(self.validate_options(**options))
        self.supports = self.supports_options(self.options)



__all__ = [
    "Backend", "BackendCapability", "DirectOperations", "ManagedOperations", "ByteSink", "AsyncByteSink", "ControlReader", "JobFailurePhase", "JobRef", "JobStatus",
    "ObservationUnavailable", "RecoveryDisposition", "RecoveryResult",
    "UnsupportedCapability", "SubmissionNotStarted", "job_status_from_facts", "decode_job_status",
]
