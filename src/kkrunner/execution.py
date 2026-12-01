"""Shared execution values with no client, transport or persistence dependencies."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

from kkrunner.support.decorators import portable


class MpiNotFoundWarning(UserWarning):
    """MPI autodetection allowed execution to fall back to the serial command."""


class RunState(str, Enum):
    """Native execution state, independent of client file processing."""

    NEW = "new"
    SUBMITTING = "submitting"
    QUEUED = "queued"
    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"

    @property
    def is_terminal(self):
        """Whether this run is finished, failed or cancelled (not UNKNOWN)."""
        return self in (RunState.FINISHED, RunState.FAILED, RunState.CANCELLED)


def merge_terminal_outcome(current, code, observed, observed_code):
    """Refine a confirmed exit without erasing stronger native evidence.

    A liveness-only FINISHED may acquire the real outcome later. Confirmed
    cancellation is retained when the actual exit code arrives.
    """
    if not observed.is_terminal or code is not None:
        return current, code
    if current == RunState.CANCELLED:
        return current, observed_code
    if observed == RunState.CANCELLED or (
        current == RunState.FINISHED and observed_code is not None
    ):
        return observed, observed_code
    return current, observed_code if current == observed else code


class RunFileState(str, Enum):
    """Client file ownership and processing, independent of execution."""

    NEW = "new"
    PREPROCESSING = "preprocessing"
    WAITING = "waiting"
    # The producer has published its final output decision. Resolve the file set.
    DISCOVERING = "discovering"
    # The selected file set has been committed; no more expansion is permitted.
    COLLECTING = "collecting"
    READY = "ready"
    POSTPROCESSING = "postprocessing"
    POSTPROCESSED = "postprocessed"
    DONE = "done"
    FAILED = "failed"

    @property
    def is_terminal(self):
        return self in (self.POSTPROCESSED, self.DONE, self.FAILED)

    @property
    def is_finalizing(self):
        return self in (self.DISCOVERING, self.COLLECTING)


class FailurePhase(str, Enum):
    """Diagnostic phase of native execution or client file failure."""

    PREPROCESSING = "preprocessing"
    SUBMISSION = "submission"
    LAUNCH = "launch"
    EXECUTION = "execution"
    FILES = "files"
    OUTPUT = "output"
    DISCOVERY = "discovery"
    DOWNLOAD = "download"
    POSTPROCESSING = "postprocessing"


NO_EXECUTION_FAILURES = frozenset((
    FailurePhase.PREPROCESSING, FailurePhase.SUBMISSION, FailurePhase.LAUNCH,
))


@dataclass(frozen=True)
class ExecutionStatus:
    """Execution facts and live output publication, independent of job identity."""

    state: RunState
    return_code: Optional[int] = None
    failure_phase: Optional[FailurePhase] = None
    message: Optional[str] = None
    # True: pending publication; False: final decision; None: unobserved.
    output_pending: Optional[bool] = False
    file_error: Optional[str] = None

    def __post_init__(self):
        state = RunState(self.state)
        object.__setattr__(self, "state", state)
        if (self.output_pending is not None and type(self.output_pending) is not bool
                or self.output_pending is not False and not state.is_terminal):
            raise ValueError("Pending or unobserved output requires a confirmed native exit")
        if self.message is not None and not isinstance(self.message, str):
            raise TypeError("ExecutionStatus.message must be a string or None")
        if self.file_error is not None and not isinstance(self.file_error, str):
            raise TypeError("file_error must be a string or None")
        if self.failure_phase is not None and not isinstance(self.failure_phase, FailurePhase):
            object.__setattr__(self, "failure_phase", FailurePhase(self.failure_phase))
        if self.return_code is not None and type(self.return_code) is not int:
            raise TypeError("ExecutionStatus.return_code must be an integer or None")

    @property
    def publication_observed(self):
        """Whether this reply supplies a final publication decision or error."""
        return self.output_pending is False and (self.state.is_terminal or self.file_error is not None)


@portable
def validate_command(argv):
    """Validate a normalized command sequence without copying it."""
    if not isinstance(argv, (list, tuple)) or any(not isinstance(arg, str) for arg in argv):
        raise TypeError("Execution commands must be lists or tuples of strings")
    if not argv or not argv[0]:
        raise ValueError("Execution commands must not be empty")


@portable
def validate_mpi_options(required=False, autodetect=False, launcher=(), process_count=None, warning=True):
    """Validate the same MPI semantics in a declaration and a native request."""
    for name, value in (("required", required), ("autodetect", autodetect), ("warning", warning)):
        if type(value) is not bool:
            raise TypeError(f"MPI {name} must be bool")
    if not isinstance(launcher, (list, tuple)) or any(not isinstance(part, str) or not part for part in launcher):
        raise ValueError("MPI launcher must contain nonempty strings")
    if process_count is not None and type(process_count) is not int:
        raise TypeError("process_count must be an integer")
    if process_count is not None and process_count < 1:
        raise ValueError("process_count must be positive")
    if launcher and autodetect:
        raise ValueError("explicit MPI launcher cannot be combined with autodetection")
    if launcher and not required:
        raise ValueError("explicit MPI launcher must be required")
    if required and not autodetect and not launcher:
        raise ValueError("required MPI needs autodetection or an explicit launcher")
    if not (required or autodetect) and process_count is not None:
        raise ValueError("process_count requires MPI")


@dataclass(frozen=True)
class MpiSpec:
    """Portable MPI launch semantics independent of the execution host."""

    required: bool = False
    autodetect: bool = False
    launcher: Tuple[str, ...] = ()
    process_count: Optional[int] = None
    warning: bool = True

    def __post_init__(self):
        launcher = (self.launcher,) if isinstance(self.launcher, (str, os.PathLike)) else self.launcher
        launcher = tuple(os.fspath(part) for part in launcher)
        validate_mpi_options(self.required, self.autodetect, launcher, self.process_count, self.warning)
        object.__setattr__(self, "launcher", launcher)

    def to_dict(self):
        """Return the JSON-native MPI request, with a fresh launcher list."""
        return {
            "required": self.required,
            "autodetect": self.autodetect,
            "launcher": list(self.launcher),
            "process_count": self.process_count,
            "warning": self.warning,
        }

    @classmethod
    def from_value(cls, mpi, *, process_count=None, warning=True):
        if isinstance(mpi, cls):
            if process_count is not None or warning is not True:
                raise ValueError("MPI options cannot override an existing MpiSpec")
            return mpi
        if mpi is None or mpi is False:
            if process_count is not None:
                raise ValueError("process_count requires MPI")
            return cls(warning=warning)
        if isinstance(mpi, int):
            if mpi is not True:
                if process_count is not None:
                    raise ValueError("MPI process count was specified twice")
                process_count = mpi
            return cls(
                required=True,
                autodetect=True,
                process_count=process_count,
                warning=warning,
            )
        if mpi == "auto":
            return cls(
                autodetect=True,
                process_count=process_count,
                warning=warning,
            )
        return cls(
            required=True,
            launcher=mpi,
            process_count=process_count,
            warning=warning,
        )

    @property
    def requested(self) -> bool:
        return self.required or self.autodetect
