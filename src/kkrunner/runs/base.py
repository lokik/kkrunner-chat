"""Backend-independent calculation execution contracts."""

from __future__ import annotations

import os
from dataclasses import dataclass
from threading import Lock
from typing import Any, Optional, Sequence

from kkrunner.backends.contracts import SubmissionNotStarted as SubmissionNotStarted
from kkrunner.client.staging import StagingSpec
from kkrunner.execution import FailurePhase, MpiSpec, RunState
from kkrunner.files.streams import _close_distinct


@dataclass
class ExecutionOutcome:
    """Raw execution facts available before task-specific interpretation."""

    output_file: Any = None
    input_file: Any = None
    error_file: Any = None
    return_code: Optional[int] = None
    state: RunState = RunState.UNKNOWN

    @classmethod
    def from_files(cls, files, status):
        """Project the named files and native execution facts."""
        output, error = files.stream_paths()
        return cls(input_file=files.input_file, output_file=output, error_file=error,
                   return_code=status.return_code, state=status.state)


class ExecutionResources:
    """Application resources with idempotent close() transferred to a Run.

    Ordinary resources can be closed when observation ends. Applications whose
    cleanup deletes working files must supply a detach callback that closes
    client handles but leaves the working files intact. Durable runs use this
    non-destructive release even on completion so historical files survive.
    """

    def __init__(self, *resources, on_detach=None):
        self._resources = tuple(resources)
        self._on_detach = on_detach
        self._lock = Lock()

    @property
    def closed(self):
        with self._lock:
            return self._resources is None

    def close(self, *, suppress_errors=False, detach=False):
        with self._lock:
            resources, self._resources = self._resources, None
            if resources is None:
                return
            on_detach, self._on_detach = self._on_detach, None

        if detach and on_detach is not None:
            try:
                on_detach()
            except BaseException:
                if not suppress_errors:
                    raise
        else:
            _close_distinct(resources, suppress_errors=suppress_errors)


def _pathlike(value):
    from kkrunner.files.task_file import TaskFile

    if isinstance(value, TaskFile):
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    return value


def _sequence(value):
    """Treat a single path or argument as one item, not an iterable of characters."""
    return (value,) if isinstance(value, (str, os.PathLike)) else tuple(value)


@dataclass(frozen=True)
class ExecutionSpec:
    """Client declaration of a command, files, MPI and staging policy.

    A single string or path is one command argument or file declaration;
    it is never split into shell words. MPI accepts the shortcuts understood
    by MpiSpec.from_value().

    Path-valued file fields are resolved relative to ``directory``. For
    example, ``output_file="stdout.txt"`` saves stdout in that working directory.
    ``input_file`` identifies the main input for tracking and transfer;
    ``stdin`` selects the file connected to the process's standard input.
    Declaring an input file does not add its name to ``argv`` or redirect stdin.

    A specification describes a new submission; restored runs do not have one.
    """

    argv: str | os.PathLike | Sequence[str | os.PathLike]
    input_file: Any = None
    output_file: Any = None
    directory: str = "."
    stdin: Any = None
    error_file: Any = None
    input_files: str | os.PathLike | Sequence[Any] = ()
    output_files: str | os.PathLike | Sequence[Any] = ()
    cache_files: str | os.PathLike | Sequence[Any] = ()
    mpi_argv: str | os.PathLike | Sequence[str | os.PathLike] | None = None
    mpi: MpiSpec | bool | int | str | Sequence[str] | None = MpiSpec()
    staging: StagingSpec = StagingSpec()
    # The MPI command may have a different stdin contract from serial argv.
    # Generic executors preserve stdin unless the caller explicitly opts out.
    mpi_uses_stdin: bool = True

    def __post_init__(self):
        mpi = MpiSpec(**self.mpi) if isinstance(self.mpi, dict) else MpiSpec.from_value(self.mpi)
        object.__setattr__(self, "mpi", mpi)
        staging = StagingSpec(**self.staging) if isinstance(self.staging, dict) else self.staging
        if not isinstance(staging, StagingSpec):
            raise TypeError("ExecutionSpec.staging must be a StagingSpec")
        object.__setattr__(self, "staging", staging)
        if type(self.mpi_uses_stdin) is not bool:
            raise TypeError("mpi_uses_stdin must be bool")
        object.__setattr__(self, "directory", os.fspath(self.directory))
        for name in ("input_file", "output_file", "stdin", "error_file"):
            object.__setattr__(self, name, _pathlike(getattr(self, name)))
        for name in ("input_files", "output_files", "cache_files"):
            object.__setattr__(
                self,
                name,
                tuple(_pathlike(value) for value in _sequence(getattr(self, name))),
            )
        if self.argv is None:
            raise ValueError("ExecutionSpec requires a command (argv)")
        object.__setattr__(self, "argv", tuple(os.fspath(value) for value in _sequence(self.argv)))
        if self.mpi_argv is not None:
            object.__setattr__(
                self,
                "mpi_argv",
                tuple(os.fspath(value) for value in _sequence(self.mpi_argv)),
            )
