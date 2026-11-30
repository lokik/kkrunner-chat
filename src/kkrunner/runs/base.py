"""Backend-independent calculation execution contracts."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from kkrunner.backends.contracts import SubmissionNotStarted as SubmissionNotStarted
from kkrunner.execution import FailurePhase, MpiSpec, RunState
from kkrunner.files.plan import FilePlan, _sequence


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


@dataclass(frozen=True)
class ExecutionSpec:
    """A command, its file plan and MPI configuration.

    A single string or path is one command argument or file declaration;
    it is never split into shell words. MPI accepts the shortcuts understood
    by MpiSpec.from_value().

    Path-valued file fields are resolved relative to ``file_plan.directory``. For
    example, ``output_file="stdout.txt"`` saves stdout in that working directory.
    ``input_file`` identifies the main input for tracking and transfer;
    ``stdin`` selects the file connected to the process's standard input.
    Declaring an input file does not add its name to ``argv`` or redirect stdin.

    A specification describes a new submission; restored runs do not have one.
    """

    argv: str | os.PathLike | Sequence[str | os.PathLike]
    file_plan: FilePlan = FilePlan()
    mpi_argv: str | os.PathLike | Sequence[str | os.PathLike] | None = None
    mpi: MpiSpec | bool | int | str | Sequence[str] | None = MpiSpec()
    # The MPI command may have a different stdin contract from serial argv.
    # Generic executors preserve stdin unless the caller explicitly opts out.
    mpi_uses_stdin: bool = True

    def __post_init__(self):
        mpi = MpiSpec(**self.mpi) if isinstance(self.mpi, dict) else MpiSpec.from_value(self.mpi)
        object.__setattr__(self, "mpi", mpi)
        if not isinstance(self.file_plan, FilePlan):
            raise TypeError("ExecutionSpec.file_plan must be a FilePlan")
        if type(self.mpi_uses_stdin) is not bool:
            raise TypeError("mpi_uses_stdin must be bool")
        if self.argv is None:
            raise ValueError("ExecutionSpec requires a command (argv)")
        object.__setattr__(self, "argv", tuple(os.fspath(value) for value in _sequence(self.argv)))
        if self.mpi_argv is not None:
            object.__setattr__(
                self,
                "mpi_argv",
                tuple(os.fspath(value) for value in _sequence(self.mpi_argv)),
            )
