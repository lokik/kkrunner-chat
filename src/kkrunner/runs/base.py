"""Backend-independent calculation execution contracts."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional, Sequence, TYPE_CHECKING

from kkrunner.backends.contracts import SubmissionNotStarted as SubmissionNotStarted
from kkrunner.execution import FailurePhase, MpiSpec, RunState
from kkrunner.files.plan import FilePlan, _sequence

if TYPE_CHECKING:
    from kkrunner.files.manifest import FileManifest


@dataclass(frozen=True)
class ExecutionOutcome:
    """Confirmed native facts and the existing file snapshot at return time.

    The named input is selected once using its current identity. Stream paths
    are derived from captured versions, not from requested declarations.
    An inspection can omit stderr without altering the captured manifest.
    A nonterminal observation carries no file snapshot.
    """

    files: Optional[FileManifest] = None
    input_file: Optional[str] = None
    return_code: Optional[int] = None
    state: RunState = RunState.UNKNOWN
    include_error: bool = field(default=True, kw_only=True)

    @property
    def output_file(self):
        entry = self.files.outputs.stdout if self.files is not None else None
        return entry.local_path if entry is not None and entry.version is not None else None

    @property
    def error_file(self):
        entry = self.files.outputs.stderr if self.files is not None and self.include_error else None
        return entry.local_path if entry is not None and entry.version is not None else None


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
