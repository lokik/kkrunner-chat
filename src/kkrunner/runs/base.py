"""Backend-independent calculation execution contracts."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence, Any

from kkrunner.backends.contracts import SubmissionNotStarted as SubmissionNotStarted
from kkrunner.execution import FailurePhase, MpiSpec, RunState
from kkrunner.files.plan import FilePlan, FileMapping, FileSyncPolicy, _sequence


@dataclass(frozen=True)
class ExecutionOutcome:
    """Confirmed native facts and the existing file snapshot at return time.

    The named input is selected once using its current identity. Stream paths
    are derived from captured versions, not from requested declarations.
    An inspection can omit stderr without altering the captured manifest.
    A nonterminal observation carries no file snapshot.
    """

    files: Optional[FilePlan] = None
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

    Path-valued file fields are resolved against the submission directory. For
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
    directory: str = field(default=".", kw_only=True)
    mapping: FileMapping = field(default=FileMapping(), kw_only=True)
    # Live I/O is launch-only, never part of a persisted file plan.
    stdin: Any = field(default=None, kw_only=True, repr=False)
    stdout: Any = field(default=None, kw_only=True, repr=False)
    stderr: Any = field(default=None, kw_only=True, repr=False)
    flush_handles: tuple = field(default=(), kw_only=True, repr=False)

    @classmethod
    def from_declarations(cls, argv, *, directory=".", mapping=FileMapping(),
                          input_file=None, stdin=None, input_files=(),
                          output_file=None, error_file=None, output_files=(), cache_files=(),
                          input_sync=FileSyncPolicy.CHANGED, output_sync=FileSyncPolicy.CHANGED,
                          mpi_argv=None, mpi=None, mpi_uses_stdin=True):
        """Build the canonical plan and retain only launch-time live resources."""
        directory = os.path.abspath(directory)
        input_files, output_files, cache_files = map(_sequence, (input_files, output_files, cache_files))

        def handle(value):
            return None if isinstance(value, (str, bytes, os.PathLike)) else value

        plan = FilePlan.from_declarations(
            directory=directory, input_file=input_file, stdin=stdin, input_files=input_files,
            output_file=output_file, error_file=error_file, output_files=output_files,
            cache_files=cache_files, input_sync=input_sync, output_sync=output_sync,
        )
        return cls(argv, file_plan=plan, directory=directory, mapping=mapping,
                   mpi_argv=mpi_argv, mpi=mpi, mpi_uses_stdin=mpi_uses_stdin,
                   stdin=handle(stdin), stdout=handle(output_file), stderr=handle(error_file),
                   flush_handles=tuple(value for value in (input_file, *input_files, *output_files, *cache_files)
                                       if handle(value) is not None and not isinstance(value, int)))

    def __post_init__(self):
        mpi = MpiSpec(**self.mpi) if isinstance(self.mpi, dict) else MpiSpec.from_value(self.mpi)
        object.__setattr__(self, "mpi", mpi)
        if not isinstance(self.file_plan, FilePlan):
            raise TypeError("ExecutionSpec.file_plan must be a FilePlan")
        if not isinstance(self.mapping, FileMapping):
            raise TypeError("ExecutionSpec.mapping must be a FileMapping")
        if self.file_plan.mapping is not None or self.file_plan.inputs_materialized or self.file_plan.outputs.materialized:
            raise ValueError("ExecutionSpec requires an unmapped declaration plan")
        object.__setattr__(self, "directory", os.path.abspath(self.directory))
        if self.mapping.local_root is not None:
            # Anchor a relative configuration without collapsing symlink/.. components.
            root = os.path.join(os.getcwd(), os.path.expanduser(self.mapping.local_root))
            if root != self.mapping.local_root:
                object.__setattr__(self, "mapping", replace(self.mapping, local_root=root))
        from kkrunner.files.paths import file_path, normalized_local_path

        def local_name(handle, *, required=False):
            path = file_path(handle, self.directory, required=required)
            return None if path is None else normalized_local_path(path)

        for handle, entry in ((self.stdin, self.file_plan.stdin),
                              (self.stdout, self.file_plan.outputs.stdout),
                              (self.stderr, self.file_plan.outputs.stderr)):
            if handle is not None and local_name(handle) != (None if entry is None else entry.local_path):
                raise ValueError("Live stream does not match the declared file role")
        if self.flush_handles:
            named = {entry.local_path for entry in self.file_plan.namespace_entries() if not entry.is_pattern()}
            if any(local_name(handle, required=True) not in named for handle in self.flush_handles):
                raise ValueError("Live file must belong to the declared file plan")
        if self.mapping.shared_filesystem and (
                self.file_plan.input_sync != "never" or self.file_plan.output_sync != "never"):
            object.__setattr__(self, "file_plan", replace(self.file_plan, input_sync="never", output_sync="never"))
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
