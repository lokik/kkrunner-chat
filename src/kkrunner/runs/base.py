"""Backend-independent calculation execution contracts."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Optional, Any

from kkrunner.backends.contracts import SubmissionNotStarted as SubmissionNotStarted
from kkrunner.execution import FailurePhase, MpiSpec, RunState, validate_command
from kkrunner.files.manifest import FileManifest, FileMapping, FileSyncPolicy
from kkrunner.files.operations import FileOperations
from kkrunner.files.file_spec import sequence
from kkrunner.files.paths import file_path, normalized_local_path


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
    # Pre-read observations are shared only during the processor call.
    file_operations: FileOperations | None = field(default=None, compare=False, repr=False, kw_only=True)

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
    """A command, its file declarations and MPI configuration.

    Use from_declarations() to interpret user parameters. The constructor
    accepts the resulting typed values, including an absolute working directory.
    A single string or path is never split into shell words.

    Path-valued file fields are resolved relative to ``directory``. For
    example, ``output_file="stdout.txt"`` saves stdout in that working directory.
    ``input_file`` identifies the main input for tracking and transfer;
    ``stdin`` selects the file connected to the process's standard input.
    Declaring an input file does not add its name to ``argv`` or redirect stdin.

    A specification describes a new submission; restored runs do not have one.
    """

    argv: tuple[str, ...]
    files: FileManifest = FileManifest()
    mpi_argv: tuple[str, ...] | None = None
    mpi: MpiSpec = MpiSpec()
    # The MPI command may have a different stdin contract from serial argv.
    # Generic executors preserve stdin unless the caller explicitly opts out.
    mpi_uses_stdin: bool = True

    directory: str = field(kw_only=True)
    mapping: FileMapping = field(default=FileMapping(), kw_only=True)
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
        """Create one canonical declaration manifest; retain live resources separately."""
        if not isinstance(mapping, FileMapping):
            raise TypeError("ExecutionSpec.mapping must be a FileMapping")
        if type(mpi_uses_stdin) is not bool:
            raise TypeError("mpi_uses_stdin must be bool")
        if argv is None:
            raise ValueError("ExecutionSpec requires a command (argv)")

        def command(value):
            parts = tuple(os.fspath(part) for part in sequence(value))
            validate_command(parts)
            return parts

        directory = normalized_local_path(directory)
        if mapping.local_root is not None:
            root = os.path.join(os.getcwd(), os.path.expanduser(mapping.local_root))
            if root != mapping.local_root:
                mapping = replace(mapping, local_root=root)
        mpi = MpiSpec(**mpi) if isinstance(mpi, dict) else MpiSpec.from_value(mpi)
        input_files, output_files, cache_files = (tuple(sequence(values))
                                                   for values in (input_files, output_files, cache_files))

        def handle(value):
            return None if isinstance(value, (str, bytes, os.PathLike)) else value

        files = FileManifest.from_declarations(
            directory=directory, input_file=input_file, stdin=stdin, input_files=input_files,
            output_file=output_file, error_file=error_file, output_files=output_files,
            cache_files=cache_files, input_sync=input_sync, output_sync=output_sync,
        )
        return cls(command(argv), files=files, directory=directory, mapping=mapping,
                   mpi_argv=None if mpi_argv is None else command(mpi_argv), mpi=mpi,
                   mpi_uses_stdin=mpi_uses_stdin,
                   stdin=handle(stdin), stdout=handle(output_file), stderr=handle(error_file),
                   flush_handles=tuple(value for value in (input_file, *input_files, *output_files, *cache_files)
                                       if handle(value) is not None and not isinstance(value, int)))

    def require_named_files(self, *, message="A named file or path is required"):
        """Require names for live streams that cannot cross the native boundary."""
        for value, entry in ((self.stdin, self.files.stdin), (self.stdout, self.files.outputs.stdout),
                             (self.stderr, self.files.outputs.stderr)):
            if value is not None and (entry is None or entry.local_path is None):
                raise ValueError(message)

    def to_request(self, record, *, selected):
        """Project the prepared namespace to the target operation's wire values.

        The selection is the staging map keyed by concrete target pathname.
        Live client resources and original local declarations never cross it.
        """
        from kkrunner.files.paths import quote_pattern_root

        execution, files = record.execution, record.files
        directory = execution.directory
        remote = directory.remote is not None
        root = None if files.mapping is None else files.mapping.remote_root if remote else files.mapping.local_root

        def path(entry):
            name = entry.remote_path if remote else entry.local_path
            if name is None:
                raise ValueError("Target file paths must be nonempty strings")
            return quote_pattern_root(name, root) if entry.is_pattern() else name

        mapped = {entry.local_path: target for target, entry in selected.items()} if remote else {}
        protected = {(target, False): entry.kind for target, entry in selected.items()}
        for entry in (*(entry for entry in files.inputs if not entry.is_pattern()), *files.outputs.caches):
            protected[path(entry), entry.is_pattern()] = entry.kind

        def arguments(argv):
            return [mapped.get(file_path(arg, directory.local), arg) for arg in argv] if mapped else list(argv)

        stdin = files.stdin
        stdout, stderr = files.outputs.stdout, files.outputs.stderr
        return {
            "backend_options": dict(execution.backend.options),
            "submission_key": execution.submission_key,
            "detached": record.detached,
            "argv": arguments(self.argv),
            "mpi_argv": None if self.mpi_argv is None else arguments(self.mpi_argv),
            "mpi_uses_stdin": self.mpi_uses_stdin,
            "mpi": self.mpi.to_dict(),
            "directory": directory.target,
            "stdin": None if stdin is None else path(stdin),
            "output_file": None if stdout is None else path(stdout),
            "error_file": None if stderr is None else path(stderr),
            "protected_declarations": [[name, kind] for (name, _), kind in protected.items()],
            "output_declarations": [[path(entry), entry.kind]
                                    for entry in (*files.outputs.entries, *files.outputs.uncollected)
                                    if entry is not stdout and entry is not stderr],
        }
