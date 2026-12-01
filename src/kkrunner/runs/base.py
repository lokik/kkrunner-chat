"""Backend-independent calculation execution contracts."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence, Any

from kkrunner.backends.contracts import SubmissionNotStarted as SubmissionNotStarted
from kkrunner.execution import FailurePhase, MpiSpec, RunState, validate_command
from kkrunner.files.manifest import FileManifest, FileMapping, FileSyncPolicy
from kkrunner.files.file_spec import sequence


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
    """A command, its file declarations and MPI configuration.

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
    files: FileManifest = FileManifest()
    mpi_argv: str | os.PathLike | Sequence[str | os.PathLike] | None = None
    mpi: MpiSpec | bool | int | str | Sequence[str] | None = MpiSpec()
    # The MPI command may have a different stdin contract from serial argv.
    # Generic executors preserve stdin unless the caller explicitly opts out.
    mpi_uses_stdin: bool = True

    directory: str = field(default=".", kw_only=True)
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
        directory = os.path.abspath(directory)
        input_files, output_files, cache_files = (tuple(sequence(values))
                                                   for values in (input_files, output_files, cache_files))

        def handle(value):
            return None if isinstance(value, (str, bytes, os.PathLike)) else value

        files = FileManifest.from_declarations(
            directory=directory, input_file=input_file, stdin=stdin, input_files=input_files,
            output_file=output_file, error_file=error_file, output_files=output_files,
            cache_files=cache_files, input_sync=input_sync, output_sync=output_sync,
        )
        return cls(argv, files=files, directory=directory, mapping=mapping,
                   mpi_argv=mpi_argv, mpi=mpi, mpi_uses_stdin=mpi_uses_stdin,
                   stdin=handle(stdin), stdout=handle(output_file), stderr=handle(error_file),
                   flush_handles=tuple(value for value in (input_file, *input_files, *output_files, *cache_files)
                                       if handle(value) is not None and not isinstance(value, int)))

    def __post_init__(self):
        mpi = MpiSpec(**self.mpi) if isinstance(self.mpi, dict) else MpiSpec.from_value(self.mpi)
        object.__setattr__(self, "mpi", mpi)
        if not isinstance(self.files, FileManifest):
            raise TypeError("ExecutionSpec.files must be a FileManifest")
        if not isinstance(self.mapping, FileMapping):
            raise TypeError("ExecutionSpec.mapping must be a FileMapping")
        if (self.files.mapping is not None or self.files.input_declarations is None
                or self.files.outputs.declarations is None):
            raise ValueError("ExecutionSpec requires unmapped file declarations")
        object.__setattr__(self, "directory", os.path.abspath(self.directory))
        if self.mapping.local_root is not None:
            root = os.path.join(os.getcwd(), os.path.expanduser(self.mapping.local_root))
            if root != self.mapping.local_root:
                object.__setattr__(self, "mapping", replace(self.mapping, local_root=root))
        from kkrunner.files.paths import file_path, normalized_local_path

        for handle, entry in ((self.stdin, self.files.stdin),
                              (self.stdout, self.files.outputs.stdout),
                              (self.stderr, self.files.outputs.stderr)):
            if handle is not None:
                path = file_path(handle, self.directory)
                if (None if path is None else normalized_local_path(path)) != (None if entry is None else entry.local_path):
                    raise ValueError("Live stream does not match the declared file role")
        if self.flush_handles:
            named = {entry.local_path for entry in self.files.namespace_entries() if not entry.is_pattern()}
            if any(normalized_local_path(file_path(handle, self.directory, required=True)) not in named
                   for handle in self.flush_handles):
                raise ValueError("Live file must belong to the declared file manifest")
        if self.mapping.shared_filesystem and (
                self.files.input_sync != "never" or self.files.output_sync != "never"):
            object.__setattr__(self, "files", replace(self.files, input_sync="never", output_sync="never"))
        if type(self.mpi_uses_stdin) is not bool:
            raise TypeError("mpi_uses_stdin must be bool")
        if self.argv is None:
            raise ValueError("ExecutionSpec requires a command (argv)")
        for name in ("argv", "mpi_argv"):
            value = getattr(self, name)
            if value is not None:
                argv = tuple(os.fspath(part) for part in sequence(value))
                validate_command(argv)
                object.__setattr__(self, name, argv)

    def require_named_files(self, files, *, allow_live_streams=False,
                            message="A named file or path is required"):
        """Require names for live streams that cannot cross the native boundary."""
        if not allow_live_streams:
            for value, entry in ((self.stdin, files.stdin), (self.stdout, files.outputs.stdout),
                                 (self.stderr, files.outputs.stderr)):
                if value is not None and (entry is None or entry.local_path is None):
                    raise ValueError(message)

    def to_request(self, directory, files, *, selected, backend_options, submission_key, detached):
        """Project the prepared namespace to the target operation's wire values.

        The selection is the staging map keyed by concrete target pathname.
        Live client resources and original local declarations never cross it.
        """
        from kkrunner.files.availability import protected_entries
        from kkrunner.files.paths import file_path, quote_pattern_root, reference_projector

        remote = directory.remote is not None
        project = reference_projector(directory, files, remote=remote)

        def path(entry):
            ref = project(entry)
            if ref is None or not isinstance(ref.path, str) or not ref.path:
                raise ValueError("Target file paths must be nonempty strings")
            return quote_pattern_root(ref.path, ref.pattern_root) if ref.pattern else ref.path

        if not isinstance(directory.target, str) or not directory.target:
            raise ValueError("Execution directory must be a nonempty string")
        if any(not isinstance(target, str) or not target for target in selected):
            raise ValueError("Selected target paths must be nonempty strings")
        mapped = {entry.local_path: target for target, entry in selected.items()} if remote else {}
        protected, patterns = dict.fromkeys(selected), {}
        for entry in protected_entries(files, cleanup=True):
            (patterns if entry.is_pattern() else protected)[path(entry)] = None

        def arguments(argv):
            return [mapped.get(file_path(arg, directory.local), arg) for arg in argv] if mapped else list(argv)

        primary, stdin = files.input, files.stdin
        stdout, stderr = files.outputs.stdout, files.outputs.stderr
        return {
            "backend_options": dict(backend_options),
            "submission_key": submission_key,
            "detached": detached,
            "argv": arguments(self.argv),
            "mpi_argv": None if self.mpi_argv is None else arguments(self.mpi_argv),
            "mpi_uses_stdin": self.mpi_uses_stdin,
            "mpi": self.mpi.to_dict(),
            "directory": directory.target,
            "input_file": None if primary is None else path(primary),
            "stdin": None if stdin is None else path(stdin),
            "output_file": None if stdout is None else path(stdout),
            "error_file": None if stderr is None else path(stderr),
            "protected_files": list(protected),
            "protected_patterns": list(patterns),
            "output_declarations": [[path(entry), entry.kind]
                                    for entry in (*files.outputs.entries, *files.outputs.uncollected)
                                    if entry is not stdout and entry is not stderr],
        }
