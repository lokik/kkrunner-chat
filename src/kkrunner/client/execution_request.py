"""Prepare an execution command for an independently invoked target operation.

ExecutionSpec is the immutable client declaration, which may contain live file
handles. A target command may only receive names in the target filesystem.
Mapping from local to remote paths is supplied by staging, never
guessed from the file handle's local .name.
"""

from __future__ import annotations

import json

from kkrunner.files.availability import protected_entries
from kkrunner.files.paths import file_path, quote_pattern_root, reference_projector


def require_named_files(spec, files, *, allow_live_streams=False,
                        message="A named file or path is required"):
    """Require names for live streams that cannot cross the native boundary."""
    if allow_live_streams:
        return
    for value, entry in ((spec.stdin, files.stdin), (spec.stdout, files.outputs.stdout),
                         (spec.stderr, files.outputs.stderr)):
        if value is not None and (entry is None or entry.local_path is None):
            raise ValueError(message)


def target_request(spec, directory, files, *, selected_entries):
    """Project validated manifest roles using the prepared directory and selected paths."""

    remote = directory.remote is not None
    project = reference_projector(directory, files, remote=remote)

    def path(entry):
        ref = project(entry)
        return quote_pattern_root(ref.path, ref.pattern_root) if ref.pattern else ref.path

    primary, stdin = files.input, files.stdin
    stdout, stderr = files.outputs.stdout, files.outputs.stderr
    # The selection may be a one-shot iterable. Only its concrete members
    # may rewrite command arguments, not additional protected declarations.
    selected_entries = tuple(selected_entries)
    mapped_arguments = {entry.local_path: path(entry) for entry in selected_entries} if remote else {}
    protected, patterns = {}, {}
    for entry in protected_entries(files, selected_entries=selected_entries):
        (patterns if entry.is_pattern() else protected)[path(entry)] = None

    def arguments(argv):
        if not mapped_arguments:
            return list(argv)
        return [mapped_arguments.get(file_path(arg, directory.local), arg) for arg in argv]

    request = {
        "argv": arguments(spec.argv),
        "mpi_argv": None if spec.mpi_argv is None else arguments(spec.mpi_argv),
        "mpi_uses_stdin": spec.mpi_uses_stdin,
        "mpi": spec.mpi.to_dict(),
        "directory": directory.target,
        "input_file": None if primary is None else path(primary),
        "stdin": None if stdin is None else path(stdin),
        "output_file": None if stdout is None else path(stdout),
        "error_file": None if stderr is None else path(stderr),
        "protected_files": list(protected),
        "protected_patterns": list(patterns),
        "output_declarations": [[path(entry), entry.kind] for entry in (*files.outputs.entries, *files.outputs.uncollected)
                                if entry is not stdout and entry is not stderr],
    }
    # Validate before contacting a target, without decoding the request again.
    json.dumps(request, allow_nan=False)
    return request
