"""Prepare an execution command for an independently invoked target operation.

ExecutionSpec is the immutable client declaration, which may contain live file
handles. A target command may only receive names in the target filesystem.
Mapping from local to remote paths is supplied by staging, never
guessed from the file handle's local .name.
"""

from __future__ import annotations

import json
import os

from kkrunner.files.paths import file_path, quote_pattern_root


def require_named_files(plan, files, *, allow_live_streams=False,
                        message="A named file or path is required"):
    """Validate the named-file boundary, optionally permitting live local streams."""
    for value, entry, live in (
        (plan.input_file, files.input, False),
        (plan.stdin, files.stdin, allow_live_streams),
        (plan.output_file, files.outputs.stdout, allow_live_streams),
        (plan.error_file, files.outputs.stderr, allow_live_streams),
    ):
        if value is not None and not live and (entry is None or entry.local_path is None):
            raise ValueError(message)


def target_request(spec, directory, files, *, selected_entries):
    """Project validated manifest roles using the prepared directory and selected paths."""

    mapping = files.mapping
    root = None if mapping is None else mapping.local_root if directory.remote is None else mapping.remote_root

    def path(entry):
        name = os.fsdecode(entry.local_path) if directory.remote is None else entry.remote_path
        return quote_pattern_root(name, root) if entry.is_pattern() else name

    primary, stdin = files.input, files.stdin
    stdout, stderr = files.outputs.stdout, files.outputs.stderr
    protected, staged, patterns = {}, {}, {}
    # Use the concrete materialization directly for both cleanup and argument
    # mapping. Cache declarations still protect target-side files not staged.
    for entry in selected_entries:
        target = path(entry)
        protected[target] = None
        if directory.remote is not None:
            staged[entry.local_path] = target
    for entry in files.inputs:
        # Keep literal declarations protected even if no input was staged.
        if entry is not primary and entry is not stdin and not entry.is_pattern():
            protected[path(entry)] = None
    for entry in files.outputs.caches:
        (patterns if entry.is_pattern() else protected)[path(entry)] = None

    def arguments(argv):
        if not staged:
            return list(argv)
        return [staged.get(file_path(arg, directory.local), arg) for arg in argv]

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
        "output_declarations": [[path(entry), entry.kind] for entry in files.outputs.entries
                                if entry is not stdout and entry is not stderr],
    }
    # Validate before contacting a target, without decoding the request again.
    json.dumps(request, allow_nan=False)
    return request


def local_call_io(plan, directory, detached=False):
    """Borrow native local streams directly from the immutable declaration."""
    files = {
        kind: value for kind, value in (("out", plan.output_file), ("err", plan.error_file))
        if value is not None and not isinstance(value, (str, bytes, os.PathLike))
    }
    if detached:
        for value in files.values():
            file_path(value, directory.local, required=True)
            try:
                os.fstat(value.fileno())
            except (AttributeError, OSError, ValueError, TypeError) as exc:
                raise ValueError("Detached output requires a named file with a file descriptor") from exc
    stdin = plan.stdin
    if isinstance(stdin, (str, bytes, os.PathLike)):
        stdin = None
    return files, stdin
