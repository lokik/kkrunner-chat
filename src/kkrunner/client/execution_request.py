"""Prepare an execution command for an independently invoked target operation.

ExecutionSpec is the immutable client declaration, which may contain live file
handles. A target command may only receive names in the target filesystem.
Mapping from local to remote paths is supplied by the FileSession, never
guessed from the file handle's local .name.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict

from kkrunner.files.paths import file_path


def local_request(spec, directory, files, *, allow_live_streams=False):
    """Build the local request using the already resolved file manifest."""
    for value, entry, live in (
        (spec.input_file, files.input, False),
        (spec.stdin, files.stdin, allow_live_streams),
        (spec.output_file, files.stdout, allow_live_streams),
        (spec.error_file, files.stderr, allow_live_streams),
    ):
        if value is not None and (entry is None or entry.local_path is None):
            if not live:
                raise ValueError("A named file or path is required")

    return target_request(spec, directory, files, path=lambda entry: os.fsdecode(entry.local_path))


def target_request(spec, directory, files, *, path, staged_paths=None):
    """Project manifest roles to the wire request using the selected target paths."""
    caches = tuple(cache.file for cache in files.caches)
    protected = list(staged_paths) if staged_paths is not None else []
    protected.extend(path(entry) for entry in (*files.inputs, *caches) if not files.is_pattern(entry))
    # Staged input patterns already contribute exact members. Cache patterns
    # also protect pre-existing target-side files that were not uploaded.
    patterns = (*files.inputs, *caches) if staged_paths is None else caches
    staged = {source: target for target, source in (staged_paths or {}).items()}

    def arguments(argv):
        if not staged:
            return list(argv)
        return [staged.get(file_path(arg, spec.directory), arg) for arg in argv]

    mpi = asdict(spec.mpi)
    mpi["launcher"] = list(mpi["launcher"])
    request = {
        "argv": arguments(spec.argv),
        "mpi_argv": None if spec.mpi_argv is None else arguments(spec.mpi_argv),
        "mpi_uses_stdin": spec.mpi_uses_stdin,
        "mpi": mpi,
        "directory": directory,
        "input_file": None if files.input is None else path(files.input),
        "stdin": None if files.stdin is None else path(files.stdin),
        "output_file": None if files.stdout is None else path(files.stdout),
        "error_file": None if files.stderr is None else path(files.stderr),
        "protected_files": list(dict.fromkeys(protected)),
        "protected_patterns": list(dict.fromkeys(path(entry) for entry in patterns if files.is_pattern(entry))),
        "output_files": [path(entry) for entry in files.outputs],
        "output_directories": [path(entry) for entry in files.outputs if entry.kind == "directory"],
    }
    # Validate before contacting a target, without decoding the request again.
    json.dumps(request, allow_nan=False)
    return request
