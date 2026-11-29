"""Prepare an execution command for an independently invoked target operation.

ExecutionSpec is the immutable client declaration, which may contain live file
handles. A target command may only receive names in the target filesystem.
Mapping from local to remote paths is supplied by the FileSession, never
guessed from the file handle's local .name.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from typing import Callable

from kkrunner.files.manifest import FileManifest


def command_request(spec, transform=list):
    """Project client command intent to target-only JSON execution fields."""
    spec.require_complete()
    return {
        "argv": transform(spec.argv),
        "mpi_argv": None if spec.mpi_argv is None else transform(spec.mpi_argv),
        "mpi_uses_stdin": spec.mpi_uses_stdin,
        "mpi": asdict(spec.mpi),
    }


def execution_request(spec, *, directory=None, map_path: Callable | None = None,
                      manifest=None, allow_live_streams=False):
    """Materialize a JSON-safe target request without mutating *spec*.

    For remote execution, *map_path* must resolve each local pathname to the
    staged target path. Without a mapping the request is local-only.
    The existing manifest, when supplied, owns all file declaration semantics.
    Only a local in-process invocation may use unnamed live streams.
    """
    spec.require_complete()
    target_dir = os.fspath(spec.directory if directory is None else directory)
    if not target_dir:
        raise ValueError("Execution directory must not be empty")
    files = FileManifest.from_spec(spec) if manifest is None else manifest
    local_directory = os.path.abspath(spec.directory)
    local = map_path is None and (directory is None or target_dir in (spec.directory, local_directory))
    if not local and map_path is None and files.entries:
        raise ValueError("A target path mapping is required for remote file declarations")
    if local:
        target_dir = local_directory

    for value, entry, live in (
        (spec.input_file, files.input, False),
        (spec.stdin, files.stdin, allow_live_streams),
        (spec.output_file, files.stdout, allow_live_streams),
        (spec.error_file, files.stderr, allow_live_streams),
    ):
        if value is not None and (entry is None or entry.local_path is None):
            if not (live and local):
                raise ValueError("A named file or path is required")

    def path(entry):
        if entry is None:
            return None
        name = os.fsdecode(entry.local_path)
        if map_path is not None:
            name = map_path(name)
        if not isinstance(name, (str, os.PathLike)):
            raise TypeError("File mapping must return a target pathname")
        return os.fspath(name)

    return target_request(spec, target_dir, files, path=path)


def target_request(spec, directory, files, *, path, staged_paths=None, transform=list):
    """Project manifest roles to the wire request using the selected target paths."""
    caches = tuple(cache.file for cache in files.caches)
    protected = list(staged_paths) if staged_paths is not None else []
    protected.extend(path(entry) for entry in (*files.inputs, *caches) if not files.is_pattern(entry))
    # Staged input patterns already contribute exact members. Cache patterns
    # also protect pre-existing target-side files that were not uploaded.
    patterns = (*files.inputs, *caches) if staged_paths is None else caches
    request = {
        **command_request(spec, transform),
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
    import json
    # Validate before contacting a target, not after a possibly accepted submit.
    return json.loads(json.dumps(request, allow_nan=False))
