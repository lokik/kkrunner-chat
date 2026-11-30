"""Observational copies of files still being written by a producer."""

from contextlib import contextmanager
import os
from pathlib import Path
from kkrunner.support.decorators import depends_on, portable
from kkrunner.files.staging import staged_local_file

from kkrunner.files.manifest import FileEntry
from kkrunner.files.paths import (
    declaration_matches, file_path, has_file_magic, local_path_identities,
    open_regular_file, path_matches,
)


def matching_file(manifest, path):
    """Find a declared concrete output, stream or cache without mutating the manifest."""
    path = os.path.abspath(os.fspath(path))
    # A name containing glob syntax can only select a recorded literal file.
    literal_only = has_file_magic(path)
    patterns = {}
    for kind, entries in manifest.outputs.result_groups():
        for entry in entries:
            declared = os.path.abspath(entry.local_path)
            if not entry.is_pattern():
                if declared == path:
                    return entry
            elif not literal_only and kind not in patterns and path_matches(path, declared):
                patterns[kind] = entry

    # Exact entries in either role win. Only then consult the protected
    # namespace, once for all output patterns; cache patterns are exempt.
    output = patterns.get("output")
    if output is not None and not manifest.output_excluded(path):
        return output
    return patterns.get("cache")


def snapshot_request(manifest, directory, file, destination):
    """Resolve one observational copy against its declaration and destination."""
    selected = file.local_path if isinstance(file, FileEntry) else file
    path = file_path(selected, directory, required=True)
    if path is None:
        raise ValueError("Snapshot requires one concrete file, not a wildcard")
    entry = matching_file(manifest, path)
    if has_file_magic(path) and (entry is None or entry.is_pattern()):
        raise ValueError("Snapshot requires one concrete file, not a wildcard")
    if entry is None:
        raise ValueError(f"File is not a declared output or cache: {path}")
    if destination is not None:
        destination = check_destination(manifest, path, destination)
    return path, entry, destination


@contextmanager
def snapshot_destination(destination):
    """Publish a copy atomically without overwriting the existing file on failure."""
    with staged_local_file(destination) as temporary:
        with temporary.open("wb") as output:
            yield output


def check_destination(manifest, source, destination):
    """Reject destinations in the run's declared file namespace."""
    targets = local_path_identities(destination)
    if os.path.realpath(source) in targets:
        raise ValueError("Snapshot destination overlaps a declared file")
    for entry in manifest.namespace_entries():
        if entry.local_path is None:
            continue
        pattern = entry.is_pattern()
        for identity in local_path_identities(entry.local_path):
            if any(declaration_matches(candidate, identity, pattern=pattern,
                                       directory=entry.kind in ("directory", "tree"), include_hidden=True) for candidate in targets):
                raise ValueError("Snapshot destination overlaps a declared file")
    return Path(destination)


@portable
@depends_on(open_regular_file)
def stream_snapshot(path, source_directory=None, *, stream):
    """Write an observational snapshot to an arbitrary binary stream."""
    import shutil

    source, _ = open_regular_file(path, source_directory)
    with source:
        shutil.copyfileobj(source, stream)


def local_snapshot(path, *, destination=None, source_directory=None):
    """Read existing file bytes or stream an atomic observational copy."""
    import shutil

    source, _ = open_regular_file(path, source_directory)
    with source:
        if destination is None:
            return source.read()
        with snapshot_destination(destination) as output:
            shutil.copyfileobj(source, output)
    return Path(destination)
