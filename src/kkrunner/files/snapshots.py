"""Observational copies of files still being written by a producer."""

import os
from functools import cache
from itertools import chain
from pathlib import Path
from kkrunner.support.decorators import depends_on, portable

from kkrunner.files.manifest import FileEntry
from kkrunner.files.paths import (
    FileReference, file_path, has_file_magic, local_path_identities,
    local_references, open_regular_file, reference_projector,
)


def matching_file(manifest, path):
    """Find a declared concrete output, stream or cache without mutating the manifest."""
    path = os.fspath(path)
    root = manifest.mapping.local_root if manifest.mapping is not None else None
    literal_only = has_file_magic(path, literal_root=root)
    expanded = {}
    project = reference_projector(manifest, remote=False)
    for role, entries in manifest.outputs.result_groups():
        for entry in entries:
            if not entry.is_pattern() and entry.local_path == path:
                return entry
            if (entry.kind == "tree" or entry.is_pattern() and not literal_only) and project(entry).matches(path):
                if role not in expanded or entry.kind == "tree" and expanded[role].is_pattern():
                    expanded[role] = entry

    # Exact entries win; explicit tree mapping precedes an inferred glob.
    output = expanded.get("output")
    if output is not None:
        protected = filter(None, map(project, chain(manifest.inputs, manifest.outputs.caches,
                                                    manifest.outputs.uncollected)))
        candidates = local_path_identities(path)
        if not any(ref.matches(candidate) for ref in local_references(protected, local_path_identities)
                   for candidate in candidates):
            return output
    return expanded.get("cache")


def snapshot_request(manifest, directory, file, destination):
    """Resolve one observational copy against its declaration and destination."""
    path = file.local_path if isinstance(file, FileEntry) else file_path(file, directory, required=True)
    if path is None:
        raise ValueError("Snapshot requires one concrete file, not a wildcard")
    entry = matching_file(manifest, path)
    if entry is None:
        root = manifest.mapping.local_root if manifest.mapping is not None else None
        if has_file_magic(path, literal_root=root):
            raise ValueError("Snapshot requires one concrete file, not a wildcard")
        raise ValueError(f"File is not a declared output or cache: {path}")
    if destination is not None:
        destination = check_destination(manifest, path, destination)
    return path, entry, destination


def check_destination(manifest, source, destination):
    """Reject destinations in the run's declared file namespace."""
    project = reference_projector(manifest, remote=False)
    references = chain((FileReference(os.fspath(source)),), filter(None, map(project, manifest.namespace_entries())))
    identities = cache(local_path_identities)
    targets = tuple(map(FileReference, identities(destination)))
    if any(ref.overlaps(target) for ref in local_references(references, identities) for target in targets):
        raise ValueError("Snapshot destination overlaps a declared file")
    return Path(destination)


@portable
@depends_on(open_regular_file)
def stream_snapshot(path, source_directory=None, *, stream=None):
    """Read observational bytes or copy them to an arbitrary binary stream."""
    import shutil

    source, _ = open_regular_file(path, source_directory)
    with source:
        if stream is None:
            return source.read()
        shutil.copyfileobj(source, stream)
