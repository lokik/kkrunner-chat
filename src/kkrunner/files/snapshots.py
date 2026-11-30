"""Observational copies of files still being written by a producer."""

from contextlib import contextmanager
from itertools import chain
import os
from pathlib import Path
from kkrunner.support.decorators import depends_on, portable
from kkrunner.files.staging import staged_local_file

from kkrunner.files.manifest import FileEntry
from kkrunner.files.paths import declaration_matches, file_path, has_file_magic, local_path_identities, path_matches


def matching_file(manifest, path):
    """Find a declared concrete output, stream or cache without mutating the manifest."""
    path = os.path.abspath(os.fspath(path))
    groups = manifest.result_entry_groups()
    for entry in chain.from_iterable(entries for _, entries in groups):
        if entry.local_path is not None and os.path.abspath(entry.local_path) == path:
            return entry

    for kind, entries in groups:
        for entry in entries:
            if manifest.is_pattern(entry) and path_matches(path, os.path.abspath(entry.local_path)):
                if kind != "output" or not manifest.output_excluded(path):
                    return entry
                break  # Exclusion applies to every output pattern, but not caches.
    return None


def snapshot_request(manifest, directory, file, destination):
    """Resolve one observational copy against its declaration and destination."""
    selected = file.local_path if isinstance(file, FileEntry) else file
    path = file_path(selected, directory, required=True)
    if path is None:
        raise ValueError("Snapshot requires one concrete file, not a wildcard")
    entry = matching_file(manifest, path)
    if has_file_magic(path) and (entry is None or manifest.is_pattern(entry)):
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
    for entry in manifest.entries:
        if entry.local_path is None:
            continue
        pattern = manifest.is_pattern(entry)
        for identity in local_path_identities(entry.local_path):
            if any(declaration_matches(candidate, identity, pattern=pattern,
                                       directory=entry.kind in ("directory", "tree"), include_hidden=True) for candidate in targets):
                raise ValueError("Snapshot destination overlaps a declared file")
    return Path(destination)


@portable
def open_snapshot(path, source_directory=None):
    """Open a regular file for an observational read, without requiring stability."""
    import os
    import stat
    from pathlib import Path

    path = Path(path).expanduser()
    if source_directory is not None:
        root = Path(os.path.abspath(Path(source_directory).expanduser()))
        path = Path(os.path.abspath(root / path))
        try:
            path.relative_to(root)
            path = path.resolve()
            path.relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError(f"Snapshot source {path} is outside mapped root {root}") from exc
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f"Snapshot source is not a regular file: {path}")
    # Nonblocking open also avoids waiting on a FIFO substituted after stat.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
                 | getattr(os, "O_BINARY", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Snapshot source is not a regular file: {path}")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


@portable
@depends_on(open_snapshot)
def stream_snapshot(path, source_directory=None, *, stream):
    """Write an observational snapshot to an arbitrary binary stream."""
    import shutil

    with open_snapshot(path, source_directory) as source:
        shutil.copyfileobj(source, stream)


def local_snapshot(path, *, destination=None, source_directory=None):
    """Read existing file bytes or stream an atomic observational copy."""
    import shutil

    with open_snapshot(path, source_directory) as source:
        if destination is None:
            return source.read()
        with snapshot_destination(destination) as output:
            shutil.copyfileobj(source, output)
    return Path(destination)
