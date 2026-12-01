"""Crash-durable filesystem primitives for persistent execution state.

These helpers deliberately do not hide failed POSIX durability barriers.  A
caller that commits lifecycle state must either complete every requested
``fsync`` or receive an exception instead of being told that the transition is
durable.  Python does not expose an equivalent directory flush on Windows, so
there file contents are synchronized but directory-entry crash durability is a
weaker platform contract.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4


def fsync_directory(directory):
    """Synchronize one directory namespace where the platform supports it.

    POSIX errors deliberately propagate.  Windows has no portable directory
    ``fsync`` through Python, so callers still get file-data synchronization and
    atomic replacement, but not the stronger directory-entry persistence
    guarantee available on POSIX filesystems.
    """
    if os.name == "nt":
        return

    directory = Path(directory)
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    descriptor = os.open(directory, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def directory_barrier_paths(directory, root=None):
    """Include the ancestor chain within an established durability boundary.

    With no boundary, or a lexical name outside it, only the immediate
    directory is known to belong to the requested publication.
    """
    path = Path(directory).absolute()
    yield os.fspath(path)
    if root is not None:
        root = Path(root).absolute()
        if path.is_relative_to(root):
            for parent in path.parents:
                if not parent.is_relative_to(root):
                    break
                yield os.fspath(parent)


def sync_directories(directories, *, root=None, best_effort=False):
    """Flush selected directories once, reporting failures by requested name."""
    parents = {parent for path in directories for parent in directory_barrier_paths(path, root)}
    failures = {}
    for parent in sorted(parents, key=lambda path: (-len(Path(path).parts), path)):
        try:
            fsync_directory(parent)
        except OSError as exc:
            if not best_effort:
                raise
            failures[parent] = str(exc)
    if not failures:
        return {}
    return {path: message for path in directories
            if (message := next((failures[parent] for parent in directory_barrier_paths(path, root)
                                 if parent in failures), None)) is not None}


def durable_mkdir(path):
    """Ensure a private state directory exists and durably publish its path.

    The final parent is synchronized even if the directory already exists.  It
    may have been created immediately before this call by infrastructure such
    as a lock helper, so existence alone is not proof that the directory entry
    crossed a persistence barrier.
    """
    path = Path(path)
    missing = []
    current = path
    while not current.exists():
        missing.append(current)
        parent = current.parent
        if parent == current:
            break
        current = parent
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    for created in reversed(missing or [path]):
        fsync_directory(created.parent)


def durable_replace(source, destination):
    """Atomically replace *destination* and synchronize both affected directories."""
    source = Path(source)
    destination = Path(destination)
    os.replace(source, destination)
    fsync_directory(destination.parent)
    if source.parent != destination.parent:
        fsync_directory(source.parent)


def durable_write_text(path, text):
    """Atomically publish text after synchronizing contents and its new name.

    State files are private UTF-8 text. Prepare the parent directory before
    first publication; an existing state file already crossed that barrier.
    File-content and directory fsync errors always propagate. A failed
    directory barrier may raise *after* publication.
    """
    path = Path(path)
    if not path.is_file():
        durable_mkdir(path.parent)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(temporary, flags, 0o600)
    try:
        # Private creation mode prevents a wider-permission window before chmod.
        # Keep chmod best effort for filesystems that do not support it.
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            descriptor = None
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        if descriptor is not None:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)
        raise
    # Replacement consumed the temporary name. A directory barrier failure
    # must propagate without attempting to clean that name.
    fsync_directory(path.parent)


def durable_write_json(path, data, **json_options):
    """Serialize JSON and commit it with :func:`durable_write_text`."""
    durable_write_text(path, json.dumps(data, **json_options))


def durable_unlink(path, *, missing_ok=False):
    """Remove a file and synchronize the directory containing its name.

    Return False only for an already missing file when missing_ok is set.
    A failed directory barrier propagates even after successful removal.
    """
    path = Path(path)
    try:
        path.unlink()
    except FileNotFoundError:
        if missing_ok:
            return False
        raise
    fsync_directory(path.parent)
    return True


def sync_file_data(path, fingerprint):
    """Synchronize the verified regular-file version, not a replacement name."""
    from kkrunner.files.fingerprints import stat_identity
    from kkrunner.files.paths import open_regular_file

    stream, info = open_regular_file(path, observed_mode=fingerprint.mode)
    with stream:
        if stat_identity(info) != fingerprint:
            raise OSError(f"File changed before synchronization: {path}")
        os.fsync(stream.fileno())
        if stat_identity(os.stat(path)) != fingerprint:
            raise OSError(f"File changed during synchronization: {path}")
