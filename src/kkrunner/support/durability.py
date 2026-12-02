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
from kkrunner.files.staging import atomic_writer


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


def sync_directories(directories, *, root=None):
    """Flush selected directories and their bounded ancestors once."""
    root = Path(root).absolute() if root is not None else None
    parents = set()
    for directory in directories:
        path = Path(directory).absolute()
        parents.add(path)
        if root is not None and path.is_relative_to(root):
            parents.update(parent for parent in path.parents if parent.is_relative_to(root))
    for parent in sorted(parents, key=lambda path: (-len(path.parts), os.fspath(path))):
        fsync_directory(os.fspath(parent))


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
    with atomic_writer(path, mode=0o600) as stream:
        # Keep chmod best effort for filesystems that do not support it.
        try:
            os.chmod(stream.name, 0o600)
        except OSError:
            pass
        stream.write(text.encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())
    # Publication is complete; directory barrier errors must still propagate.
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
