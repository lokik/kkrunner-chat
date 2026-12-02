"""Atomic publication of locally staged files, independent of their source."""

from contextlib import contextmanager
import os

from kkrunner.support.decorators import depends_on, portable
from kkrunner.files.fingerprints import stat_identity


@portable
def _temporary_path(destination):
    """Choose a private sibling on the destination filesystem."""
    from pathlib import Path
    from uuid import uuid4

    destination = Path(destination)
    return destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")


@portable
def _discard_temporary(temporary):
    """Cleanup failure must not mask a transfer or verification failure."""
    try:
        temporary.unlink(missing_ok=True)
    except OSError:
        pass


@portable
@depends_on(stat_identity)
def _publish_staged_file(temporary, destination, *, overwrite=True, fingerprint=None):
    """Verify staged identity and atomically install a single completed file."""
    import os

    if fingerprint is not None:
        before = stat_identity(temporary.stat())
        if fingerprint != before:
            raise OSError("Staged file identity changed before publication")
    if overwrite:
        os.replace(temporary, destination)
    else:
        # Atomically publish without replacing even an external writer's file.
        os.link(temporary, destination)
        temporary.unlink(missing_ok=True)
    if fingerprint is not None:
        after = stat_identity(destination.stat())
        # Rename/link changes ctime; the other identity fields must agree.
        if before[:-1] != after[:-1]:
            raise OSError("Staged file identity changed during publication")
        return after


@contextmanager
def atomic_writer(destination, *, mode=0o666):
    """Write and atomically replace a file in a prepared directory."""
    temporary = _temporary_path(destination)
    output = open(temporary, "xb", opener=lambda path, flags: os.open(path, flags, mode))
    try:
        with output:
            yield output
        _publish_staged_file(temporary, destination)
    except BaseException:
        _discard_temporary(temporary)
        raise
