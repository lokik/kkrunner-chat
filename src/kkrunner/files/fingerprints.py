"""Cheap filesystem fingerprints for detecting replaced or rewritten files."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

from kkrunner.support.decorators import portable


@portable
def stat_identity(info):
    """Fingerprint fields shared by local provenance and portable operations."""
    # Reading contents may change atime; it is not content identity.
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


@portable
def published_identity(expected, before, after):
    """Keep content identity bound to the staged inode through publication.

    Rename/link changes ctime; all other fingerprint fields must agree.
    A later change to the published fingerprint requires content verification.
    """
    if tuple(expected) != before or before[:-1] != after[:-1]:
        raise OSError("Staged file identity changed during publication")
    return after


class FileFingerprint(NamedTuple):
    """Metadata identity of one filesystem object at one point in time.

    This intentionally avoids reading file contents.  It is suitable for detecting
    ordinary replacement or rewrite races around potentially large files,
    not for cryptographic content identity.
    """

    device: int
    inode: int
    mode: int
    size: int
    mtime_ns: int
    ctime_ns: int

    @classmethod
    def from_stat(cls, info):
        """Build a fingerprint from a single existing stat observation."""
        return cls(*stat_identity(info))


def file_fingerprint(path: str | Path) -> FileFingerprint:
    """Return a cheap fingerprint for ``path`` based on one ``stat()`` call."""
    return FileFingerprint.from_stat(Path(path).stat())
