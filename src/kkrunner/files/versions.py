"""Content-aware identity for files used by calculation provenance."""

from __future__ import annotations

import os
import stat as stat_module
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from kkrunner.files.fingerprints import FileFingerprint, file_fingerprint
from kkrunner.files.paths import normalized_local_path
from kkrunner.files.queries import file_digest

_STABLE_CAPTURE_ATTEMPTS = 2


class FileState(str, Enum):
    """Relationship between a captured file version and its path on disk now."""

    CURRENT = "current"
    OVERWRITTEN = "overwritten"
    MISSING = "missing"
    UNAVAILABLE = "unavailable"


def directory_state(path) -> FileState:
    """Observe a concrete directory, without following a substituted symlink."""
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return FileState.MISSING
    except OSError:
        return FileState.UNAVAILABLE
    return FileState.CURRENT if stat_module.S_ISDIR(mode) else FileState.OVERWRITTEN


class FileVersionCaptureError(OSError):
    """A stable content identity could not be captured for an existing file."""


@dataclass(frozen=True, eq=False)
class FileVersion:
    """A path together with cheap metadata and authoritative content identity.

    ``fingerprint`` is a cheap filesystem snapshot used only as a fast path.
    For regular files captured with the default settings, ``digest`` is the
    SHA-256 identity of the contents. A later metadata change therefore causes
    content verification rather than by itself making the historical version
    stale.
    """

    path: Path
    fingerprint: FileFingerprint | None
    digest: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(normalized_local_path(self.path)))
        if self.fingerprint is not None and not isinstance(self.fingerprint, FileFingerprint):
            raise TypeError("FileVersion.fingerprint must be a FileFingerprint or None")

    @classmethod
    def from_dict(cls, data):
        """Decode the recorded fingerprint array before constructing the version."""
        data = dict(data)
        fingerprint = data["fingerprint"]
        if fingerprint is not None:
            if not isinstance(fingerprint, (tuple, list)):
                raise TypeError("Recorded fingerprint must be an array or None")
            data["fingerprint"] = FileFingerprint(*fingerprint)
        return cls(**data)

    @classmethod
    def capture(
        cls,
        path: str | Path,
        *,
        digest: bool = True,
        require_digest: bool = False,
    ) -> "FileVersion":
        """Capture *path*, optionally requiring a stable content digest.

        A digest is never associated with metadata observed before or after a
        concurrent rewrite. Strict callers such as persistent-history capture
        retry once on unstable observations, but fail on I/O errors or
        nonregular filesystem objects.
        """
        if require_digest and not digest:
            raise ValueError("require_digest requires digest=True")
        return cls._capture(Path(normalized_local_path(path)),
                            digest=digest, require_digest=require_digest)

    @classmethod
    def _capture(cls, resolved, *, digest=True, require_digest=False, previous=None):
        try:
            fingerprint = file_fingerprint(resolved)
        except OSError:
            if require_digest:
                raise
            return cls(path=resolved, fingerprint=None)

        if not stat_module.S_ISREG(fingerprint.mode):
            if require_digest:
                raise FileVersionCaptureError(f"Expected file at {resolved}")
            return cls(path=resolved, fingerprint=fingerprint)
        if (previous is not None and fingerprint == previous.fingerprint
                and (not require_digest or previous.digest is not None)):
            return previous
        if not digest:
            return cls(path=resolved, fingerprint=fingerprint)

        for _ in range(_STABLE_CAPTURE_ATTEMPTS if require_digest else 1):
            try:
                content_digest = file_digest(resolved)
                after = file_fingerprint(resolved)
            except OSError:
                if require_digest:
                    raise
                return cls(path=resolved, fingerprint=fingerprint)

            if after == fingerprint and content_digest is not None:
                return cls(
                    path=resolved,
                    fingerprint=fingerprint,
                    digest=content_digest,
                )
            fingerprint = after
            if content_digest is None or not stat_module.S_ISREG(fingerprint.mode):
                break

        if require_digest:
            raise FileVersionCaptureError(f"Cannot capture stable contents of {resolved}")
        return cls(path=resolved, fingerprint=fingerprint)

    @property
    def available(self) -> bool:
        """Whether this snapshot has usable content identity."""
        return self.digest is not None and (
            self.fingerprint is None or stat_module.S_ISREG(self.fingerprint.mode)
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FileVersion):
            return NotImplemented
        if self.path != other.path:
            return False
        if self.digest is not None or other.digest is not None:
            return self.digest == other.digest
        return self.fingerprint == other.fingerprint

    def __hash__(self) -> int:
        identity = self.digest if self.digest is not None else self.fingerprint
        return hash((self.path, identity))

    def current(self, *, require_digest=False) -> "FileVersion":
        """Return the current disk version, reusing an unchanged file fingerprint."""
        return type(self)._capture(self.path, previous=self,
                                   require_digest=require_digest)

    def is_current(self) -> bool:
        return self.state() is FileState.CURRENT

    def state(self) -> FileState:
        """Return the current relationship to the captured version."""
        try:
            before = file_fingerprint(self.path)
            if not stat_module.S_ISREG(before.mode):
                return FileState.OVERWRITTEN
            if self.fingerprint is not None:
                if before == self.fingerprint:
                    return FileState.CURRENT
                if before.size != self.fingerprint.size:
                    return FileState.OVERWRITTEN
            if self.digest is None:
                return FileState.OVERWRITTEN

            digest = file_digest(self.path)
            after = file_fingerprint(self.path)
        except FileNotFoundError:
            return FileState.MISSING
        except OSError:
            return FileState.UNAVAILABLE
        if before != after:
            return FileState.OVERWRITTEN
        return FileState.CURRENT if digest == self.digest else FileState.OVERWRITTEN


__all__ = [
    "FileState",
    "FileVersion",
    "FileVersionCaptureError",
    "file_digest",
]
