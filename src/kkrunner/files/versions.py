"""Content-aware identity for files used by calculation provenance."""

from __future__ import annotations

import os
import stat as stat_module
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from kkrunner.files.fingerprints import FileFingerprint, file_fingerprint
from kkrunner.files.paths import normalized_local_path
from kkrunner.files.queries import file_digest, observe_file_contents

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


def current_input_file(files):
    """Return the original primary input only while its captured identity is current."""
    if files.input_declarations is not None or (primary := files.input) is None:
        return None
    path = primary.local_path
    if primary.kind == "directory":
        current = directory_state(path) is FileState.CURRENT and all(
            directory_state(entry.local_path) is FileState.CURRENT
            if entry.kind == "directory" else
            entry.version is not None and entry.version.is_current(entry.local_path)
            for entry in files.input_members
            if entry.local_path is not None
            and (entry.local_path != path or entry.kind != "directory")
            and (entry.availability_state == "available" or entry.version is not None)
            and Path(entry.local_path).is_relative_to(path)
        )
    else:
        version = next((entry.version for entry in files.input_members
                        if entry.local_path == path and entry.version is not None), None)
        current = version is not None and version.is_current(path)
    return path if current else None


class FileVersionCaptureError(OSError):
    """A stable content identity could not be captured for an existing file."""


@dataclass(frozen=True, eq=False)
class FileVersion:
    """Cheap metadata and authoritative content identity, independent of pathname.

    ``fingerprint`` is a cheap filesystem snapshot used only as a fast path.
    For regular files captured with the default settings, ``digest`` is the
    SHA-256 identity of the contents. A later metadata change therefore causes
    content verification rather than by itself making the historical version
    stale.
    """

    fingerprint: FileFingerprint | None
    digest: str | None = None

    def __post_init__(self) -> None:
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
        previous: FileVersion | None = None,
        digest: bool = True,
        require_digest: bool = False,
        expected: FileVersion | None = None,
    ) -> "FileVersion":
        """Capture live identity, optionally requiring existing evidence.

        Previous is a reuse hint; expected is a binding constraint. Only an
        unbound strict capture retries unstable content. A metadata observation
        can be enriched with a digest without losing its original identity.
        """
        if require_digest and not digest:
            raise ValueError("require_digest requires digest=True")
        if expected is not None:
            if previous is not None:
                raise ValueError("Capture accepts previous or expected, not both")
            if expected.digest is None and expected.fingerprint is None:
                raise FileVersionCaptureError(f"No observed identity for {path}")
            previous = expected
            digest = digest or expected.digest is not None
        strict = require_digest or expected is not None
        resolved = Path(normalized_local_path(path))
        fingerprint = (expected.fingerprint if expected is not None
                       and expected.digest is None and digest else None)
        try:
            if fingerprint is None:
                fingerprint = file_fingerprint(resolved)
            content_digest = None
            if not stat_module.S_ISREG(fingerprint.mode):
                if strict:
                    raise FileVersionCaptureError(f"Expected file at {resolved}")
            elif (digest and previous is not None and fingerprint == previous.fingerprint
                    and (not strict or previous.digest is not None)):
                return previous
            elif digest:
                for _ in range(_STABLE_CAPTURE_ATTEMPTS if require_digest and expected is None else 1):
                    after, content_digest = observe_file_contents(resolved, fingerprint)
                    if content_digest is not None:
                        break
                    if expected is not None:
                        raise FileVersionCaptureError(f"File identity changed before capture: {resolved}")
                    fingerprint = FileFingerprint(*after)
                    if not stat_module.S_ISREG(fingerprint.mode):
                        break
                if strict and content_digest is None:
                    raise FileVersionCaptureError(f"Cannot capture stable contents of {resolved}")
            current = cls(fingerprint, content_digest)
            if expected is not None and not expected.matches(current):
                raise FileVersionCaptureError(f"File identity changed before capture: {resolved}")
            return current
        except OSError:
            if strict:
                raise
            return cls(fingerprint)

    @property
    def available(self) -> bool:
        """Whether this snapshot has usable content identity."""
        return self.digest is not None and (
            self.fingerprint is None or stat_module.S_ISREG(self.fingerprint.mode)
        )

    def matches(self, observed: FileVersion) -> bool:
        """Whether observed evidence satisfies this identity, without I/O."""
        if self.digest is not None:
            return self.digest == observed.digest
        return self.fingerprint is not None and self.fingerprint == observed.fingerprint

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FileVersion):
            return NotImplemented
        if self.digest is not None or other.digest is not None:
            return self.digest == other.digest
        return self.fingerprint == other.fingerprint

    def __hash__(self) -> int:
        identity = self.digest if self.digest is not None else self.fingerprint
        return hash(identity)

    def is_current(self, path: str | Path) -> bool:
        return self.state(path) is FileState.CURRENT

    def state(self, path: str | Path) -> FileState:
        """Return the current relationship of a path to the captured version."""
        path = Path(normalized_local_path(path))
        try:
            before = file_fingerprint(path)
            if not stat_module.S_ISREG(before.mode):
                return FileState.OVERWRITTEN
            if self.fingerprint is not None:
                if before == self.fingerprint:
                    return FileState.CURRENT
                if before.size != self.fingerprint.size:
                    return FileState.OVERWRITTEN
            if self.digest is None:
                return FileState.OVERWRITTEN

            _, digest = observe_file_contents(path, before)
        except FileNotFoundError:
            return FileState.MISSING
        except OSError:
            return FileState.UNAVAILABLE
        return FileState.CURRENT if digest == self.digest else FileState.OVERWRITTEN


__all__ = [
    "FileState",
    "FileVersion",
    "FileVersionCaptureError",
    "file_digest",
]
