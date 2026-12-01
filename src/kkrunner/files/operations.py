"""Short-lived local filesystem observations with explicit refresh semantics.

FileOperations does not own transfers, scientific attribution, run history or
SSH. Content identity is delegated to the existing FileVersion implementation.

Each cached observation is independent. Refreshing one entry does not make a
batch-wide snapshot: refresh dependent entries or invalidate() after changes.
"""

from __future__ import annotations

import os
import stat as stat_module
from pathlib import Path

from .fingerprints import FileFingerprint, file_fingerprint
from .versions import FileVersion
from .paths import normalized_local_path


class FileOperations:
    """Short-lived cache of filesystem observations, not thread-safe.

    Make one instance per operation/import batch and discard it afterwards.
    Neither TaskResult nor RunRecord should retain this cache.
    """

    def __init__(self):
        self.invalidate()

    def invalidate(self) -> None:
        """Forget all observations, including directory snapshots."""
        self._fingerprints: dict[Path, FileFingerprint] = {}
        self._directories: dict[Path, tuple[str, ...]] = {}

    @staticmethod
    def _path(path: str | os.PathLike) -> Path:
        # Preserve the symlinked path's namespace, not its resolved target.
        return Path(normalized_local_path(path))

    def fingerprint(self, path: str | os.PathLike, *, refresh: bool = False) -> FileFingerprint:
        """Return the cached filesystem identity, refreshing it on request."""
        path = self._path(path)
        if refresh:
            self._fingerprints.pop(path, None)
        if path not in self._fingerprints:
            self._fingerprints[path] = file_fingerprint(path)
        return self._fingerprints[path]

    def exists(self, path: str | os.PathLike, *, refresh: bool = False) -> bool:
        """Return False for missing path components, propagate other errors."""
        try:
            self.fingerprint(path, refresh=refresh)
        except (FileNotFoundError, NotADirectoryError):
            return False
        return True

    def is_file(self, path: str | os.PathLike, *, refresh: bool = False) -> bool:
        """Whether a path names a regular file, following symlinks."""
        try:
            info = self.fingerprint(path, refresh=refresh)
        except (FileNotFoundError, NotADirectoryError):
            return False
        return stat_module.S_ISREG(info.mode)

    def listdir(self, directory: str | os.PathLike, *, refresh: bool = False) -> tuple[str, ...]:
        """Sorted entry names including dotfiles."""
        directory = self._path(directory)
        if refresh:
            self._directories.pop(directory, None)
            self._fingerprints.pop(directory, None)
        if directory not in self._directories:
            self._directories[directory] = tuple(sorted(os.listdir(directory)))
        return self._directories[directory]

    def capture_version(self, path: str | os.PathLike | FileVersion, *, digest: bool = True,
                        require_digest: bool = False,
                        refresh: bool = False) -> FileVersion:
        """Capture a path or refresh an existing version using live content evidence."""
        if require_digest and not digest:
            raise ValueError("require_digest requires digest=True")
        previous = path if isinstance(path, FileVersion) else None
        path = previous.path if previous is not None else self._path(path)
        if not digest:
            try:
                fingerprint = self.fingerprint(path, refresh=refresh)
            except OSError:
                fingerprint = None
            return FileVersion(path, fingerprint)

        try:
            version = (FileVersion.capture(path, require_digest=require_digest)
                       if previous is None else previous.current(require_digest=require_digest))
        except OSError:
            self._fingerprints.pop(path, None)
            raise
        if version is previous or version.digest is not None:
            self._fingerprints[path] = version.fingerprint
        else:
            # Best-effort capture can retain metadata from before a failed read.
            self._fingerprints.pop(path, None)
        return version

__all__ = ["FileOperations"]
