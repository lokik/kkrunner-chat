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

from .fingerprints import FileFingerprint
from .versions import FileVersion


class FileOperations:
    """Short-lived cache of filesystem observations, not thread-safe.

    Make one instance per operation/import batch and discard it afterwards.
    Neither TaskResult nor RunRecord should retain this cache.
    """

    def __init__(self):
        self.invalidate()

    def invalidate(self) -> None:
        """Forget all observations, including directory snapshots."""
        self._stats: dict[Path, os.stat_result] = {}
        self._directories: dict[Path, tuple[str, ...]] = {}

    @staticmethod
    def _path(path: str | os.PathLike) -> Path:
        # Preserve the symlinked path's namespace, not its resolved target.
        return Path(path).expanduser().absolute()

    def _drop_inconsistent_stat(self, version: FileVersion) -> None:
        """A separately captured version must not leave outdated stat data."""
        old = self._stats.get(version.path)
        if old is not None and (
            version.fingerprint is None
            or FileFingerprint.from_stat(old) != version.fingerprint
        ):
            self._stats.pop(version.path, None)

    def stat(self, path: str | os.PathLike, *, refresh: bool = False) -> os.stat_result:
        """Return os.stat information; refresh writes through to the cache."""
        path = self._path(path)
        if not refresh and path in self._stats:
            return self._stats[path]
        try:
            result = os.stat(path)
        except OSError:
            if refresh:
                self._stats.pop(path, None)
            raise
        self._stats[path] = result
        return result

    def exists(self, path: str | os.PathLike, *, refresh: bool = False) -> bool:
        """Return False for missing path components, propagate other errors."""
        try:
            self.stat(path, refresh=refresh)
        except (FileNotFoundError, NotADirectoryError):
            return False
        return True

    def is_file(self, path: str | os.PathLike, *, refresh: bool = False) -> bool:
        """Whether a path names a regular file, following symlinks."""
        try:
            info = self.stat(path, refresh=refresh)
        except (FileNotFoundError, NotADirectoryError):
            return False
        return stat_module.S_ISREG(info.st_mode)

    def fingerprint(self, path: str | os.PathLike, *, refresh: bool = False) -> FileFingerprint:
        """Cheap file identity using the same stat observation."""
        return FileFingerprint.from_stat(self.stat(path, refresh=refresh))

    def listdir(self, directory: str | os.PathLike, *, refresh: bool = False) -> tuple[str, ...]:
        """Sorted entry names including dotfiles."""
        directory = self._path(directory)
        if not refresh and directory in self._directories:
            return self._directories[directory]
        try:
            names = tuple(sorted(os.listdir(directory)))
        except OSError:
            if refresh:
                self._directories.pop(directory, None)
            raise
        self._directories[directory] = names
        if refresh:
            self._stats.pop(directory, None)
        return names

    def capture_version(self, path: str | os.PathLike, *, digest: bool = True,
                        require_digest: bool = False, kind: str = "file",
                        refresh: bool = False) -> FileVersion:
        """Reuse cached metadata, but always read fresh content for a digest."""
        if require_digest and not digest:
            raise ValueError("require_digest requires digest=True")
        path = self._path(path)
        if not digest:
            try:
                fingerprint = self.fingerprint(path, refresh=refresh)
            except OSError:
                fingerprint = None
            return FileVersion(path, fingerprint, kind=kind)

        try:
            version = FileVersion.capture(path, require_digest=require_digest, kind=kind)
        except OSError:
            self._stats.pop(path, None)
            raise
        self._drop_inconsistent_stat(version)
        return version

__all__ = ["FileOperations"]
