"""Immutable calculation file declarations, before materialization."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Sequence

from kkrunner.files.file_spec import FileSpec
from kkrunner.files.manifest import FileMapping, FileSyncPolicy, _normalize_sync_policy


def _pathlike(value):
    if isinstance(value, os.PathLike) and not isinstance(value, FileSpec):
        return os.fspath(value)
    return value


def _sequence(value):
    """Treat a single path or argument as one item."""
    return (value,) if isinstance(value, (str, os.PathLike)) else value


@dataclass(frozen=True, kw_only=True)
class FilePlan:
    """Declare the files and transfer policy of a calculation.

    File declarations are relative to directory. input_file identifies the
    primary input; stdin selects the process's standard input independently.
    The mapping describes the filesystem namespace, not transfer policy.
    A plan may contain application-owned open streams.
    """

    directory: str = "."
    mapping: FileMapping = FileMapping()
    input_sync: str = FileSyncPolicy.CHANGED.value
    output_sync: str = FileSyncPolicy.CHANGED.value
    input_file: Any = None
    stdin: Any = None
    input_files: str | os.PathLike | Sequence[Any] = ()
    output_file: Any = None
    error_file: Any = None
    output_files: str | os.PathLike | Sequence[Any] = ()
    cache_files: str | os.PathLike | Sequence[Any] = ()

    def __post_init__(self):
        if not isinstance(self.mapping, FileMapping):
            raise TypeError("FilePlan.mapping must be a FileMapping")
        _normalize_sync_policy(self, shared_filesystem=self.mapping.shared_filesystem)
        object.__setattr__(self, "directory", os.fspath(self.directory))
        for name in ("input_file", "output_file", "stdin", "error_file"):
            object.__setattr__(self, name, _pathlike(getattr(self, name)))
        for name in ("input_files", "output_files", "cache_files"):
            object.__setattr__(
                self, name, tuple(_pathlike(value) for value in _sequence(getattr(self, name))),
            )
