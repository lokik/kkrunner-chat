"""Typed file declarations for execution."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class FileSpec(os.PathLike):
    """A pathname and the filesystem policy for its role in a calculation.

    Applications resolve templates before constructing a FileSpec.
    The kind is explicit: file names are literal, patterns select files,
    and directory declarations select a directory and its descendants.
    Optional files may be absent. Uncollected outputs remain reserved write
    paths but are not collected. Writable inputs may be modified in preprocessing.
    """

    pathname: str | os.PathLike
    optional: bool = False
    kind: str = "file"
    collect: bool = True
    write: bool = False

    def __post_init__(self):
        path = os.fspath(self.pathname)
        if not isinstance(path, str):
            raise TypeError("FileSpec pathname must be a string")
        if not path:
            raise ValueError("FileSpec pathname must not be empty")
        object.__setattr__(self, "pathname", path)
        for name in ("optional", "collect", "write"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"FileSpec {name} must be a bool")
        if self.kind not in ("file", "pattern", "directory"):
            raise ValueError("FileSpec kind must be 'file', 'pattern' or 'directory'")

    def __fspath__(self):
        return self.pathname

    def __str__(self):
        return self.pathname


def sequence(value):
    """Treat one path or argument as one item."""
    return (value,) if isinstance(value, (str, bytes, os.PathLike)) else value
