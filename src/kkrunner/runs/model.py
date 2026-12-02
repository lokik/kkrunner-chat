"""Serializable execution metadata and working directories."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, replace
from typing import Optional

from kkrunner.targets import Target, target_from_dict, target_to_dict
from kkrunner.backends.config import BackendConfig
from kkrunner.files.paths import is_canonical_path


@dataclass(frozen=True)
class WorkingDirectory:
    """Absolute local working directory and its optional target-side counterpart."""

    local: str
    remote: Optional[str] = None

    @classmethod
    def from_path(cls, local, remote=None):
        """Interpret a caller-supplied working directory once."""
        return cls(os.path.abspath(os.fsdecode(local)), None if remote is None else os.fsdecode(remote))

    @property
    def target(self):
        return self.remote if self.remote is not None else self.local


@dataclass(frozen=True)
class ExecutionMetadata:
    """Immutable execution configuration, directories and submission identifiers.

    A serializable component of a run, without live backend control or state.
    """

    target: Target
    directory: WorkingDirectory
    backend_id: Optional[str] = None
    submission_key: Optional[str] = None
    backend: BackendConfig = field(default_factory=BackendConfig)

    def to_dict(self):
        return {
            "transport": target_to_dict(self.target),
            "directory": asdict(self.directory), "backend": asdict(self.backend),
            "backend_id": self.backend_id, "submission_key": self.submission_key,
        }

    @classmethod
    def from_dict(cls, data):
        """Decode the execution metadata in the current history schema."""
        if not isinstance(data, dict):
            raise TypeError("Execution metadata must be a JSON object")
        data = dict(data)
        transport = data.pop("transport")
        if not isinstance(transport, dict):
            raise TypeError("Execution transport must be a JSON object")
        backend = data.pop("backend")
        if not isinstance(backend, dict) or backend.keys() != {"name", "options"}:
            raise ValueError("Recorded backend must contain name and options")
        for name in ("submission_key", "backend_id"):
            value = data.get(name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{name} must be a nonempty string or None")
        directory = WorkingDirectory(**data.pop("directory"))
        if (not is_canonical_path(directory.local)
                or directory.remote is not None and not isinstance(directory.remote, str)):
            raise ValueError("Recorded working directory must have a canonical absolute local pathname")
        return cls(
            target=target_from_dict(transport),
            directory=directory,
            backend=BackendConfig(**backend),
            **data,
        )

    def submitted(self, backend_id: str):
        """Return metadata bound to its immutable backend identity."""
        identifier = None if backend_id is None else str(backend_id)
        if self.backend_id is not None:
            if identifier != self.backend_id:
                raise ValueError("Cannot replace an assigned backend identity")
            return self
        if not identifier:
            raise ValueError("backend_id cannot be empty")
        return replace(self, backend_id=identifier)

    @property
    def available(self):
        """Whether backend control and target I/O can be reconstructed."""
        return self.backend.available and self.target.available
