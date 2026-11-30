"""Serializable backend selection, independent of connection configuration."""

from dataclasses import dataclass
from functools import cached_property
from typing import Any


@dataclass(frozen=True)
class BackendConfig:
    name: str = "direct"
    options: Any = ()

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Backend name must be a nonempty string")
        options = dict(self.options)
        if self.available:
            options = self.implementation.validate_options(**options)
        object.__setattr__(self, "options", tuple(sorted(options.items())))

    @property
    def available(self):
        """Unknown implementations remain readable history, but cannot execute."""
        from kkrunner.backends import _BACKENDS
        return self.name in _BACKENDS

    @cached_property
    def implementation(self):
        """The static operation namespace for this configuration."""
        from kkrunner.backends import backend_class
        return backend_class(self.name)

    def cancel_unavailable_reason(self, backend_id):
        """Advisory native cancellation eligibility, without target I/O."""
        if not self.available:
            return f"The {self.name} backend is unavailable."
        if backend_id is None:
            return "No saved backend identity"
        return self.implementation.cancel_unavailable_reason(backend_id)

    def reattach_unavailable_reason(self, backend_id, *, stream_paths=()):
        """Advisory observation eligibility, without target I/O."""
        if not self.available:
            return f"The {self.name} backend is unavailable."
        if backend_id is None:
            return "No saved backend identity"
        return self.implementation.reattach_unavailable_reason(stream_paths)
