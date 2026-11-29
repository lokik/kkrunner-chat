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
        from kkrunner.backends import available_backend_names
        return self.name in available_backend_names()

    @cached_property
    def implementation(self):
        """The static operation namespace for this configuration."""
        from kkrunner.backends import backend_class
        return backend_class(self.name)

    @cached_property
    def supports(self):
        """Capabilities derived once from immutable options."""
        if not self.available:
            return frozenset()
        return self.implementation.supports_options(dict(self.options))

    def reference_unavailable_reason(self, capability, backend_id, *, stream_paths=()):
        """Explain why a saved reference cannot offer a backend action, if known.

        This advisory check does not establish that the job is alive or that
        the target is reachable. The native operation must verify that itself.
        """
        if capability not in self.supports:
            return f"The {self.name} backend does not support {capability.value}."
        if backend_id is None:
            return "No saved backend identity"
        return self.implementation.reference_unavailable_reason(
            capability, backend_id, stream_paths=stream_paths,
        )

