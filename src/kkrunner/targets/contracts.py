"""Backend operation descriptions for command transports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from kkrunner.support.decorators import portable


@portable
def invoke_sync(function, /, *args, **kwargs):
    """Invoke an ordinary native operation, never create an event loop for it."""
    import inspect

    result = function(*args, **kwargs)
    if inspect.isawaitable(result):
        if inspect.iscoroutine(result):
            result.close()
        raise TypeError("Native operation must be synchronous")
    return result


def framed_operation(function):
    """Declare that a live operation supplies already encoded wire bytes."""
    function.__kkrunner_framed__ = True
    return function


@dataclass(frozen=True)
class Operation:
    """Reference a backend method or a standalone function for a transport.

    This is a client-side description, not an object reconstructed on the
    target. A transport validates source delivery only when it needs it.
    """

    function: Callable
    method: str | None = None
    backend: type | None = None

    @property
    def framed(self):
        return getattr(self.function, "__kkrunner_framed__", False)

    @classmethod
    def for_backend(cls, backend: type, method: str):
        """Select one declared static backend method without an instance."""
        if not isinstance(backend, type) or backend.__qualname__ != backend.__name__:
            raise TypeError("Backend must be a top-level class")
        descriptor = vars(backend).get(method) if isinstance(method, str) else None
        if not isinstance(descriptor, staticmethod) or method.startswith("_"):
            raise ValueError(f"{backend.__name__}.{method} is not a static backend operation")
        return cls(descriptor.__func__, method=method, backend=backend)

    @classmethod
    def standalone(cls, function: Callable):
        if not callable(function):
            raise TypeError("A standalone operation must be callable")
        return cls(function)
