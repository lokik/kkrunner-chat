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

    method: str | None = None
    function: Callable | None = None
    backend: type | None = None

    def __post_init__(self):
        if (self.function is None) == (self.backend is None):
            raise ValueError("Choose a backend method or a standalone function")
        if self.function is not None:
            if self.method is not None:
                raise ValueError("A standalone operation cannot also name a backend method")
            if not callable(self.function):
                raise TypeError("A standalone operation must be callable")
        else:
            backend = self.backend
            if not isinstance(backend, type) or backend.__qualname__ != backend.__name__:
                raise TypeError("Backend must be a top-level class")
            if (not isinstance(self.method, str) or self.method.startswith("_")
                    or not isinstance(vars(backend).get(self.method), staticmethod)):
                raise ValueError(f"{backend.__name__}.{self.method} is not a static backend operation")

    def resolve(self) -> Callable:
        """Resolve the selected callable without requiring a backend instance."""
        if self.backend is None:
            return self.function
        return getattr(self.backend, self.method)

    @property
    def framed(self):
        return getattr(self.resolve(), "__kkrunner_framed__", False)

    @classmethod
    def for_backend(cls, backend: type, method: str):
        """Reference one declared static backend method without an instance."""
        return cls(method=method, backend=backend)

    @classmethod
    def standalone(cls, function: Callable):
        return cls(function=function)
