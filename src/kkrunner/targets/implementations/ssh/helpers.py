"""Create source-portable import-only wrappers for managed backend operations."""

import inspect
from functools import lru_cache
from kkrunner.support.decorators import portable


@lru_cache(maxsize=None)
def _imported_method(backend, method):
    """Build a source wrapper for the selected installed operation."""
    module, name = backend.__module__, backend.__name__
    if not all(part.isidentifier() for part in module.split(".")):
        raise ValueError("Backend module is not importable")
    asynchronous = inspect.iscoroutinefunction(getattr(backend, method))
    prefix = "async " if asynchronous else ""
    awaiting = "await " if asynchronous else ""
    source = (
        f"{prefix}def {method}(*args, **kwargs):\n"
        f"    from {module} import {name}\n"
        f"    return {awaiting}{name}.{method}(*args, **kwargs)\n"
    )
    namespace = {"__name__": module}
    exec(compile(source, f"<{name}.{method} SSH helper>", "exec"), namespace)
    function = namespace[method]
    function.__qualname__ = f"{name}.{method}"
    function.__source__ = source
    return portable(function)


def ssh_function(operation):
    """Deliver the operation itself if portable, otherwise import its backend."""
    if operation.function is not None:
        return operation.function
    function = getattr(operation.backend, operation.method)
    if getattr(function, "__kkrunner_portable__", False):
        return function
    return _imported_method(operation.backend, operation.method)
