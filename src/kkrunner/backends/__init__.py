"""Select native backend types and immutable configurations.

No registration framework: supported implementations are fixed,
imported lazily only by the target that executes them.
"""
from __future__ import annotations


# Fixed lazy imports; not a runtime registration mechanism.
_BACKENDS = {
    "direct": (".implementations.direct.backend", "DirectBackend"),
    "kkrunner": (".implementations.supervised.backend", "SupervisedBackend"),
    "psij": (".implementations.psij.backend", "PsijBackend"),
    "slurm": (".implementations.slurm.backend", "SlurmBackend"),
}


def backend_class(kind):
    """Resolve one of the supported backend identifiers."""
    from importlib import import_module

    try:
        module, name = _BACKENDS[kind]
    except KeyError:
        raise ValueError(f"Unsupported backend: {kind!r}") from None
    return getattr(import_module(module, __name__), name)


def backend_for_handle(handle):
    """Select a backend for an explicit native handle, without a run record.

    Direct owns its process identity validation on the execution host. Here
    the prefix only selects the implementation, never authorizes cancellation.
    """
    if isinstance(handle, str) and handle.startswith(("direct:", "ps:")):
        return backend_class("direct")

    from kkrunner.remote.handles import decode_handle

    return backend_class(decode_handle(handle)["kind"])


def configured_backend(backend=None, *, options=None):
    """Select a supported backend configuration without instantiating it."""
    from .config import BackendConfig
    from .contracts import Backend

    if isinstance(backend, BackendConfig):
        if options:
            raise ValueError("Options belong to the existing backend configuration")
        config = backend
    else:
        if backend is None:
            backend = "direct"
        elif isinstance(backend, type) and issubclass(backend, Backend):
            if backend_class(backend.name) is not backend:
                raise ValueError("Unsupported backend implementation")
            backend = backend.name
        if not isinstance(backend, str):
            raise TypeError("Backend must be a name, implementation class or BackendConfig")
        config = BackendConfig(backend, options or ())
    if not config.available:
        raise ValueError(f"Unsupported backend: {config.name!r}")
    return config


def available_backend_names():
    return frozenset(_BACKENDS)


__all__ = [name for _, name in _BACKENDS.values()] + ["BackendConfig"]


def __getattr__(name):
    if name == "BackendConfig":
        from .config import BackendConfig
        globals()[name] = BackendConfig
        return BackendConfig
    for kind, (_, class_name) in _BACKENDS.items():
        if name == class_name:
            value = backend_class(kind)
            globals()[name] = value
            return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
