"""Connection implementations, independent of execution backend selection."""

__all__ = ["Target", "LocalTarget", "SshTarget"]


def __getattr__(name):
    if name == "Target":
        from .base import Target as value
    elif name == "LocalTarget":
        from .implementations.local.target import LocalTarget as value
    elif name == "SshTarget":
        from .implementations.ssh.target import SshTarget as value
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))


def configured_target(target=None):
    """Select an available target, retaining an explicitly provided instance."""
    if target is None:
        from kkrunner.targets import LocalTarget
        target = LocalTarget()
    elif isinstance(target, str):
        from kkrunner.targets import SshTarget
        target = SshTarget(target)
    if not target.available:
        raise ValueError(f"Unsupported transport {target.kind!r}; only local history is available")
    return target


def require_persistable_target(transport):
    """Accept built-in targets and read-only unsupported transport settings."""
    from .implementations.local.target import LocalTarget

    if type(transport) is LocalTarget:
        return transport
    from .implementations.unavailable import UnavailableTarget

    if type(transport) is UnavailableTarget:
        return transport
    from .implementations.ssh.target import SshTarget

    if type(transport) is not SshTarget:
        raise TypeError("Persistent runs require a supported LocalTarget or SshTarget")
    return transport


def target_to_dict(target):
    """Encode only supported target types, including opaque historical settings."""
    from dataclasses import asdict

    target = require_persistable_target(target)
    return asdict(target) if target.available else target.to_dict()


def target_from_dict(value):
    """Decode settings without importing stored class paths or enabling unknown kinds."""
    kind = value.get("kind")
    if kind == "local":
        from .implementations.local.target import LocalTarget
        return LocalTarget(**value)
    if kind == "ssh":
        from .implementations.ssh.target import SshTarget
        return SshTarget(**value)
    if isinstance(kind, str) and kind:
        from .implementations.unavailable import UnavailableTarget
        return UnavailableTarget(value)
    raise ValueError(f"Unknown transport kind: {kind!r}")
