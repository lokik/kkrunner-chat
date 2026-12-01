"""Client-side execution composition."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kkrunner.client.execution_client import ExecutionClient
    from kkrunner.client.file_access import snapshot_file, inspect_remote_files, delete_remote_files
    from kkrunner.targets import LocalTarget, SshTarget, Target

__all__ = [
    "ExecutionClient", "snapshot_file", "inspect_remote_files", "delete_remote_files",
    "LocalTarget", "SshTarget", "Target",
]


def __getattr__(name):
    if name == "ExecutionClient":
        from .execution_client import ExecutionClient as value
    elif name in ("snapshot_file", "inspect_remote_files", "delete_remote_files"):
        from . import file_access
        value = getattr(file_access, name)
    elif name in ("LocalTarget", "SshTarget", "Target"):
        from kkrunner import targets
        value = getattr(targets, name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
