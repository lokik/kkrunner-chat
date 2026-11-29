"""Client-side execution composition."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kkrunner.client.execution_client import ExecutionClient
    from kkrunner.client.file_access import FileAccess
    from kkrunner.client.staging import StagingSpec
    from kkrunner.targets import LocalTarget, SshTarget, Target

__all__ = [
    "ExecutionClient", "FileAccess", "StagingSpec",
    "LocalTarget", "SshTarget", "Target",
]


def __getattr__(name):
    if name == "ExecutionClient":
        from .execution_client import ExecutionClient as value
    elif name == "FileAccess":
        from .file_access import FileAccess as value
    elif name == "StagingSpec":
        from .staging import StagingSpec as value
    elif name in ("LocalTarget", "SshTarget", "Target"):
        from kkrunner import targets
        value = getattr(targets, name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
