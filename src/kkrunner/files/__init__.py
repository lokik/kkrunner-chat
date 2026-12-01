"""File declarations, transfer manifests and captured file identity.

Imports of this package are lightweight; concrete interfaces load on demand.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kkrunner.files.operations import FileOperations
    from kkrunner.files.fingerprints import FileFingerprint
    from kkrunner.files.plan import FileAvailabilityState, FileEntry, FilePlan, FileMapping, FileSyncPolicy, OutputFiles
    from kkrunner.files.file_spec import FileSpec
    from kkrunner.files.versions import FileState, FileVersion, FileVersionCaptureError

__all__ = [
    "FileAvailabilityState",
    "FileEntry",
    "FileFingerprint",
    "FileOperations",
    "FileMapping",
    "FileState",
    "FileSyncPolicy",
    "FileVersion",
    "FileVersionCaptureError",
    "FileSpec",
    "FilePlan",
    "OutputFiles",
]


def __getattr__(name):
    if name == "FileOperations":
        from . import operations
        value = getattr(operations, name)
    elif name == "FileFingerprint":
        from .fingerprints import FileFingerprint as value
    elif name in (
        "FileAvailabilityState",
        "FileEntry",
        "FilePlan",
        "FileMapping",
        "FileSyncPolicy",
        "OutputFiles",
    ):
        from . import plan
        value = getattr(plan, name)
    elif name == "FileSpec":
        from .file_spec import FileSpec as value
    elif name in (
        "FileState",
        "FileVersion",
        "FileVersionCaptureError",
    ):
        from . import versions
        value = getattr(versions, name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value

def __dir__():
    return sorted(set(globals()) | set(__all__))
