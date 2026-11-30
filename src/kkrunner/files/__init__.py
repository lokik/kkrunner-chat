"""File declarations, transfer manifests and captured file identity.

Imports of this package are lightweight; concrete interfaces load on demand.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kkrunner.files.operations import FileOperations
    from kkrunner.files.fingerprints import FileFingerprint
    from kkrunner.files.manifest import FileAvailabilityState, FileEntry, FileManifest, FileMapping, FileSyncPolicy, InputFiles, OutputDeclarations, OutputFiles
    from kkrunner.files.file_spec import FileSpec
    from kkrunner.files.plan import FilePlan
    from kkrunner.files.versions import FileState, FileVersion, FileVersionCaptureError

__all__ = [
    "FileAvailabilityState",
    "FileEntry",
    "FileFingerprint",
    "FileOperations",
    "FileManifest",
    "FileMapping",
    "FileState",
    "FileSyncPolicy",
    "FileVersion",
    "FileVersionCaptureError",
    "FileSpec",
    "FilePlan",
    "InputFiles",
    "OutputDeclarations",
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
        "FileManifest",
        "FileMapping",
        "FileSyncPolicy",
        "InputFiles",
        "OutputDeclarations",
        "OutputFiles",
    ):
        from . import manifest
        value = getattr(manifest, name)
    elif name == "FilePlan":
        from .plan import FilePlan as value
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
