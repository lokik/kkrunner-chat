"""Local file discovery shared by process and PSI/J runners.

Discovery depends only on filesystem observations. The caller decides whether
the producer's output streams are safe to consider published.
"""

from __future__ import annotations

import os
from pathlib import Path
from itertools import chain

from kkrunner.files.versions import FileVersionCaptureError
from kkrunner.support.durability import directory_sync_errors


def ancestor_error(path, failures):
    p = Path(path)
    return next((failures[parent] for parent in (p, *p.parents) if parent in failures), None)


def member_directory_errors(members, *, root=None):
    """Synchronize the namespaces of acquired (path, kind) pairs."""
    directories = {directory for path, kind in members
                   for directory in ((path,) if kind == "directory" else ())
                   + ((os.path.dirname(path),) if path != root else ())}
    return directory_sync_errors(directories, root=root)


def materialize_local_manifest(files, *, require_outputs=False, directory=None):
    """Freeze external membership before parsing, using the ordinary collector."""
    from kkrunner.client.file_session import collect_files
    from kkrunner.targets import LocalTarget

    if files.mapping is not None:
        raise ValueError("External capture requires a local file manifest")
    if files.input_declarations is None and files.outputs.declarations is None:
        return files
    return collect_files(LocalTarget(), files, phase="external", sync=False,
                         require_outputs=require_outputs, membership_only=True, directory=directory)


def capture_local_manifest(files, *, versions=None, excluded=(), require_outputs=False, directory=None):
    """Capture external files through the same collection operation."""
    from kkrunner.client.file_session import collect_files
    from kkrunner.targets import LocalTarget

    if files.mapping is not None:
        raise ValueError("External capture requires a local file manifest")
    if files.outputs.captured_at is not None:
        return files
    if any(entry.version is not None for entry in chain(files.inputs, files.outputs.entries)):
        raise FileVersionCaptureError("External capture requires a new manifest without recorded identities")
    return collect_files(LocalTarget(), files, phase="external", sync=False,
                         require_outputs=require_outputs, versions=versions, excluded=excluded, directory=directory)
