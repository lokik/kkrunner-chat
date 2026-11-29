"""Execution-owned output streams, kept separate from file declarations."""

from __future__ import annotations

import os
from kkrunner.support.decorators import portable


@portable
def open_new_output(path, mode="wb", *, buffering=-1):
    """Open a new named output without truncating an earlier reader's inode.

    Each calculation creates a fresh artifact with ordinary creation
    permissions. Publish it only after opening succeeds, so an earlier
    reader retains its inode and an unsuccessful replacement leaves the
    old path intact. Borrowed handles and special files are not replaced.
    Follow symbolic links as ordinary open() would.
    """
    import os
    from tempfile import TemporaryDirectory

    if not os.path.isfile(path):
        return open(path, mode, buffering=buffering)

    destination = os.path.realpath(os.fsdecode(path))
    # Stage on the same filesystem with normal open()/umask semantics.
    with TemporaryDirectory(dir=os.path.dirname(destination)) as directory:
        temporary = os.path.join(directory, "output")
        stream = open(temporary, mode, buffering=buffering)
        try:
            os.replace(temporary, destination)
        except BaseException:
            stream.close()
            raise
        return stream


def _close_distinct(resources, *, suppress_errors=False):
    """Close distinct resources with an idempotent close() contract."""
    seen = set()
    first_error = None
    for resource in resources:
        if resource is None or id(resource) in seen:
            continue
        seen.add(id(resource))
        try:
            resource.close()
        except BaseException as exc:
            if first_error is None:
                first_error = exc
    if first_error is not None and not suppress_errors:
        raise first_error


def close_output_files(*files):
    """Close distinct output handles, including merged stdout/stderr.

    Paths and absent streams need no closing. An error must not leave another
    open output handle behind; propagate the first error after cleanup.
    """
    _close_distinct(file for file in files if not isinstance(file, (str, bytes, os.PathLike, int)))
