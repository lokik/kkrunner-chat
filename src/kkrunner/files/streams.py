"""Execution-owned output streams, kept separate from file declarations."""

from __future__ import annotations

from kkrunner.support.decorators import portable


@portable
def validate_offsets(paths, offsets):
    """Validate the FOLLOW cursor shape independently of available bytes."""
    if not isinstance(offsets, dict) or offsets.keys() != paths.keys():
        raise ValueError("Invalid stream offsets")
    for kind, offset in offsets.items():
        if offset is not None and (type(offset) is not int or offset < 0):
            raise ValueError(f"Invalid {kind} output offset")


@portable
def select_stream_paths(paths, *, include_unnamed=False):
    """Select distinct named channels in declaration order.

    Unnamed channels are independent live streams when explicitly retained.
    Compare absolute normalized path names, without resolving symlinks or
    inspecting files that may not exist yet. Keep the first role of a merge.
    """
    import os

    selected = {}
    seen = set()
    for kind, path in paths.items():
        if path is None:
            if include_unnamed:
                selected[kind] = None
            continue
        path = os.fspath(path)
        key = os.path.abspath(path)
        if key not in seen:
            selected[kind] = path
            seen.add(key)
    return selected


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


@portable
async def deliver_output(sink, data):
    """Deliver a chunk completely before the caller advances its cursor."""
    import inspect

    written = sink.write(data)
    if inspect.isawaitable(written):
        written = await written
    if written is not None and written != len(data):
        raise OSError("Incomplete process output write")
    sink.flush()


@portable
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
