"""File operations over a target's generic RPC and binary stream channel."""

import asyncio
import os
import posixpath
import shutil
from contextlib import nullcontext
from functools import partial
from pathlib import Path, PurePosixPath

from kkrunner.targets.contracts import Operation
from kkrunner.files.queries import _sources, checked_files, query_files
from kkrunner.files.snapshots import local_snapshot, snapshot_destination, stream_snapshot
from kkrunner.files.transfer import (
    archive_compressions, relative_file_pairs, send_archive, receive_archive,
    publish_archive, discard_archive, receive_and_publish_archive,
)
from kkrunner.files.versions import FileVersion


def requires_file_transfer(target, *, shared_filesystem=False):
    """Whether the workspace requires a separate target file copy."""
    return target.supports_file_transfer and not shared_filesystem


async def archive_compression(target):
    """Negotiate with the configured target Python, once per transport."""
    if target.compression is None:
        return ""
    cache = target.runtime_cache
    if archive_compression not in cache:
        requested = ("zstd", "gz") if target.compression == "auto" else (target.compression,)
        local = archive_compressions(requested)
        common = (set(local).intersection(
            await target.call(Operation.standalone(archive_compressions), local),
        ) if local else set())
        for name in requested:
            if name in common:
                cache[archive_compression] = "zst" if name == "zstd" else name
                break
        else:
            raise ValueError(
                f"Archive compression {target.compression!r} is not supported on both hosts"
            )
    return cache[archive_compression]


async def _transfer_files(target, files, source_directory, destination_directory, *, upload,
                          conditions=None, failures=None, published=None, digest=True):
    if not target.supports_file_transfer:
        raise NotImplementedError("Target does not transfer files")
    local = Path(source_directory if upload else destination_directory).expanduser().resolve()
    remote = PurePosixPath(posixpath.normpath(os.fspath(destination_directory if upload else source_directory)))
    source_root, destination_root = (local, remote) if upload else (remote, local)
    source_path, destination_path = (Path, PurePosixPath) if upload else (PurePosixPath, Path)
    pairs = relative_file_pairs(
        files, source_root, destination_root,
        source_path=source_path, destination_path=destination_path,
    )
    names = tuple(name for _, name in pairs)
    expected = set(names)
    hashed = (expected if digest else set()) if isinstance(digest, bool) else {
        name for _, name in relative_file_pairs(
            digest, destination_root, destination_root,
            source_path=destination_path, destination_path=destination_path,
        )
    }
    if not hashed <= expected:
        raise ValueError("Digest requested for a file outside the transfer")
    publication = {}
    for path, condition in (conditions or {}).items():
        (_, name), = relative_file_pairs(
            (path,), destination_root, destination_root,
            source_path=destination_path, destination_path=destination_path,
        )
        if name not in expected or name in publication:
            raise ValueError(f"Invalid publication condition: {path}")
        if condition[1] is not None and name not in hashed:
            raise ValueError("Expected digest requires content hashing")
        publication[name] = condition
    if not pairs:
        return {}
    selection = True if hashed == expected else sorted(hashed)
    compression = await archive_compression(target)
    if upload:
        digests = await target.call_stream(
            Operation.standalone(receive_and_publish_archive), os.fspath(destination_root), compression,
            names=names, digest=selection,
            stream_from=partial(send_archive, source_root, compression=compression, files=pairs),
        )
        if not isinstance(digests, dict) or digests.keys() != expected:
            raise OSError("Incomplete file transfer receipt")
        for name, value in digests.items():
            if name in hashed:
                if (not isinstance(value, str) or len(value) != 64
                        or any(ch not in "0123456789abcdef" for ch in value)):
                    raise OSError("Invalid file transfer digest")
            elif value is not None:
                raise OSError("Unexpected file transfer digest")
        return {os.fspath(destination_root.joinpath(*PurePosixPath(target).parts)): digests[target]
                for _, target in pairs}

    receipts = {}
    completed = {}
    rejected = None if failures is None else {}

    def receive(*, stream):
        # Keep ownership even if the RPC fails after the callback returns.
        receipts.update(receive_archive(destination_root, compression, stream=stream,
                                        names=names, digest=selection, failures=rejected))

    try:
        await target.call_stream(
            Operation.standalone(send_archive), os.fspath(source_root), compression,
            files=pairs, allow_member_errors=rejected is not None, stream_to=receive,
        )
        publish_archive(receipts, conditions=publication, published=completed, failures=rejected)
        if failures is not None:
            failures.update((os.fspath(destination_root / name), message)
                            for name, message in rejected.items())
    finally:
        # Only an RPC failure can leave stages here; publication consumes them.
        discard_archive(receipts)
        versions = {}
        for name, (fingerprint, digest) in completed.items():
            path = destination_root / name
            versions[os.fspath(path)] = FileVersion(path, fingerprint, digest)
        if published is not None:
            published.update(versions)
    return {os.fspath(destination_root / name): versions[os.fspath(destination_root / name)]
            for name in names if name in completed}


async def put_files(target, files, source_directory, destination_directory, *, digest=True):
    """Upload files; hash all, none, or selected exact destination paths."""
    return await _transfer_files(target, files, source_directory, destination_directory,
                                 upload=True, digest=digest)


async def get_files(target, files, source_directory, destination_directory, *, published=None, digest=True,
                    conditions=None, failures=None):
    """Publish exact files and return destination-keyed FileVersions.

    If supplied, published receives each verified local publication, even
    when a later publication fails. An invalid archive publishes nothing.
    With digest=False, receipts contain only metadata identity. Conditions
    map exact destination paths to (overwrite, expected digest). Supplying
    failures collects independent member errors by absolute destination;
    transport or invalid-archive failures still raise for the entire batch.
    """
    return await _transfer_files(target, files, source_directory, destination_directory,
                                 upload=False, published=published, digest=digest,
                                 conditions=conditions, failures=failures)


async def query_target_files(target, sources, *, root=None, digest=False):
    """Observe files through the same operation on either target."""
    if not target.is_local:
        sources = [os.fsdecode(path) for path in _sources(sources)]
        root = None if root is None else os.fsdecode(root)
    return checked_files(await target.call(
        Operation.standalone(query_files), sources, root=root, digest=digest,
    ))


async def snapshot_file(target, source, *, destination=None, source_directory=None):
    if target.is_local:
        return await asyncio.to_thread(local_snapshot, source, destination=destination,
                                       source_directory=source_directory)

    def read(*, stream):
        return stream.read()

    with (nullcontext(None) if destination is None else snapshot_destination(destination)) as output:
        result = await target.call_stream(
            Operation.standalone(stream_snapshot), os.fsdecode(source),
            None if source_directory is None else os.fsdecode(source_directory),
            stream_to=read if output is None else lambda *, stream: shutil.copyfileobj(stream, output),
        )
        return result if destination is None else Path(destination)
