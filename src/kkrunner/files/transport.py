"""File operations over a target's generic RPC and binary stream channel."""

import os
import posixpath
import shutil
from contextlib import nullcontext
from functools import partial
from pathlib import Path, PurePosixPath

from kkrunner.targets.contracts import Operation
from kkrunner.files.queries import _sources, checked_files, query_files
from kkrunner.files.snapshots import snapshot_destination, stream_snapshot
from kkrunner.files.transfer import (
    archive_compressions, relative_file_map, relative_transfer_name, send_archive, receive_archive,
    publish_archive, discard_archive, receive_and_publish_archive,
)
from kkrunner.files.fingerprints import FileFingerprint
from kkrunner.files.versions import FileVersion


def requires_file_transfer(target, *, shared_filesystem=False):
    """Whether the workspace requires a separate target file copy."""
    return target.supports_file_transfer and not shared_filesystem


def archive_compression(target):
    """Negotiate with the configured target Python, once per transport."""
    if target.compression is None:
        return ""
    cache = target.runtime_cache
    if archive_compression not in cache:
        requested = ("zstd", "gz") if target.compression == "auto" else (target.compression,)
        local = archive_compressions(requested)
        common = (set(local).intersection(
            target.call(Operation.standalone(archive_compressions), local),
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


def _transfer_files(target, files, source_directory, destination_directory, *, upload,
                          overwrite=True, expected_digests=None, results=None, best_effort=False, digest=True):
    if not target.supports_file_transfer:
        raise NotImplementedError("Target does not transfer files")
    local = Path(source_directory if upload else destination_directory).expanduser().resolve()
    remote = PurePosixPath(posixpath.normpath(os.fspath(destination_directory if upload else source_directory)))
    source_root, destination_root = (local, remote) if upload else (remote, local)
    source_path, destination_path = (Path, PurePosixPath) if upload else (PurePosixPath, Path)
    members = relative_file_map(
        files, source_root, destination_root,
        source_path=source_path, destination_path=destination_path,
    )
    expected = members.keys()
    hashed = (expected if digest else set()) if isinstance(digest, bool) else {
        relative_transfer_name(path, destination_root, destination_path)
        for path in _sources(digest)
    }
    if not hashed <= expected:
        raise ValueError("Digest requested for a file outside the transfer")
    publication = {}
    for path, expected_digest in (expected_digests or {}).items():
        name = relative_transfer_name(path, destination_root, destination_path)
        if name not in expected or name in publication:
            raise ValueError(f"Invalid expected digest destination: {path}")
        if digest is not True:
            hashed.add(name)
        publication[name] = expected_digest
    if not members:
        return {} if results is None else results
    selection = True if hashed == expected else sorted(hashed)
    compression = archive_compression(target)
    if upload:
        digests = target.call_stream(
            Operation.standalone(receive_and_publish_archive), os.fspath(destination_root), compression,
            names=tuple(members), digest=selection,
            stream_from=partial(send_archive, source_root, compression=compression, files=members),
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
        return {os.fspath(destination_root / name): digests[name] for name in members}

    if results is None:
        results = {}
    receipts = {}

    def receive(*, stream):
        nonlocal receipts
        # Keep ownership even if the RPC fails after the callback returns.
        receipts = receive_archive(destination_root, compression, stream=stream,
                                   names=members, digest=selection, best_effort=best_effort)

    try:
        target.call_stream(
            Operation.standalone(send_archive), os.fspath(source_root), compression,
            files=members, allow_member_errors=best_effort, stream_to=receive,
        )
    except BaseException:
        discard_archive(receipts)
        raise
    try:
        publish_archive(receipts, overwrite=overwrite, expected_digests=publication, best_effort=best_effort)
    finally:
        for name in members:
            if name not in receipts:
                continue
            receipt = receipts[name]
            path = destination_root / name
            if isinstance(receipt, str):
                results[os.fspath(path)] = receipt
            else:
                _, _, fingerprint, digest = receipt
                results[os.fspath(path)] = FileVersion(path, FileFingerprint(*fingerprint), digest)
    return results


def put_files(target, files, source_directory, destination_directory, *, digest=True):
    """Upload files; hash all, none, or selected exact destination paths."""
    return _transfer_files(target, files, source_directory, destination_directory,
                                 upload=True, digest=digest)


def get_files(target, files, source_directory, destination_directory, *, results=None, digest=True,
                    overwrite=True, expected_digests=None, best_effort=False):
    """Return one absolute-destination map of FileVersions or error messages.

    An optional results mapping is populated and returned, preserving
    committed publications even when a later publication raises. Best-effort
    transfers record independent member errors as strings in the same map.
    Invalid archives and transport failures still raise for the entire batch.
    Overwrite applies to the whole batch; expected_digests maps exact destination paths to digests.
    Expected digests always require hashing; digest selects additional files
    whose content identity the caller wants to retain.
    """
    return _transfer_files(target, files, source_directory, destination_directory,
                                 upload=False, results=results, digest=digest,
                                 overwrite=overwrite, expected_digests=expected_digests, best_effort=best_effort)


def query_target_files(target, sources, *, root=None, digest=False, additional_sources=None):
    """Observe files through the same operation on either target."""
    options = {}
    if not target.is_local:
        sources = [os.fsdecode(path) for path in _sources(sources)]
        root = None if root is None else os.fsdecode(root)
        if additional_sources is not None:
            additional_sources = [os.fsdecode(path) for path in _sources(additional_sources)]
    if additional_sources is not None:
        options["additional_sources"] = additional_sources
    return checked_files(target.call(
        Operation.standalone(query_files), sources, root=root, digest=digest, **options,
    ))


def snapshot_file(target, source, *, destination=None, source_directory=None, shared_filesystem=False):
    """Read visible contents and publish any destination through one staging path."""
    def read(*, stream):
        return stream.read()

    with (nullcontext(None) if destination is None else snapshot_destination(destination)) as output:
        if target.is_local or shared_filesystem:
            result = stream_snapshot(source, source_directory, stream=output)
        else:
            result = target.call_stream(
                Operation.standalone(stream_snapshot), os.fsdecode(source),
                None if source_directory is None else os.fsdecode(source_directory),
                stream_to=read if output is None else lambda *, stream: shutil.copyfileobj(stream, output),
            )
        return result if destination is None else Path(destination)
