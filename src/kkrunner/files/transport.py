"""File operations over a target's generic RPC and binary stream channel."""

import os
import posixpath
import shutil
import stat
from contextlib import nullcontext
from functools import partial
from pathlib import Path, PurePosixPath

from kkrunner.targets.contracts import Operation
from kkrunner.files.queries import _sources, decode_files, query_files
from kkrunner.files.snapshots import stream_snapshot
from kkrunner.files.staging import atomic_writer
from kkrunner.files.transfer import (
    archive_compressions, archive_members, send_archive, receive_archive,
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
        remote = target.call(Operation.standalone(archive_compressions), local) if local else ()
        name = next((name for name in local if name in remote), None)
        if name is None:
            raise ValueError(
                f"Archive compression {target.compression!r} is not supported on both hosts"
            )
        cache[archive_compression] = "zst" if name == "zstd" else name
    return cache[archive_compression]


def _transfer_files(target, files, source_directory, destination_directory, *, upload,
                          overwrite=True, results=None, best_effort=False, sync=False):
    if not target.supports_file_transfer:
        raise NotImplementedError("Target does not transfer files")
    local = Path(source_directory if upload else destination_directory).expanduser().resolve()
    remote = PurePosixPath(posixpath.normpath(os.fspath(destination_directory if upload else source_directory)))
    source_root, destination_root = (local, remote) if upload else (remote, local)
    members = archive_members(files, source_root, destination_root)
    if not members:
        return {} if results is None else results
    compression = archive_compression(target)
    if upload:
        receipts = target.call_stream(
            Operation.standalone(receive_and_publish_archive), os.fspath(destination_root), compression,
            files=members, overwrite=overwrite,
            stream_from=partial(send_archive, source_root, compression=compression, files=members),
        )
        if not isinstance(receipts, dict) or receipts.keys() != members.keys():
            raise OSError("Incomplete file transfer receipt")
        uploaded = {}
        for name, (_, policy) in members.items():
            try:
                version = FileVersion.from_dict(receipts[name])
                if (version.fingerprint is None or any(type(value) is not int for value in version.fingerprint)
                        or not stat.S_ISREG(version.fingerprint.mode)):
                    raise ValueError("Invalid destination fingerprint")
            except (TypeError, ValueError, KeyError) as exc:
                raise OSError("Invalid file transfer receipt") from exc
            value = version.digest
            valid = (value is None if policy is False or isinstance(policy, tuple) else
                     isinstance(value, str) and len(value) == 64
                     and all(ch in "0123456789abcdef" for ch in value)
                     and (policy is True or value == policy))
            if not valid:
                raise OSError("Invalid file transfer digest")
            uploaded[os.fspath(destination_root / name)] = version
        return uploaded

    if results is None:
        results = {}
    receipts = {}

    def receive(*, stream):
        nonlocal receipts
        # Keep ownership even if the RPC fails after the callback returns.
        receipts = receive_archive(destination_root, compression, stream=stream,
                                   files=members, best_effort=best_effort, sync=sync)

    try:
        target.call_stream(
            Operation.standalone(send_archive), os.fspath(source_root), compression,
            files=members, allow_member_errors=best_effort, stream_to=receive,
        )
    except BaseException:
        discard_archive(receipts)
        raise
    try:
        publish_archive(receipts, members, overwrite=overwrite, best_effort=best_effort)
    finally:
        for name in members:
            if (receipt := receipts.get(name)) is None:
                continue
            results[os.fspath(destination_root / name)] = (
                receipt if isinstance(receipt, str) else FileVersion(FileFingerprint(*receipt[2]), receipt[3])
            )
    return results


def put_files(target, files, source_directory, destination_directory, *, overwrite=True):
    """Upload exact members, returning the published target identities."""
    return _transfer_files(target, files, source_directory, destination_directory,
                           upload=True, overwrite=overwrite)


def get_files(target, files, source_directory, destination_directory, *, results=None,
                    overwrite=True, best_effort=False, sync=False):
    """Return one absolute-destination map of FileVersions or error messages.

    An optional results mapping is populated and returned, preserving
    committed publications even when a later publication raises. Best-effort
    transfers record independent member errors as strings in the same map.
    Invalid archives and transport failures still raise for the entire batch.
    Each member is (source, destination, digest policy): False omits hashing,
    True hashes the contents, a string requires that digest before publication;
    a fingerprint binds the opened source without hashing.
    Overwrite applies to the whole batch.
    """
    return _transfer_files(target, files, source_directory, destination_directory,
                                 upload=False, results=results,
                                 overwrite=overwrite, best_effort=best_effort, sync=sync)


def query_target_files(target, sources, *, digest=False, fingerprints=None):
    """Observe concrete files on either target, retaining per-path OSError results."""
    if not target.is_local:
        sources = [os.fsdecode(path) for path in _sources(sources)]
    return decode_files(target.call(
        Operation.standalone(query_files), sources, digest=digest,
        **({"fingerprints": fingerprints} if fingerprints else {}),
    ))


def snapshot_file(target, source, *, destination=None, source_directory=None, shared_filesystem=False):
    """Read visible contents and publish any destination through one staging path."""
    def read(*, stream):
        return stream.read()

    if destination is not None:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
    with (nullcontext(None) if destination is None else atomic_writer(destination)) as output:
        if target.is_local or shared_filesystem:
            result = stream_snapshot(source, source_directory, stream=output)
        else:
            result = target.call_stream(
                Operation.standalone(stream_snapshot), os.fsdecode(source),
                None if source_directory is None else os.fsdecode(source_directory),
                stream_to=read if output is None else lambda *, stream: shutil.copyfileobj(stream, output),
            )
        return result if destination is None else destination
