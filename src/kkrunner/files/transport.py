"""File operations over a target's generic RPC and binary stream channel."""

import asyncio
import os
import posixpath
import shutil
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

from kkrunner.targets.contracts import Operation
from kkrunner.files.queries import _sources, checked_files, query_files
from kkrunner.files.snapshots import local_snapshot, snapshot_destination, stream_snapshot
from kkrunner.files.staging import staged_local_file
from kkrunner.files.transfer import archive_compressions, relative_file_pairs, send_archive, receive_archive, transfer_path
from kkrunner.files.versions import FileVersion


def requires_file_transfer(target, *, shared_filesystem=False):
    """Whether the workspace requires a separate target file copy."""
    return target.supports_file_transfer and not shared_filesystem


async def archive_compression(target):
    """Negotiate with the configured target Python, once per transport."""
    if target.compression is None:
        return ""
    if target._compression_mode is None:
        requested = ("zstd", "gz") if target.compression == "auto" else (target.compression,)
        local = archive_compressions(requested)
        common = (set(local).intersection(
            await target.call(Operation.standalone(archive_compressions), local),
        ) if local else set())
        for name in requested:
            if name in common:
                object.__setattr__(target, "_compression_mode", "zst" if name == "zstd" else name)
                break
        else:
            raise ValueError(
                f"Archive compression {target.compression!r} is not supported on both hosts"
            )
    return target._compression_mode


async def put_file(target, source, destination):
    """Use the same archive receiver and staging as a multi-file upload."""
    source = Path(source).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    destination = PurePosixPath(destination)
    receipts = await put_files(
        target, [(source.name, destination.name)],
        source_directory=source.parent, destination_directory=destination.parent,
    )
    digest, = receipts.values()
    return digest


async def get_file(target, source, destination, *, source_directory=None, expected_digest=None, overwrite=True,
                   digest=True):
    """Return the version of the published file, optionally verifying identity.

    Historical retrieval verifies the received bytes before the final
    exclusive publication. It does not reopen the file to compute a hash.
    """
    source = PurePosixPath(posixpath.normpath(os.fspath(source)))
    destination = Path(destination)
    # Exact absolute names have no caller-supplied source root. The
    # directory of an explicit symlink is not a confinement boundary.
    if source_directory is None:
        root = PurePosixPath(source.anchor) if source.is_absolute() else source.parent
        member = source.relative_to(root)
    else:
        root = PurePosixPath(posixpath.normpath(os.fspath(source_directory)))
        if not root.is_absolute():
            raise ValueError("A confined source directory must be absolute")
        member = source.relative_to(root) if source.is_absolute() else source
        if not member.parts or ".." in member.parts:
            raise ValueError(f"File is outside transfer directory: {source}")

    receipts = await _transfer_files(
        target, [(member, destination.name)], root, destination.parent,
        upload=False, expected_digest=expected_digest, overwrite=overwrite, digest=digest,
    )
    version, = receipts.values()
    if expected_digest is not None or not overwrite:
        # Preserve the explicit historical pathname's namespace.
        return FileVersion(destination, version.fingerprint, version.digest)
    return version


async def _transfer_files(target, files, source_directory, destination_directory, *, upload,
                          expected_digest=None, overwrite=True, published=None, digest=True):
    if expected_digest is not None and not digest:
        raise ValueError("Expected digest requires content hashing")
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
    if (expected_digest is not None or not overwrite) and (upload or len(pairs) != 1):
        raise ValueError("Verified or exclusive publication requires one local destination")
    if not pairs:
        return {}
    compression = await archive_compression(target)
    if upload:
        names = {name for _, name in pairs}
        if isinstance(digest, bool):
            hashed = names if digest else set()
        else:
            hashed = {name for _, name in relative_file_pairs(
                digest, destination_root, destination_root,
                source_path=PurePosixPath, destination_path=PurePosixPath,
            )}
            if not hashed <= names:
                raise ValueError("Digest requested for a file outside the upload")
        digests = await target.call_stream(
            Operation.standalone(receive_archive), os.fspath(destination_root), compression,
            digest=True if hashed == names else sorted(hashed),
            stream_from=partial(send_archive, source_root, compression=compression, files=pairs),
        )
        if not isinstance(digests, dict) or digests.keys() != names:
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

    # The caller owns publication and the local receiver writes into its
    # staging receipts directly. Only the remote producer needs JSON.
    receipts = {}
    versions = {} if published is None else published

    @contextmanager
    def stage(receipt):
        with staged_local_file(receipt.destination, overwrite=overwrite, receipt=receipt) as temporary:
            yield temporary
        versions[os.fspath(receipt.destination)] = FileVersion(
            receipt.destination, receipt.fingerprint, receipt.digest,
        )

    with ExitStack() as stages:
        for source, name in pairs:
            destination = transfer_path(destination_root, name, source=False)
            receipt = SimpleNamespace(source=source, destination=destination,
                                      fingerprint=None, digest=None)
            temporary = stages.enter_context(stage(receipt))
            receipts[temporary.relative_to(destination_root).as_posix()] = receipt
        await target.call_stream(
            Operation.standalone(send_archive), os.fspath(source_root), compression,
            files=[(receipt.source, name) for name, receipt in receipts.items()],
            stream_to=partial(receive_archive, destination_root, compression=compression,
                              publish=False, staged_receipts=receipts, digest=digest),
        )
        if expected_digest is not None:
            receipt, = receipts.values()
            if receipt.digest != expected_digest:
                raise OSError(f"Historical result files have been overwritten: {receipt.destination}")
    return {os.fspath(receipt.destination): versions[os.fspath(receipt.destination)]
            for receipt in receipts.values()}


async def put_files(target, files, source_directory, destination_directory, *, digest=True):
    """Upload files; hash all, none, or selected exact destination paths."""
    return await _transfer_files(target, files, source_directory, destination_directory,
                                 upload=True, digest=digest)


async def get_files(target, files, source_directory, destination_directory, *, published=None, digest=True):
    return await _transfer_files(target, files, source_directory, destination_directory,
                                 upload=False, published=published, digest=digest)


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
