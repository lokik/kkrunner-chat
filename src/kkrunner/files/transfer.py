"""Exact batch transfer declarations and streaming archive primitives."""

from pathlib import PurePath
import os

from kkrunner.files.staging import _temporary_path, _discard_temporary, _publish_staged_file
from kkrunner.files.fingerprints import stat_identity
from kkrunner.files.paths import open_regular_file
from kkrunner.support.decorators import depends_on, portable


def relative_transfer_name(value, directory, path_type=PurePath):
    """Normalize one exact name lexically against its transfer root."""
    path = path_type(os.fsdecode(value))
    if path.is_absolute():
        path = path.relative_to(directory)
    if not path.parts or path.anchor or ".." in path.parts:
        raise ValueError(f"File is outside transfer directory: {value}")
    return path.as_posix()


def relative_file_pairs(files, source_directory, destination_directory, *,
                        source_path=PurePath, destination_path=PurePath):
    """Normalize exact paths without globbing or resolving their identities.

    A single name denotes the same relative path on both sides. A pair
    explicitly specifies a rename. Absolute paths must be within their root.
    """
    source_directory = source_path(source_directory)
    destination_directory = destination_path(destination_directory)

    if isinstance(files, (str, bytes, os.PathLike)):
        files = (files,)
    pairs = {}
    for value in files:
        if isinstance(value, (str, bytes, os.PathLike)):
            source = relative_transfer_name(value, source_directory, source_path)
            destination = source
        else:
            source, destination = value
            source = relative_transfer_name(source, source_directory, source_path)
            destination = relative_transfer_name(destination, destination_directory, destination_path)
        previous = pairs.setdefault(destination, source)
        if previous != source:
            raise ValueError(f"Different sources map to {destination}")
    return tuple((source, destination) for destination, source in pairs.items())


@portable
def archive_reader(stream, compression):
    """Use a standard-library reader that checks the compression trailer at EOF."""
    from contextlib import nullcontext

    if not compression:
        return nullcontext(stream)
    if compression == "gz":
        from gzip import GzipFile
        return GzipFile(fileobj=stream, mode="rb")
    if compression == "bz2":
        from bz2 import BZ2File
        return BZ2File(stream, mode="rb")
    if compression == "xz":
        from lzma import LZMAFile
        return LZMAFile(stream, mode="rb")
    if compression == "zst":
        from compression.zstd import ZstdFile
        return ZstdFile(stream, mode="rb")
    raise ValueError(f"Unknown archive compression: {compression}")


@portable
def archive_compressions(candidates=("gz", "bz2", "xz", "zstd")):
    """Find supported standard-library archive codecs without creating archives."""
    from importlib import import_module
    from sys import version_info

    modules = {"gz": "gzip", "bz2": "bz2", "xz": "lzma", "zstd": "compression.zstd"}
    supported = []
    for name in candidates:
        # tarfile's Zstandard streaming modes were added in Python 3.14.
        if name == "zstd" and version_info < (3, 14):
            continue
        try:
            import_module(modules[name])
        except ImportError:
            continue
        supported.append(name)
    return supported


@portable
def transfer_path(root, name, *, source):
    """Validate an exact archive member, without expanding path patterns."""
    from pathlib import Path, PurePosixPath

    relative = PurePosixPath(name)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"Invalid transfer path: {name}")
    root = Path(root)
    path = root.joinpath(*relative.parts)
    if source:
        path.resolve().relative_to(root)
    elif path.parent.resolve() != path.parent:
        raise ValueError(f"Transfer destination crosses a symbolic link: {path}")
    return path


@portable
@depends_on(transfer_path, open_regular_file, stat_identity)
def send_archive(directory, compression="", *, stream, files, allow_member_errors=False):
    """Stream exact file pairs with tarfile's native codec.

    An incomplete stream is always fatal. When requested, source failures
    outside an in-progress TAR member are reported at the completion marker.
    """
    import json
    import stat
    import tarfile
    from pathlib import Path

    root = Path(directory).resolve()
    failures = {}
    with tarfile.open(fileobj=stream, mode="w|" + compression,
                      format=tarfile.PAX_FORMAT) as archive:
        for value in files:
            source, destination = (value, value) if isinstance(value, str) else value
            writing = False
            try:
                path = transfer_path(root, source, source=True)
                source_stream, before = open_regular_file(path)
                with source_stream:
                    # The receiver preserves content, permissions and mtime,
                    # not source ownership. Use the already verified descriptor.
                    info = tarfile.TarInfo(destination)
                    info.size = before.st_size
                    info.mode = stat.S_IMODE(before.st_mode)
                    info.mtime = before.st_mtime
                    info.pax_headers["kkrunner.mtime_ns"] = str(before.st_mtime_ns)
                    writing = True
                    archive.addfile(info, source_stream)
                    writing = False
                    after = path.stat()
                    if stat_identity(before) != stat_identity(after):
                        raise RuntimeError(f"File changed while transferring: {path}")
            except (OSError, RuntimeError) as exc:
                if writing or not allow_member_errors:
                    raise
                failures[destination] = f"File was not retrieved: {source}: {exc}"
        # A tar EOF by itself is insufficient: closing an archive on an
        # exception can still write a valid trailer.
        marker = tarfile.TarInfo(".kkrunner-complete")
        marker.pax_headers["kkrunner.complete"] = "1"
        if failures:
            marker.pax_headers["kkrunner.failures"] = json.dumps(failures)
        archive.addfile(marker)


@portable
@depends_on(_discard_temporary)
def discard_archive(receipts):
    """Discard any received files that have not been published."""
    for name, receipt in list(receipts.items()):
        if not isinstance(receipt, str) and receipt[0] is not None:
            _discard_temporary(receipt[0])
            del receipts[name]


@portable
@depends_on(transfer_path, _temporary_path, _discard_temporary, discard_archive, archive_reader, stat_identity)
def receive_archive(directory, compression="", *, stream, names, digest=True, best_effort=False):
    """Receive and verify an archive, returning private staged files.

    No destination is replaced here. On success the caller owns the returned
    files; on failure the receiver discards them. In best-effort mode,
    rejected members are error strings in the same map, returned only
    after the entire archive has been verified.
    """
    import hashlib
    import json
    import os
    import tarfile
    from pathlib import Path

    if not isinstance(digest, bool):
        digest = set(digest)
    expected = set(names)
    receipts = {}
    root = Path(directory).resolve()

    try:
        with archive_reader(stream, compression) as decoded:
            with tarfile.open(fileobj=decoded, mode="r|") as archive:
                for member in archive:
                    if member.pax_headers.get("kkrunner.complete") == "1":
                        if not member.isreg() or member.size or member.name != ".kkrunner-complete":
                            raise ValueError("Invalid transfer completion marker")
                        # Include tarfile's read-ahead buffer and verify the
                        # compressed stream's footer before returning stages.
                        size = 2 * tarfile.BLOCKSIZE
                        size += -(archive.fileobj.tell() + size) % tarfile.RECORDSIZE
                        if archive.fileobj.read(size) != bytes(size):
                            raise ValueError("Invalid or incomplete TAR trailer")
                        if archive.fileobj.read(1):
                            raise ValueError("Unexpected data after transfer completion")
                        rejected = json.loads(member.pax_headers.get("kkrunner.failures", "{}"))
                        if not isinstance(rejected, dict) or any(
                            not isinstance(message, str) or not message
                            for message in rejected.values()
                        ) or not rejected.keys() <= expected:
                            raise ValueError("Invalid archive member failures")
                        if rejected and not best_effort:
                            raise ValueError("Unexpected archive member failures")
                        if receipts.keys() | rejected.keys() != expected:
                            raise ValueError("Missing expected files")
                        # A source can change after its TAR member was written.
                        for name, message in rejected.items():
                            receipt = receipts.get(name)
                            if isinstance(receipt, str):
                                continue  # Preserve the local staging error.
                            if receipt is not None:
                                _discard_temporary(receipt[0])
                            receipts[name] = message
                        break
                    name = member.name
                    if name not in expected:
                        raise ValueError(f"Unexpected member in file transfer: {name}")
                    if name in receipts:
                        raise ValueError(f"Duplicate transfer destination: {name}")
                    if not member.isreg():
                        raise ValueError(f"Not a regular archive member: {name}")
                    # Archive read errors invalidate the entire stream.
                    # Local staging errors can reject just this member; tarfile
                    # skips its unread payload before parsing the next header.
                    reading = False
                    try:
                        destination = transfer_path(root, name, source=False)
                        temporary = _temporary_path(destination)
                        hasher = hashlib.sha256() if (digest is True or (
                            digest is not False and name in digest
                        )) else None
                        with temporary.open("xb") as output:
                            receipts[name] = (temporary, destination, None, None)
                            reading = True
                            with archive.extractfile(member) as incoming:
                                while True:
                                    reading = True
                                    chunk = incoming.read(1024 * 1024)
                                    reading = False
                                    if not chunk:
                                        break
                                    output.write(chunk)
                                    if hasher is not None:
                                        hasher.update(chunk)
                        timestamp = int(member.pax_headers["kkrunner.mtime_ns"])
                        os.utime(temporary, ns=(temporary.stat().st_atime_ns, timestamp))
                        os.chmod(temporary, member.mode & 0o777)
                        receipts[name] = (
                            temporary, destination, stat_identity(temporary.stat()),
                            hasher.hexdigest() if hasher is not None else None,
                        )
                    except OSError as exc:
                        if reading or not best_effort:
                            raise
                        receipt = receipts.get(name)
                        if receipt is not None:
                            _discard_temporary(receipt[0])
                        receipts[name] = str(exc)
                else:
                    raise RuntimeError("Incomplete file transfer")
    except BaseException:
        discard_archive(receipts)
        raise
    return receipts


@portable
@depends_on(_publish_staged_file, _discard_temporary, discard_archive)
def publish_archive(receipts, *, conditions=None, best_effort=False):
    """Replace each stage with its final identity or a member error in place.

    A file receipt is (temporary, destination, fingerprint, digest);
    publication removes the temporary path (sets it to None).
    Conditions map member names to (overwrite, expected digest).
    Unpublished stages are discarded even on failure; committed receipts
    remain in the map.
    """
    try:
        if conditions is not None and not conditions.keys() <= receipts.keys():
            raise ValueError("Publication condition for a file outside the transfer")
        # Preserve reverse-order publication.
        for name in reversed(receipts):
            receipt = receipts[name]
            if isinstance(receipt, str):
                continue
            temporary, destination, fingerprint, digest = receipt
            if temporary is None:
                continue
            overwrite, expected_digest = (
                (True, None) if conditions is None else conditions.get(name, (True, None))
            )
            try:
                if expected_digest is not None and digest != expected_digest:
                    raise OSError(f"Historical result files have been overwritten: {destination}")
                final = _publish_staged_file(
                    temporary, destination, overwrite=overwrite, fingerprint=fingerprint,
                )
            except OSError as exc:
                if not best_effort:
                    raise
                _discard_temporary(temporary)
                receipts[name] = str(exc)
            else:
                receipts[name] = (None, destination, final, digest)
    finally:
        discard_archive(receipts)
    return receipts


@portable
@depends_on(receive_archive, publish_archive)
def receive_and_publish_archive(directory, compression="", *, stream, names, digest=True):
    """Remote upload orchestration: receive and publish within one RPC."""
    receipts = receive_archive(directory, compression, stream=stream, names=names, digest=digest)
    return {name: digest for name, (_, _, _, digest) in publish_archive(receipts).items()}
