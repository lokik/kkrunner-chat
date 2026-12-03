"""Exact batch transfer declarations and streaming archive primitives."""

import os

from kkrunner.files.staging import _temporary_path, _discard_temporary, _publish_staged_file
from kkrunner.files.fingerprints import stat_identity
from kkrunner.files.paths import open_regular_file
from kkrunner.support.decorators import depends_on, portable


def relative_transfer_name(value, directory):
    """Normalize one exact name lexically against its transfer root."""
    path = type(directory)(os.fsdecode(value))
    if path.is_absolute():
        path = path.relative_to(directory)
    if not path.parts or path.anchor or ".." in path.parts:
        raise ValueError(f"File is outside transfer directory: {value}")
    return path.as_posix()


def archive_members(files, source_directory, destination_directory):
    """Encode the already selected transfers, without merging or changing their identity."""
    from kkrunner.files.versions import FileVersion

    members = {}
    for source, destination, identity in files:
        source = relative_transfer_name(source, source_directory)
        destination = relative_transfer_name(destination, destination_directory)
        if destination in members:
            raise ValueError(f"Duplicate transfer destination: {destination}")
        if isinstance(identity, FileVersion):
            identity = identity.digest or identity.fingerprint
        if isinstance(identity, (list, tuple)):
            identity = tuple(identity)
            if len(identity) != 6:
                raise ValueError(f"Invalid source fingerprint for {destination}")
        elif type(identity) not in (bool, str):
            raise TypeError("Transfer identity must be bool, digest or fingerprint")
        members[destination] = source, identity
    return members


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

    Files map normalized destinations to (source, digest policy). An incomplete stream
    is always fatal. When requested, source failures
    outside an in-progress TAR member are reported at the completion marker.
    """
    import json
    import os
    import stat
    import tarfile
    from pathlib import Path

    root = Path(directory).resolve()
    failures = {}
    with tarfile.open(fileobj=stream, mode="w|" + compression,
                      format=tarfile.PAX_FORMAT) as archive:
        for destination, (source, identity) in files.items():
            writing = False
            try:
                path = transfer_path(root, source, source=True)
                try:
                    source_stream, before = open_regular_file(
                        path, observed_mode=identity[2] if isinstance(identity, (list, tuple)) else None)
                except ValueError as exc:
                    if not allow_member_errors:
                        raise
                    raise OSError(str(exc)) from exc
                with source_stream:
                    if isinstance(identity, (list, tuple)) and stat_identity(before) != tuple(identity):
                        raise OSError(f"File differs from captured fingerprint: {path}")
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
                    after = os.fstat(source_stream.fileno())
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
def receive_archive(directory, compression="", *, stream, files, best_effort=False, sync=False):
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

    expected = files.keys()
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
                    temporary = None
                    try:
                        destination = transfer_path(root, name, source=False)
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        path = _temporary_path(destination)
                        identity = files[name][1]
                        hasher = hashlib.sha256() if identity is True or isinstance(identity, str) else None
                        with path.open("xb") as output:
                            temporary = path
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
                            output.flush()
                            timestamp = int(member.pax_headers["kkrunner.mtime_ns"])
                            os.utime(temporary, ns=(os.fstat(output.fileno()).st_atime_ns, timestamp))
                            os.chmod(temporary, member.mode & 0o777)
                            if sync:
                                os.fsync(output.fileno())
                            receipts[name] = (
                                temporary, destination, stat_identity(os.fstat(output.fileno())),
                                hasher.hexdigest() if hasher is not None else None,
                            )
                    except BaseException as exc:
                        if temporary is not None:
                            _discard_temporary(temporary)
                        if reading or not best_effort or not isinstance(exc, OSError):
                            raise
                        receipts[name] = str(exc)
                else:
                    raise RuntimeError("Incomplete file transfer")
    except BaseException:
        discard_archive(receipts)
        raise
    return receipts


@portable
@depends_on(_publish_staged_file, _discard_temporary, discard_archive)
def publish_archive(receipts, files, *, overwrite=True, best_effort=False):
    """Replace each stage with its final identity or a member error in place.

    A file receipt is (temporary, destination, fingerprint, digest);
    publication removes the temporary path (sets it to None).
    String policies bind publication to an expected content identity.
    Unpublished stages are discarded even on failure; committed receipts
    remain in the map.
    """
    try:
        # Preserve reverse-order publication.
        for name in reversed(receipts):
            receipt = receipts[name]
            if isinstance(receipt, str):
                continue
            temporary, destination, fingerprint, digest = receipt
            expected_digest = files[name][1]
            try:
                if isinstance(expected_digest, str) and digest != expected_digest:
                    raise OSError(f"Transferred file differs from expected digest: {destination}")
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
    except BaseException:
        discard_archive(receipts)
        raise


@portable
@depends_on(receive_archive, publish_archive)
def receive_and_publish_archive(directory, compression="", *, stream, files, overwrite=True):
    """Remote upload orchestration: receive and publish within one RPC."""
    receipts = receive_archive(directory, compression, stream=stream, files=files)
    publish_archive(receipts, files, overwrite=overwrite)
    return {name: {"fingerprint": receipt[2], "digest": receipt[3]} for name, receipt in receipts.items()}
