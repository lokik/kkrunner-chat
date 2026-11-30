"""SSH invocation, streaming and remote file transport."""

from __future__ import annotations

import asyncio
import json
import io
import tempfile
import os
import posixpath
import shlex
import subprocess
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Literal, Tuple

from kkrunner.targets.contracts import Operation
from kkrunner.files.queries import (
    _sources,
    checked_files,
    query_files,
)
from kkrunner.files.snapshots import open_snapshot, snapshot_destination
from kkrunner.files.versions import FileVersion

from kkrunner.files.staging import staged_directory, staged_local_file
from kkrunner.files.transfer import archive_compressions, relative_file_pairs, send_archive, receive_archive, transfer_path
from ...base import Target, _completed_process
from ...rpc import operation_payload, operation_result
from .rpc import operation_command
from .source import portable_bundle


@contextmanager
def _transport_errors(operation):
    """Expose command failures as I/O errors, retaining their diagnostic cause."""
    try:
        yield
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
        message = f"SSH {operation} failed (exit status {exc.returncode})"
        if detail:
            message += f": {detail}"
        raise OSError(message) from exc


class _ArchivePipeReader(io.FileIO):
    """Distinguish a real end of the SSH stream from early parser failure."""

    eof = False

    def readinto(self, buffer):
        count = super().readinto(buffer)
        if count == 0 and len(buffer):
            self.eof = True
        return count

    def readall(self):
        data = super().readall()
        self.eof = True  # A blocking pipe's readall finishes only at EOF.
        return data


@dataclass(frozen=True)
class SshTarget(Target):
    """Target using the system ``ssh`` client."""

    supports_file_transfer = True

    async def _start_framed(self, operation, argument, options, *, mode):
        command = operation_command(operation, python=self.python_command, framed=mode)
        return await self.start(
            (*command, operation_payload((argument,), options)),
            stdin=asyncio.subprocess.PIPE,
        )

    async def open_call(self, operation, request, on_output, *, local_io=None,
                        observe_only=False, output=True):
        from .call import SshCall
        process = await self._start_framed(
            operation, request, {} if output else {"output": False}, mode="execute",
        )
        return SshCall(process, on_output, observe_only=observe_only, output=output)

    async def follow(self, operation, identity, on_output, *, subscription=None, completion=None, **options):
        from .follow import follow_framed_command
        enabled = True if subscription is None else subscription.enabled
        if subscription is not None:
            options["output"] = enabled
        process = await self._start_framed(
            operation, identity, options, mode="follow" if subscription is None else "observe",
        )
        if subscription is None:
            return await follow_framed_command(process, on_output)
        from .call import SshCall
        call = SshCall(process, on_output, observe_only=True, output=enabled)
        return await call.observe(subscription, completion)

    async def call(self, operation: Operation, *args, **kwargs):
        if self.pool_size and type(self) is SshTarget:
            from .sessions import call_pooled
            return await call_pooled(self, operation, *args, **kwargs)
        # Custom transport subclasses and pool_size=0 retain one-shot SSH.
        payload = operation_payload(args, kwargs).encode("utf-8")
        command = operation_command(operation, python=self.python_command)
        with _transport_errors("operation"):
            result = await self.run(command, input=payload)
        return operation_result(result.stdout)

    host: str
    ssh: str = "ssh"
    options: Tuple[str, ...] = ()
    compression: Literal['auto', 'gz', 'bz2', 'xz', 'zstd'] | None = 'auto'
    python_command: Tuple[str, ...] = ("python3",)
    pool_size: int = 4
    pool_idle_seconds: float = 120.0
    kind: Literal["ssh"] = "ssh"

    def __post_init__(self):
        if self.kind != "ssh":
            raise ValueError("SshTarget.kind must be 'ssh'")
        for name in ("host", "ssh"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"SSH {name} must be a nonempty string")
        for name in ("options", "python_command"):
            value = getattr(self, name)
            value = (value,) if isinstance(value, str) else tuple(value)
            if any(not isinstance(item, str) for item in value):
                raise TypeError(f"SSH {name} must contain strings")
            object.__setattr__(self, name, value)
        if not self.python_command:
            raise ValueError("SSH python_command must not be empty")
        if self.compression not in (None, "auto", "gz", "bz2", "xz", "zstd"):
            raise ValueError("Invalid SSH compression")
        # Runtime caches, deliberately excluded from dataclass persistence/identity.
        object.__setattr__(self, "_compression_mode", None)
        object.__setattr__(self, "_home_directory_cache", None)
        if type(self.pool_size) is not int or self.pool_size < 0 or self.pool_size > 64:
            raise ValueError("SSH pool_size must be between 0 and 64")
        if (type(self.pool_idle_seconds) not in (float, int)
                or not 1 <= self.pool_idle_seconds <= 86400):
            raise ValueError("SSH pool_idle_seconds must be between 1 and 86400")

    def close(self):
        """Close sessions for this SSH configuration, including other clients' sessions."""
        from .sessions import close_pool
        close_pool(self)
        object.__setattr__(self, "_compression_mode", None)
        object.__setattr__(self, "_home_directory_cache", None)

    async def home_directory(self):
        if self._home_directory_cache is None:
            with _transport_errors("home directory lookup"):
                object.__setattr__(self, "_home_directory_cache", await super().home_directory())
        return self._home_directory_cache

    async def _archive_compression(self):
        """Negotiate with the configured target Python, once per transport."""
        if self.compression is None:
            return ""
        if self._compression_mode is None:
            requested = ("zstd", "gz") if self.compression == "auto" else (self.compression,)
            local = archive_compressions(requested)
            common = (set(local).intersection(
                await self.call(Operation.standalone(archive_compressions), local),
            ) if local else set())
            for name in requested:
                if name in common:
                    object.__setattr__(self, "_compression_mode", "zst" if name == "zstd" else name)
                    break
            else:
                raise ValueError(
                    f"Archive compression {self.compression!r} is not supported on both hosts"
                )
        return self._compression_mode

    def _command(self, argv, cwd=None):
        command = shlex.join([os.fspath(arg) for arg in argv])
        if cwd is not None:
            command = "cd {} && exec {}".format(shlex.quote(os.fspath(cwd)), command)
        return [self.ssh, *self.options, self.host, command]

    async def start(self, argv, *, cwd=None, stdin=None):
        return await asyncio.create_subprocess_exec(
            *self._command(argv, cwd),
            stdin=stdin,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    async def run(self, argv, *, cwd=None, input=None, check=True):
        command = self._command(argv, cwd)
        process = await self.start(
            argv,
            cwd=cwd,
            stdin=asyncio.subprocess.PIPE if input is not None else None,
        )
        return await _completed_process(process, command, input=input, check=check)

    async def put_file(self, source, destination):
        """Use the same archive receiver and staging as a multi-file upload."""
        source = Path(source).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = PurePosixPath(destination)
        receipts = await self.put_files(
            [(source.name, destination.name)],
            source_directory=source.parent, destination_directory=destination.parent,
        )
        digest, = receipts.values()
        return digest

    async def get_file(self, source, destination, *, source_directory=None, expected_digest=None, overwrite=True,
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

        receipts = await self._transfer_files(
            [(member, destination.name)], root, destination.parent,
            upload=False, expected_digest=expected_digest, overwrite=overwrite, digest=digest,
        )
        version, = receipts.values()
        if expected_digest is not None or not overwrite:
            # Preserve the explicit historical pathname's namespace.
            return FileVersion(destination, version.fingerprint, version.digest)
        return version

    async def put_directory(self, source, destination):
        source = Path(source)
        if source.is_symlink() or not source.is_dir():
            raise ValueError(f"Directory source is invalid: {source}")
        return await self._transfer_directory(source, destination, upload=True)

    async def get_directory(self, source, destination, *, source_directory=None):
        return await self._transfer_directory(source, destination, upload=False,
                                              source_directory=source_directory)

    async def _transfer_directory(self, source, destination, *, upload, source_directory=None):
        compression = await self._archive_compression()
        scope = nullcontext(destination) if upload else staged_directory(destination)
        with scope as directory:
            if upload:
                command = self._archive_command(receive_archive, directory, compression, tree=True)
                local = partial(send_archive, source, compression=compression, tree=True)
            else:
                command = self._archive_command(send_archive, source, compression, tree=True,
                                                source_directory=source_directory)
                local = partial(receive_archive, directory, compression=compression, tree=True,
                                publish=False)
            with _transport_errors("directory transfer"):
                digest = await self._transfer_tar(command, local, upload=upload)
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(ch not in "0123456789abcdef" for ch in digest)):
                raise OSError("Invalid directory transfer receipt")
        return digest

    async def snapshot_file(self, source, *, destination=None, source_directory=None):
        entrypoint, definitions = portable_bundle(open_snapshot)
        root = None if source_directory is None else os.fsdecode(source_directory)
        script = "".join(code for _, code in definitions) + (
            f"\nimport shutil, sys\nwith {entrypoint}(sys.argv[1], {root!r}) as source:\n"
            "    shutil.copyfileobj(source, sys.stdout.buffer)\n"
        )
        command = self._command((*self.python_command, "-c", script, os.fsdecode(source)))
        scope = nullcontext(asyncio.subprocess.PIPE) if destination is None else snapshot_destination(destination)
        with scope as out, _transport_errors(f"snapshot {source}"):
            process = await asyncio.create_subprocess_exec(
                *command, stdout=out, stderr=asyncio.subprocess.PIPE,
            )
            result = await _completed_process(process, command)
            if destination is None:
                return result.stdout
        return Path(destination)

    async def query_files(self, sources, *, root=None, digest=False):
        results = await self.call(
            Operation.standalone(query_files),
            [os.fsdecode(path) for path in _sources(sources)],
            root=None if root is None else os.fsdecode(root),
            digest=digest,
        )
        return checked_files(results)

    async def _transfer_tar(self, command, local, *, upload, producer_input=None):
        """Connect the local blocking archive function directly to one SSH process."""
        read_fd, write_fd = os.pipe()
        raw_reader = _ArchivePipeReader(read_fd, "rb")
        with io.BufferedReader(raw_reader) as reader, os.fdopen(write_fd, "wb") as writer:
            stream, child = (writer, reader) if upload else (reader, writer)
            process = await asyncio.create_subprocess_exec(
                *command,
                stdin=child if upload else (
                    asyncio.subprocess.DEVNULL if producer_input is None else producer_input
                ),
                stdout=asyncio.subprocess.PIPE if upload else child,
                stderr=asyncio.subprocess.PIPE,
            )
            child.close()

            def work():
                with stream:
                    return local(stream=stream)

            worker = asyncio.create_task(asyncio.to_thread(work))
            remote = asyncio.create_task(process.communicate())
            try:
                try:
                    result = await asyncio.shield(worker)
                except Exception as exc:
                    # If the channel ended, its native exit status explains
                    # a truncated archive or refused input. Otherwise stop
                    # SSH in the finally block and preserve the local error.
                    if raw_reader.eof or (upload and isinstance(exc, (BrokenPipeError, ConnectionResetError))):
                        _, stderr = await asyncio.shield(remote)
                        if process.returncode:
                            raise subprocess.CalledProcessError(
                                process.returncode, command, stderr=stderr,
                            ) from exc
                    if isinstance(exc, OSError):
                        raise
                    raise OSError(f"Local archive transfer failed: {exc}") from exc
                stdout, stderr = await asyncio.shield(remote)
                if process.returncode:
                    raise subprocess.CalledProcessError(process.returncode, command, stderr=stderr)
                if not upload:
                    return result
                try:
                    return json.loads(stdout)
                except (ValueError, TypeError) as exc:
                    raise OSError("Invalid archive transfer receipt") from exc
            finally:
                if process.returncode is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                # Killing SSH releases pipe I/O. The local worker must finish
                # before its caller can discard or publish any staging paths.
                cleanup = asyncio.gather(worker, remote, return_exceptions=True)
                cancelled = False
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        cancelled = True
                if cancelled:
                    raise asyncio.CancelledError

    def _archive_command(self, function, directory, compression, *, tree=False, source_directory=None):
        """Build the remote entry point; local calls use ordinary Python objects."""
        entrypoint, definitions = portable_bundle(function)
        arguments = "stream=sys.stdin.buffer"
        if function is send_archive:
            arguments = "stream=sys.stdout.buffer"
            if not tree:
                arguments += ", files=json.load(sys.stdin.buffer)"
            if source_directory is not None:
                arguments += f", source_directory={os.fspath(source_directory)!r}"
        script = "".join(source for _, source in definitions) + (
            f"\nimport json, sys\nresult = {entrypoint}(sys.argv[1], sys.argv[2], sys.argv[3] == '1', {arguments})\n"
            "if result is not None:\n    json.dump(result, sys.stdout)\n"
        )
        return self._command((*self.python_command, "-c", script, os.fspath(directory),
                              compression, str(int(tree))))

    async def _transfer_files(self, files, source_directory, destination_directory, *, upload,
                              expected_digest=None, overwrite=True, published=None, digest=True):
        if expected_digest is not None and not digest:
            raise ValueError("Expected digest requires content hashing")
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
        compression = await self._archive_compression()
        if upload:
            command = self._archive_command(receive_archive, destination_root, compression)
            local = partial(send_archive, source_root, compression=compression, files=pairs)
            with _transport_errors("file transfer"):
                digests = await self._transfer_tar(command, local, upload=True)
            if not isinstance(digests, dict) or digests.keys() != {target for _, target in pairs}:
                raise OSError("Incomplete file transfer receipt")
            if any(not isinstance(digest, str) or len(digest) != 64
                   or any(ch not in "0123456789abcdef" for ch in digest)
                   for digest in digests.values()):
                raise OSError("Invalid file transfer digest")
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
            # The context has completed atomic publication and verified the
            # final fingerprint. Extraction alone cannot publish a receipt.
            versions[os.fspath(receipt.destination)] = FileVersion(
                receipt.destination, receipt.fingerprint, receipt.digest,
            )

        with ExitStack() as stages:
            for source, target in pairs:
                destination = transfer_path(destination_root, target, source=False)
                received = SimpleNamespace(source=source, destination=destination,
                                           fingerprint=None, digest=None)
                temporary = stages.enter_context(stage(received))
                receipts[temporary.relative_to(destination_root).as_posix()] = received
            command = self._archive_command(send_archive, source_root, compression)
            local = partial(receive_archive, destination_root, compression=compression,
                            publish=False, staged_receipts=receipts, digest=digest)
            with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as manifest:
                json.dump([(receipt.source, name) for name, receipt in receipts.items()],
                          manifest)
                manifest.seek(0)
                with _transport_errors("file transfer"):
                    await self._transfer_tar(
                        command, local, upload=False, producer_input=manifest,
                    )
            if expected_digest is not None:
                received, = receipts.values()
                if received.digest != expected_digest:
                    raise OSError(f"Historical result files have been overwritten: {received.destination}")
        return {os.fspath(receipt.destination): versions[os.fspath(receipt.destination)]
                for receipt in receipts.values()}

    async def put_files(self, files, source_directory, destination_directory):
        return await self._transfer_files(files, source_directory, destination_directory, upload=True)

    async def get_files(self, files, source_directory, destination_directory, *, published=None, digest=True):
        return await self._transfer_files(files, source_directory, destination_directory,
                                          upload=False, published=published, digest=digest)


