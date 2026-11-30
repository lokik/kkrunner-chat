"""SSH invocation, streaming and remote file transport."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import os
import posixpath
import shlex
import subprocess
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Literal, Tuple

from kkrunner.targets.contracts import Operation
from kkrunner.files.queries import (
    _sources,
    checked_files,
    query_files,
)
from kkrunner.files.snapshots import snapshot_destination
from kkrunner.files.versions import FileVersion

from kkrunner.files.staging import staged_local_file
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

    async def get_file(self, source, destination, *, source_directory=None, expected_digest=None, overwrite=True):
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
            upload=False, expected_digest=expected_digest, overwrite=overwrite,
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
        producer = self._archive_command(send_archive, source, compression, remote=not upload, tree=True,
                                         source_directory=source_directory)
        consumer = self._archive_command(receive_archive, destination, compression, remote=upload, tree=True)
        with _transport_errors("directory transfer"):
            receipt = await self._transfer_tar(producer, consumer)
        try:
            digest = json.loads(receipt)
        except (ValueError, TypeError) as exc:
            raise OSError("Invalid directory transfer receipt") from exc
        if (not isinstance(digest, str) or len(digest) != 64
                or any(ch not in "0123456789abcdef" for ch in digest)):
            raise OSError("Invalid directory transfer receipt")
        return digest

    async def snapshot_file(self, source, *, destination=None):
        if destination is None:
            with _transport_errors(f"read {source}"):
                return (await self.run(("cat", "--", os.fspath(source)))).stdout
        with snapshot_destination(destination) as out:
            command = self._command(("cat", "--", os.fspath(source)))
            process = await asyncio.create_subprocess_exec(
                *command, stdout=out, stderr=asyncio.subprocess.PIPE,
            )
            with _transport_errors(f"snapshot {source}"):
                await _completed_process(process, command)
        return Path(destination)

    async def query_files(self, sources, *, root=None, digest=False):
        results = await self.call(
            Operation.standalone(query_files),
            [os.fsdecode(path) for path in _sources(sources)],
            root=None if root is None else os.fsdecode(root),
            digest=digest,
        )
        return checked_files(results)

    async def _transfer_tar(self, producer_command, consumer_command, *, producer_input=None):
        """Stream an archive and reap both subprocesses, even on pipe failure."""
        consumer = await asyncio.create_subprocess_exec(
            *consumer_command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        producer = None
        tasks = ()

        def kill(process):
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass

        try:
            producer = await asyncio.create_subprocess_exec(
                *producer_command,
                stdin=asyncio.subprocess.DEVNULL if producer_input is None else producer_input,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            async def pipe():
                try:
                    try:
                        while chunk := await producer.stdout.read(1024 * 1024):
                            consumer.stdin.write(chunk)
                            await consumer.stdin.drain()
                    finally:
                        consumer.stdin.close()
                    return False
                except (BrokenPipeError, ConnectionResetError):
                    # An extractor that fails early can leave the producer
                    # blocked on stdout. Kill it and drain the pipe: wait()
                    # alone need not complete while unread bytes remain.
                    kill(producer)
                    while await producer.stdout.read(1024 * 1024):
                        pass
                    return True

            tasks = tuple(asyncio.create_task(operation) for operation in (
                pipe(), producer.stderr.read(), consumer.stderr.read(), consumer.stdout.read(),
            ))
            broken_pipe, producer_error, consumer_error, receipt = await asyncio.gather(*tasks)
            await asyncio.gather(producer.wait(), consumer.wait())
        except BaseException:
            # Stop the active readers before communicate() takes over their
            # pipes. On EOF the receiver can discard its staged files itself.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if producer is not None:
                kill(producer)
                await producer.communicate()
            consumer.stdin.close()
            try:
                await asyncio.wait_for(consumer.communicate(), timeout=5)
            except asyncio.TimeoutError:
                kill(consumer)
                await consumer.communicate()
            raise

        failures = (
            (producer, producer_command, producer_error),
            (consumer, consumer_command, consumer_error),
        )
        # Prefer the receiver's actual failure to the consequence of killing
        # its producer. Otherwise preserve the producer's original failure.
        if broken_pipe:
            failures = failures[::-1]
        for process, command, stderr in failures:
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command, stderr=stderr)
        return receipt

    def _archive_command(self, function, directory, compression, *, remote, tree=False,
                         staged_manifest=None, source_directory=None):
        entrypoint, definitions = portable_bundle(function)
        staged = "" if staged_manifest is None else f", staged_manifest={os.fspath(staged_manifest)!r}"
        if source_directory is not None:
            staged += f", source_directory={os.fspath(source_directory)!r}"
        script = "".join(source for _, source in definitions) + (
            f"\nimport json, sys\nresult = {entrypoint}(sys.argv[1], sys.argv[2], sys.argv[3] == '1'{staged})\n"
            "if result is not None:\n    json.dump(result, sys.stdout)\n"
        )
        python = self.python_command if remote else (sys.executable,)
        argv = (*python, "-c", script, os.fspath(directory), compression, str(int(tree)))
        return self._command(argv) if remote else argv

    async def _transfer_files(self, files, source_directory, destination_directory, *, upload,
                              expected_digest=None, overwrite=True):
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
        producer = self._archive_command(send_archive, source_root, compression, remote=not upload)

        # The local destination is accessible to this caller. Keep ownership
        # of every download stage until both subprocesses and the receipt agree.
        # Uploads must stage and publish on the remote destination machine.
        downloads = {}
        result = {}
        with ExitStack() as stages:
            if not upload:
                staged_pairs = []
                for source, target in pairs:
                    destination = transfer_path(destination_root, target, source=False)
                    received = SimpleNamespace(fingerprint=None, digest=None)
                    temporary = stages.enter_context(staged_local_file(
                        destination, overwrite=overwrite, receipt=received,
                    ))
                    name = temporary.relative_to(destination_root).as_posix()
                    downloads[name] = (destination, received)
                    staged_pairs.append((source, name))
                pairs = staged_pairs

            # The same exact-pair manifest feeds the producer and, for local
            # downloads, constrains the receiver. No large command arguments.
            with tempfile.TemporaryDirectory(prefix="kkrunner-transfer-") as control:
                manifest_path = Path(control) / "manifest.json"
                with manifest_path.open("w+", encoding="utf-8") as manifest:
                    json.dump([source if source == target else (source, target)
                               for source, target in pairs], manifest)
                    manifest.seek(0)
                    consumer = self._archive_command(
                        receive_archive, destination_root, compression, remote=upload,
                        staged_manifest=None if upload else manifest_path,
                    )
                    with _transport_errors("file transfer"):
                        receipt = await self._transfer_tar(producer, consumer, producer_input=manifest)
            try:
                identities = json.loads(receipt)
            except (ValueError, TypeError) as exc:
                raise OSError("Invalid file transfer receipt") from exc
            if not isinstance(identities, dict) or identities.keys() != {target for _, target in pairs}:
                raise OSError("Incomplete file transfer receipt")
            for _, target in pairs:
                identity = identities[target]
                if not isinstance(identity, list) or len(identity) != 2:
                    raise OSError("Invalid file transfer identity")
                digest, fingerprint = identity
                if (not isinstance(digest, str) or len(digest) != 64
                        or any(ch not in "0123456789abcdef" for ch in digest)
                        or not isinstance(fingerprint, list) or len(fingerprint) != 6
                        or any(type(value) is not int for value in fingerprint)):
                    raise OSError("Invalid file transfer identity")
                if upload:
                    path = os.fspath(destination_root.joinpath(*PurePosixPath(target).parts))
                    result[path] = digest
                else:
                    destination, received = downloads[target]
                    if expected_digest is not None and digest != expected_digest:
                        raise OSError(f"Historical result files have been overwritten: {destination}")
                    received.digest, received.fingerprint = digest, tuple(fingerprint)
        if not upload:
            result = {os.fspath(destination): FileVersion(destination, received.fingerprint, received.digest)
                      for destination, received in downloads.values()}
        return result

    async def put_files(self, files, source_directory, destination_directory):
        return await self._transfer_files(files, source_directory, destination_directory, upload=True)

    async def get_files(self, files, source_directory, destination_directory):
        return await self._transfer_files(files, source_directory, destination_directory, upload=False)


