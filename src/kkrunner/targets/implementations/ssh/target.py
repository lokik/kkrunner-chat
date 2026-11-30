"""SSH invocation and binary stream transport."""

from __future__ import annotations

import asyncio
import json
import io
import os
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from typing import Literal, Tuple

from kkrunner.targets.contracts import Operation
from ...base import Target
from ...rpc import operation_payload, operation_result
from .rpc import operation_command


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


class _StreamPipeReader(io.FileIO):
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
        controlled = subscription is not None or completion is not None
        enabled = options.get("output", True) if subscription is None else subscription.enabled
        if controlled:
            options["output"] = enabled
        process = await self._start_framed(
            operation, identity, options, mode="observe" if controlled else "follow",
        )
        if not controlled:
            return await follow_framed_command(process, on_output)
        from .call import SshCall
        call = SshCall(process, on_output, observe_only=True, output=enabled, submitting=False)
        return await call.observe(subscription, completion)

    def call(self, operation: Operation, *args, rpc_timeout=None, **kwargs):
        if self.pool_size and type(self) is SshTarget:
            from .sessions import call_pooled
            return call_pooled(self, operation, *args, rpc_timeout=rpc_timeout, **kwargs)
        payload = operation_payload(args, kwargs).encode("utf-8")
        command = operation_command(operation, python=self.python_command)
        with _transport_errors("operation"):
            try:
                options = {} if rpc_timeout is None else {"timeout": rpc_timeout}
                result = self.run(command, input=payload, **options)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("SSH operation timed out") from exc
        return operation_result(result.stdout)

    async def call_async(self, operation: Operation, *args, **kwargs):
        if self.pool_size and type(self) is SshTarget:
            from .sessions import call_pooled_async
            return await call_pooled_async(self, operation, *args, **kwargs)
        # Custom transport subclasses and pool_size=0 retain one-shot SSH.
        payload = operation_payload(args, kwargs).encode("utf-8")
        command = operation_command(operation, python=self.python_command)
        with _transport_errors("operation"):
            process = await self.start(command, stdin=asyncio.subprocess.PIPE)
            try:
                stdout, stderr = await process.communicate(payload)
            except BaseException:
                # A cancelled RPC must not abandon its SSH subprocess.
                if process.returncode is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                await process.wait()
                raise
            if process.returncode:
                raise subprocess.CalledProcessError(
                    process.returncode, self._command(command), stdout, stderr,
                )
        return operation_result(stdout)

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
        if type(self.pool_size) is not int or self.pool_size < 0 or self.pool_size > 64:
            raise ValueError("SSH pool_size must be between 0 and 64")
        if (type(self.pool_idle_seconds) not in (float, int)
                or not 1 <= self.pool_idle_seconds <= 86400):
            raise ValueError("SSH pool_idle_seconds must be between 1 and 86400")

    def close(self):
        """Close sessions for this SSH configuration, including other clients' sessions."""
        from .sessions import close_pool
        close_pool(self)
        super().close()

    def home_directory(self):
        cache = self.runtime_cache
        if Target.home_directory not in cache:
            with _transport_errors("home directory lookup"):
                cache[Target.home_directory] = super().home_directory()
        return cache[Target.home_directory]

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

    def run(self, argv, *, cwd=None, input=None, check=True, timeout=None):
        return subprocess.run(tuple(self._command(argv, cwd)), input=input,
                              capture_output=True, check=check, timeout=timeout)

    def _stream_command(self, operation, *, input_stream):
        return self._command(operation_command(operation, python=self.python_command,
                                               stream="input" if input_stream else "output"))

    def call_stream(self, operation, *args, stream_from=None, stream_to=None, **kwargs):
        """Call a remote operation with one binary stream argument.

        Input calls return the remote JSON value. Output calls return the
        local consumer's value after successful completion of the remote writer.
        """
        if (stream_from is None) == (stream_to is None):
            raise ValueError("Choose exactly one stream direction")
        if "stream" in kwargs:
            raise TypeError("The stream argument is supplied by the transport")
        upload = stream_from is not None
        payload = operation_payload(args, kwargs).encode("utf-8") + b"\n"
        command = self._stream_command(operation, input_stream=upload)
        if upload:
            def local(*, stream):
                stream.write(payload)
                return stream_from(stream=stream)
        else:
            local = stream_to
        with _transport_errors("stream operation"):
            return self._exchange_stream(
                command, local, upload=upload, payload=None if upload else payload,
            )

    def _exchange_stream(self, command, local, *, upload, payload=None):
        """Run the binary callback here while SSH control pipes are drained."""
        read_fd, write_fd = os.pipe()
        raw_reader = _StreamPipeReader(read_fd, "rb")
        with io.BufferedReader(raw_reader) as reader, os.fdopen(write_fd, "wb") as writer:
            stream, child = (writer, reader) if upload else (reader, writer)
            with subprocess.Popen(
                command,
                stdin=child if upload else (
                    subprocess.DEVNULL if payload is None else subprocess.PIPE
                ),
                stdout=subprocess.PIPE if upload else child,
                stderr=subprocess.PIPE,
            ) as process, ThreadPoolExecutor(max_workers=1) as executor:
                def communicate():
                    try:
                        return process.communicate(payload)
                    except BaseException:
                        # Release the binary pipe if control I/O itself fails.
                        with suppress(ProcessLookupError):
                            process.kill()
                        raise

                try:
                    child.close()
                    remote = executor.submit(communicate)
                    try:
                        result = local(stream=stream)
                        stream.close()
                    except Exception as exc:
                        # EOF or a refused upload can precede the exit status.
                        # Otherwise preserve the local error and stop SSH.
                        if raw_reader.eof or (upload and isinstance(exc, (BrokenPipeError, ConnectionResetError))):
                            with suppress(OSError):
                                stream.close()
                            _, stderr = remote.result()
                            if process.returncode:
                                raise subprocess.CalledProcessError(
                                    process.returncode, command, stderr=stderr,
                                ) from exc
                        if isinstance(exc, OSError):
                            raise
                        raise OSError(f"Local stream operation failed: {exc}") from exc
                    stdout, stderr = remote.result()
                    if process.returncode:
                        raise subprocess.CalledProcessError(process.returncode, command, stderr=stderr)
                    if not upload:
                        return result
                    try:
                        return json.loads(stdout)
                    except (ValueError, TypeError) as exc:
                        raise OSError("Invalid stream operation reply") from exc
                finally:
                    if process.poll() is None:
                        with suppress(ProcessLookupError):
                            process.kill()
                    # Stop SSH before flushing or closing a failed upload.
                    # The executor joins its sole worker before we return.
                    with suppress(OSError):
                        stream.close()
