"""SSH invocation and binary stream transport."""

from __future__ import annotations

import asyncio
import json
import io
import os
import shlex
import subprocess
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from tempfile import TemporaryFile
from typing import Literal, Tuple

from kkrunner.targets.contracts import Operation
from ...base import Target
from ...rpc import operation_payload
from .rpc import live_payload, operation_command
from .diagnostics import diagnostic_file, diagnostic_tail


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

    async def open_call(self, operation, argument, on_output, *,
                        submitting=True, output=True, decode=None, **options):
        from .follow import open_framed_call
        options["output"] = output
        command = operation_command(operation, python=self.python_command)
        payload = live_payload((argument,), options)
        diagnostics = diagnostic_file()
        process = None
        try:
            process = await asyncio.create_subprocess_exec(
                *self._command(command), stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=diagnostics,
            )
            process.stdin.write(payload)
            return open_framed_call(process, on_output, diagnostics=diagnostics,
                                    output=output, submitting=submitting, decode=decode)
        except BaseException:
            diagnostics.close()
            if process is not None:
                with suppress(ProcessLookupError):
                    process.kill()
                await process.communicate()
            raise

    def call(self, operation: Operation, *args, rpc_timeout=None, **kwargs):
        from .sessions import call_pooled
        return call_pooled(self, operation, *args, rpc_timeout=rpc_timeout, **kwargs)

    async def call_async(self, operation: Operation, *args, **kwargs):
        from .sessions import call_pooled_async
        return await call_pooled_async(self, operation, *args, **kwargs)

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
        if type(self.pool_size) is not int or not 1 <= self.pool_size <= 64:
            raise ValueError("SSH pool_size must be between 1 and 64")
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
        payload = operation_payload(args, kwargs) + b"\n"
        command = self._stream_command(operation, input_stream=upload)
        with _transport_errors("stream operation"):
            return self._exchange_stream(
                command, stream_from if upload else stream_to, upload=upload, payload=payload,
            )

    def _exchange_stream(self, command, local, *, upload, payload=None):
        """Use the SSH data pipe directly; non-stream results need no reader."""
        with diagnostic_file() as diagnostics, (TemporaryFile() if upload else nullcontext()) as response:
            with subprocess.Popen(
                command,
                stdin=subprocess.PIPE if upload or payload is not None else subprocess.DEVNULL,
                stdout=response if upload else subprocess.PIPE,
                stderr=diagnostics,
            ) as process:
                stream = process.stdin if upload else process.stdout

                def wait():
                    if code := process.wait():
                        raise subprocess.CalledProcessError(code, command, stderr=diagnostic_tail(diagnostics))

                try:
                    if not upload:
                        # Track actual EOF without allocating another data pipe.
                        raw_reader = _StreamPipeReader(os.dup(stream.fileno()), "rb")
                        stream.close()
                        stream = io.BufferedReader(raw_reader)
                        if payload is not None:
                            with suppress(BrokenPipeError, ConnectionResetError), process.stdin:
                                process.stdin.write(payload)
                    try:
                        if upload and payload is not None:
                            stream.write(payload)
                        result = local(stream=stream)
                        stream.close()
                    except Exception as exc:
                        # EOF or a refused upload can precede the exit status.
                        if ((not upload and raw_reader.eof) or
                                (upload and isinstance(exc, (BrokenPipeError, ConnectionResetError)))):
                            with suppress(OSError):
                                stream.close()
                            wait()
                        if isinstance(exc, OSError):
                            raise
                        raise OSError(f"Local stream operation failed: {exc}") from exc
                    wait()
                    if not upload:
                        return result
                    try:
                        response.seek(0)
                        return json.load(response)
                    except (ValueError, TypeError) as exc:
                        raise OSError("Invalid stream operation reply") from exc
                finally:
                    if process.poll() is None:
                        with suppress(ProcessLookupError):
                            process.kill()
                    with suppress(OSError):
                        stream.close()
