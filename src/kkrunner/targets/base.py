"""Low-level asynchronous command and RPC targets."""

from __future__ import annotations

import os
import posixpath
import subprocess
from asyncio.subprocess import Process
from dataclasses import asdict
from functools import cached_property
from pathlib import Path

from kkrunner.targets.contracts import Operation


class Target:
    """Run commands and invoke operations on one target machine.

    Operations are asynchronous because remote execution is mostly I/O.
    Binary streams transport data without interpreting its contents.
    Raw command execution via run() retains its subprocess contract.
    """

    is_local = False
    supports_file_transfer = False
    available = True
    host: str | None

    @cached_property
    def runtime_cache(self):
        """Per-instance observations, excluded from persistent configuration."""
        return {}

    def close(self):
        """Release transport resources and forget cached observations."""
        self.__dict__.pop("runtime_cache", None)

    def to_dict(self):
        """Return the immutable connection settings used for persistence."""
        from . import require_persistable_target
        return asdict(require_persistable_target(self))

    async def open_call(self, operation, request, on_output, *, local_io=None,
                        observe_only=False, output=True):
        """Open an invocation with explicitly requested local I/O and output.

        Local I/O, when supplied, is an already validated (files, stdin) pair.
        An observation-only invocation has no in-band cancellation commands;
        closing its connection releases the observation.
        """
        raise NotImplementedError

    async def follow(self, operation, identity, on_output, **options):
        raise NotImplementedError

    async def run(self, argv, *, cwd=None, input=None, check=True):
        raise NotImplementedError

    async def home_directory(self):
        """Return the absolute home directory on this target."""
        if self.is_local:
            return str(Path.home())
        result = await self.run(("sh", "-c", 'printf "%s" "$HOME"'))
        home = result.stdout.decode("utf8").strip()
        if not home or not posixpath.isabs(home):
            raise RuntimeError("Could not determine absolute remote home directory")
        return posixpath.normpath(home)

    async def resolve_path(self, path):
        """Resolve an already-target-side path, without mapping it again."""
        if self.is_local:
            return os.path.abspath(path)
        path = os.fspath(path)
        if path == "~" or path.startswith("~/"):
            home = await self.home_directory()
            return home if path == "~" else posixpath.normpath(posixpath.join(home, path[2:]))
        return posixpath.normpath(path)

    def call(self, operation: Operation, *args, **kwargs):
        """Invoke a synchronous native operation and return its reply."""
        raise NotImplementedError

    async def call_async(self, operation: Operation, *args, **kwargs):
        """Run one context-independent operation and return its JSON result."""
        raise NotImplementedError

    async def start(self, argv, *, cwd=None, stdin=None) -> Process:
        raise NotImplementedError

    async def call_stream(self, operation, *args, stream_from=None, stream_to=None, **kwargs):
        """Invoke a remote operation with one binary stream."""
        raise NotImplementedError



async def _completed_process(process, argv, input=None, check=True):
    try:
        stdout, stderr = await process.communicate(input)
    except BaseException:
        # Cancelling a command must not abandon its subprocess (or leave an
        # unreaped zombie). This also handles failures during pipe I/O.
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        await process.wait()
        raise
    result = subprocess.CompletedProcess(tuple(argv), process.returncode, stdout, stderr)
    if check:
        result.check_returncode()
    return result
