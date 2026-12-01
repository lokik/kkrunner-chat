"""Direct local Python invocation and process execution."""

from __future__ import annotations

import asyncio
import os
import subprocess
from dataclasses import dataclass
from typing import Literal

from kkrunner.targets.contracts import Operation, invoke_sync
from ...base import Target


@dataclass(frozen=True)
class LocalTarget(Target):
    """Target backed by asyncio subprocesses and the local filesystem."""

    kind: Literal["local"] = "local"
    is_local = True
    host = None

    def __post_init__(self):
        if self.kind != "local":
            raise ValueError("LocalTarget.kind must be 'local'")

    async def open_call(self, operation, argument, on_output, *, local_io=None,
                        submitting=True, observe_only=False, output=True, **options):
        from .call import LocalCall
        files, stdin = (None, None) if local_io is None else local_io
        return LocalCall(
            operation.resolve(), argument, on_output,
            files=files, stdin=stdin, observe_only=observe_only, output=output,
            follow_options=None if submitting else dict(options, output=output),
        )

    def call(self, operation: Operation, *args, rpc_timeout=None, **kwargs):
        if rpc_timeout is not None:
            raise NotImplementedError("A local Python call cannot be interrupted by a transport timeout")
        return invoke_sync(operation.resolve(), *args, **kwargs)

    async def call_async(self, operation: Operation, *args, **kwargs):
        return await asyncio.to_thread(self.call, operation, *args, **kwargs)

    def run(self, argv, *, cwd=None, input=None, check=True):
        return subprocess.run(tuple(os.fspath(arg) for arg in argv), cwd=cwd,
                              input=input, capture_output=True, check=check)
