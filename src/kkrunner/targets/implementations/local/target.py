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

    async def open_call(self, operation, argument, on_output, *,
                        submitting=True, observe_only=False, output=True, **options):
        from ...calls import Call
        from kkrunner.remote.stream import FrameDecoder

        function = operation.resolve()
        control = asyncio.StreamReader()

        async def invoke(emit):
            if operation.framed:
                decoder = FrameDecoder(emit)
                await function(argument, write=decoder.write, control=control, output=output, **options)
                decoder.finish()
            else:
                await function(argument, emit=emit, control=control, output=output, **options)

        async def send(command):
            control.feed_data(command + b"\n")

        return Call(invoke, send, on_output=on_output, observe_only=observe_only,
                    output=output, submitting=submitting)

    def call(self, operation: Operation, *args, rpc_timeout=None, **kwargs):
        if rpc_timeout is not None:
            raise NotImplementedError("A local Python call cannot be interrupted by a transport timeout")
        return invoke_sync(operation.resolve(), *args, **kwargs)

    async def call_async(self, operation: Operation, *args, **kwargs):
        return await asyncio.to_thread(self.call, operation, *args, **kwargs)

    def run(self, argv, *, cwd=None, input=None, check=True):
        return subprocess.run(tuple(os.fspath(arg) for arg in argv), cwd=cwd,
                              input=input, capture_output=True, check=check)
