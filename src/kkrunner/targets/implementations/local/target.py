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

    async def open_call(self, operation, request, on_output, *, local_io=None,
                        observe_only=False, output=True):
        from .call import LocalCall
        files, stdin = (None, None) if local_io is None else local_io
        return LocalCall(
            operation.resolve(), request, on_output,
            files=files, stdin=stdin,
            observe_only=observe_only, output=output,
        )

    async def follow(self, operation, identity, on_output, *, subscription=None, completion=None, **options):
        from ...calls import OutputSink
        function = operation.resolve()
        if subscription is None and completion is None:
            return await function(
                identity, OutputSink(on_output, "out"), OutputSink(on_output, "err"), **options,
            )
        from .call import LocalCall
        enabled = options.pop("output", True) if subscription is None else subscription.enabled
        call = LocalCall(function, identity, on_output, observe_only=True,
                         output=enabled, follow_options=options)
        return await call.observe(subscription, completion)

    def call(self, operation: Operation, *args, rpc_timeout=None, **kwargs):
        if rpc_timeout is not None:
            raise NotImplementedError("A local Python call cannot be interrupted by a transport timeout")
        return invoke_sync(operation.resolve(), *args, **kwargs)

    async def call_async(self, operation: Operation, *args, **kwargs):
        return await asyncio.to_thread(self.call, operation, *args, **kwargs)

    async def start(self, argv, *, cwd=None, stdin=None):
        return await asyncio.create_subprocess_exec(
            *(os.fspath(arg) for arg in argv),
            cwd=cwd,
            stdin=stdin,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    def run(self, argv, *, cwd=None, input=None, check=True):
        return subprocess.run(tuple(os.fspath(arg) for arg in argv), cwd=cwd,
                              input=input, capture_output=True, check=check)
