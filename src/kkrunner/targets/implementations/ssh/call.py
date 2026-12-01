"""Live SSH streaming invocation and control."""

from __future__ import annotations
import asyncio
from ...calls import _Call
from .follow import follow_framed_command

class SshCall(_Call):
    """Frame delivery and the SSH command's control/cleanup, without exit-code inference."""

    def __init__(self, process, on_output, *, observe_only=False, output=True, submitting=True):
        super().__init__(observe_only=observe_only, output=output, submitting=submitting)
        self._process = process
        self._task = asyncio.create_task(follow_framed_command(
            process, on_output, on_started=self._started if submitting else None,
        ))

    async def _send_control(self, command):
        writer = self._process.stdin
        if writer is None or writer.is_closing():
            raise ConnectionError("Execution control channel is closed")
        writer.write(command + b"\n")
        await writer.drain()

    async def close(self):
        writer = self._process.stdin
        if writer is not None and not writer.is_closing():
            writer.close()
        if not self._task.done():
            # Give control EOF a chance to release the invocation. A timeout
            # does not itself cancel the task or interpret its native outcome.
            await asyncio.wait((self._task,), timeout=3)
        await super().close()
