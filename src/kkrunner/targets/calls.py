"""Shared call lifecycle and output adapters for concrete targets.

Local and SSH call implementations live in their respective implementation
packages. They own invocation resources, not calculation state.
"""

from __future__ import annotations

import asyncio


class OutputSink:
    """Adapt a binary sink to the caller's output callback."""

    def __init__(self, on_output, kind):
        self._on_output = on_output
        self._kind = kind

    def write(self, data):
        self._on_output(data, self._kind)
        return len(data)

    def flush(self):
        pass


class _Call:
    def __init__(self, *, observe_only=False, output=True, submitting=True):
        self.observe_only = observe_only
        self._output_enabled = output
        self._accepted = asyncio.get_running_loop().create_future() if submitting else None
        self._task = None

    def _started(self, facts):
        self._accepted.set_result(facts)

    def _start(self, coroutine):
        self._task = asyncio.create_task(coroutine)

    async def submission(self):
        """Acceptance facts, or the completed result if launch was rejected."""
        if self._accepted is None:
            raise RuntimeError("An existing execution has no submission to confirm")
        if not self._accepted.done() and not self._task.done():
            await asyncio.wait((self._accepted, self._task), return_when=asyncio.FIRST_COMPLETED)
        if self._accepted.done():
            return self._accepted.result()
        return self._task.result()

    async def close(self):
        """Retire the owned invocation task, without interpreting its outcome."""
        if self._task.done():
            if not self._task.cancelled():
                self._task.exception()
            return
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)

    async def cancel(self):
        if self.observe_only:
            raise RuntimeError("Observation-only calls do not accept cancellation commands")
        await self._send_control(b"cancel")

    async def set_output(self, enabled):
        await self._send_control(b"follow" if enabled else b"unfollow")
        self._output_enabled = enabled

    async def wait(self, subscription=None, *, completion=None):
        """Await native facts, optionally forwarding subscription and completion."""
        if self._task.done() or (subscription is None and completion is None):
            return await asyncio.shield(self._task)
        import json

        async def forward_output():
            while True:
                enabled = await subscription.wait_for_change(self._output_enabled)
                try:
                    await self.set_output(enabled)
                except (ConnectionError, OSError):
                    # An execution can finish concurrently with a control write.
                    # Its terminal reply, rather than that write, owns the result.
                    return

        async def notify():
            facts = await completion()
            await self._send_control(b"complete " + json.dumps(facts, allow_nan=False).encode("utf8"))

        waiting = self._task
        tasks = []
        if subscription is not None:
            tasks.append(asyncio.create_task(forward_output()))
        if completion is not None:
            tasks.append(asyncio.create_task(notify()))
        try:
            pending = {waiting, *tasks}
            while not waiting.done():
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                if waiting in done:
                    break
                for task in done:
                    task.result()
            return waiting.result()
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def observe(self, subscription, completion=None):
        """Own one observation's wait and release its invocation resources."""
        try:
            return await self.wait(subscription, completion=completion)
        finally:
            await self.close()
