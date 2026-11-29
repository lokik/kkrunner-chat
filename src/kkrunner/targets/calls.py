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
    def __init__(self, *, observe_only=False, output=True):
        self._observe_only = observe_only
        self._output_enabled = output
        self._accepted = asyncio.get_running_loop().create_future()
        self._task = None

    def _started(self, facts):
        self._accepted.set_result(facts)

    def _start(self, coroutine):
        self._task = asyncio.create_task(coroutine)
        self._task.add_done_callback(self._completed)

    def _completed(self, task):
        if not self._accepted.done():
            self._accepted.set_result(None)

    async def submission(self):
        """Acceptance facts, or the completed result if launch was rejected."""
        facts = await asyncio.shield(self._accepted)
        return await self.wait() if facts is None else facts

    async def wait(self):
        return await asyncio.shield(self._task)


    async def cancel(self):
        if self._observe_only:
            raise RuntimeError("Observation-only calls do not accept cancellation commands")
        await self._send_control(b"cancel")

    async def set_output(self, enabled):
        await self._send_control(b"follow" if enabled else b"unfollow")
        self._output_enabled = enabled

    async def wait_with_output(self, subscription):
        """Forward subscription changes on the existing invocation."""
        waiting = asyncio.shield(self._task)
        changed = None
        try:
            while not waiting.done():
                changed = asyncio.create_task(subscription.wait_for_change(self._output_enabled))
                done, _ = await asyncio.wait(
                    (waiting, changed), return_when=asyncio.FIRST_COMPLETED,
                )
                if waiting in done:
                    break
                enabled = changed.result()
                try:
                    await self.set_output(enabled)
                except (ConnectionError, OSError):
                    # An execution can finish concurrently with a control write.
                    # Its terminal reply, rather than that write, owns the result.
                    break
            return await waiting
        finally:
            tasks = [waiting] + ([] if changed is None else [changed])
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def observe(self, subscription, completion=None):
        """Own one observation's wait and release its invocation resources."""
        try:
            if completion is not None:
                return await self.wait_with_completion(subscription, completion)
            return await self.wait_with_output(subscription)
        finally:
            await self.close()

    async def wait_with_completion(self, subscription, completion):
        """Forward client-owned scheduler completion on the existing control channel."""
        import json

        async def notify():
            facts = await completion
            await self._send_control(b"complete " + json.dumps(facts, allow_nan=False).encode("utf8"))

        waiting = asyncio.create_task(self.wait_with_output(subscription))
        notification = asyncio.create_task(notify())
        try:
            done, _ = await asyncio.wait((waiting, notification), return_when=asyncio.FIRST_COMPLETED)
            if waiting in done:
                return waiting.result()
            notification.result()
            return await waiting
        finally:
            for task in (waiting, notification):
                task.cancel()
            await asyncio.gather(waiting, notification, return_exceptions=True)
