"""One invocation lifecycle shared by local and SSH transports."""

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


class Call:
    """Own acceptance, the invocation task and its transport control channel."""

    def __init__(self, invoke, send_control, *, close_control=None,
                 observe_only=False, output=True, submitting=True):
        self.observe_only = observe_only
        self._output_enabled = output
        self._accepted = asyncio.get_running_loop().create_future() if submitting else None
        self._write_control = send_control
        self._close_control = close_control
        self._task = asyncio.ensure_future(invoke(self._started if submitting else None))

    def _started(self, facts):
        self._accepted.set_result(facts)

    async def close(self):
        """Retire the owned invocation task, without interpreting its outcome."""
        try:
            if self._close_control is not None:
                self._close_control()
                if not self._task.done():
                    # SSH control EOF allows the remote invocation to retire.
                    # Never infer the native outcome from a cleanup timeout.
                    await asyncio.wait((self._task,), timeout=3)
        finally:
            if self._task.done():
                if not self._task.cancelled():
                    self._task.exception()
            else:
                self._task.cancel()
                await asyncio.gather(self._task, return_exceptions=True)

    async def _send_control(self, command):
        if self._task.done():
            raise ConnectionError("Execution call is closed")
        await self._write_control(command)

    async def cancel(self):
        if self.observe_only:
            raise RuntimeError("Observation-only calls do not accept cancellation commands")
        await self._send_control(b"cancel")

    async def wait(self, subscription=None, *, completion=None, acceptance=False):
        """Await acceptance or outcome, optionally forwarding observation controls."""
        first = self._accepted if acceptance else self._task
        if first is None:
            raise RuntimeError("An existing execution has no submission to confirm")

        def received():
            if first.done():
                return first
            if self._task.done():
                return self._task

        if (finished := received()) is not None:
            return finished.result()
        import json

        async def forward_output():
            while True:
                enabled = await subscription.wait_for_change(self._output_enabled)
                try:
                    await self._send_control(b"follow" if enabled else b"unfollow")
                    self._output_enabled = enabled
                except (ConnectionError, OSError):
                    # An execution can finish concurrently with a control write.
                    # Its terminal reply, rather than that write, owns the result.
                    return

        async def notify():
            facts = await completion()
            await self._send_control(b"complete " + json.dumps(facts, allow_nan=False).encode("utf8"))

        controls = []
        if subscription is not None:
            controls.append(asyncio.create_task(forward_output()))
        if completion is not None:
            controls.append(asyncio.create_task(notify()))
        try:
            try:
                pending = {first, self._task, *controls}
                while received() is None:
                    done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    if received() is None:
                        for task in done:
                            task.result()
            finally:
                for task in controls:
                    task.cancel()
                if controls:
                    await asyncio.gather(*controls, return_exceptions=True)
        except asyncio.CancelledError:
            if received() is None:
                raise
        return received().result()
