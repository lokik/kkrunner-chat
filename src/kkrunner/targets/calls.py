"""One invocation lifecycle shared by local and SSH transports."""

from __future__ import annotations

import asyncio
import inspect


class OutputSink:
    """Adapt a binary sink to the caller's output callback."""

    def __init__(self, on_output, kind):
        self._on_output = on_output
        self._kind = kind

    def write(self, data):
        pending = self._on_output(data, self._kind)
        if inspect.isawaitable(pending):
            async def accepted():
                await pending
                return len(data)
            return accepted()
        return len(data)

    def flush(self):
        pass


class Call:
    """Own acceptance, the invocation task and its transport control channel."""

    def __init__(self, invoke, send_control, *, on_output=None, retire=None, receipt=None,
                 observe_only=False, output=True, submitting=True):
        self.observe_only = observe_only
        self._output_enabled = output
        self._on_output = on_output
        self._output_error = None
        self._accepted = asyncio.get_running_loop().create_future() if submitting else None
        self._write_control = send_control
        self._retire = retire
        self._receipt = receipt
        self._task = None
        self._task = asyncio.ensure_future(invoke(self._started if submitting else None, self._receive))

    def _receive(self, data, kind):
        if self._output_error is None and self._on_output is not None:
            try:
                self._on_output(data, kind)
            except Exception as exc:
                self._output_error = str(exc) or type(exc).__name__
                return self._set_output(False)

    async def _set_output(self, enabled):
        # The same control owner handles subscription changes and receiver
        # failure. Record the command before awaiting transport backpressure.
        enabled = enabled and self._output_error is None
        if enabled != self._output_enabled:
            self._output_enabled = enabled
            try:
                await self._send_control(b"follow" if enabled else b"unfollow")
            except OSError:
                return False
        return True

    def _result(self, future):
        facts = future.result()
        if self._output_error is not None and future is not self._accepted:
            facts = dict(facts, output_error=self._output_error)
        return facts

    def _started(self, facts):
        self._accepted.set_result(facts)

    async def close(self):
        """Retire the invocation and return its reply if one survived."""
        error = None
        try:
            if self._retire is not None:
                await self._retire(self._task)
        except (Exception, asyncio.CancelledError) as exc:
            error = exc
        finally:
            if not self._task.done():
                self._task.cancel()
                await asyncio.gather(self._task, return_exceptions=True)
            result = None
            if not self._task.cancelled() and self._task.exception() is None:
                result = self._result(self._task)
        if self._receipt is not None and self._receipt.done():
            result = self._result(self._receipt)
        if error is not None:
            from kkrunner.backends.contracts import decode_job_status
            try:
                terminal = result is not None and decode_job_status(result).state.is_terminal
            except (TypeError, ValueError):
                terminal = False
            if not terminal:
                raise error
            import logging
            logging.getLogger(__name__).warning("Invocation cleanup failed after native exit: %s", error)
        return result

    async def _send_control(self, command):
        if self._task is not None and self._task.done():
            raise ConnectionError("Execution call is closed")
        await self._write_control(command)

    async def cancel(self):
        if self.observe_only:
            raise RuntimeError("Observation-only calls do not accept cancellation commands")
        await self._send_control(b"cancel")

    async def wait(self, subscription=None, *, completion=None, acceptance=False):
        """Await acceptance or outcome, optionally forwarding observation controls."""
        first = self._accepted if acceptance else (self._receipt if self._receipt is not None else self._task)
        if first is None:
            raise RuntimeError("An existing execution has no submission to confirm")

        def received():
            if first.done():
                return first
            if self._task.done():
                return self._task

        if (finished := received()) is not None:
            return self._result(finished)
        import json

        async def forward_output():
            while self._output_error is None:
                enabled = await subscription.wait_for_change(self._output_enabled)
                if not await self._set_output(enabled):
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
        return self._result(received())
