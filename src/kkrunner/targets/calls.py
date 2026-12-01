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
        from kkrunner.remote.stream import StreamDisconnected

        try:
            facts = future.result()
        except StreamDisconnected as exc:
            exc.output_error = self._output_error
            raise
        if self._output_error is not None and future is not self._accepted:
            facts = dict(facts, output_error=self._output_error)
        return facts

    def _received(self, first):
        return first if first is not None and first.done() else self._task if self._task.done() else None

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
            task_error = None if self._task.cancelled() else self._task.exception()
        received = self._received(self._receipt)
        result = None
        if not received.cancelled() and received.exception() is None:
            result = self._result(received)
        if error is not None:
            from kkrunner.remote.stream import confirmed_response
            if not confirmed_response(result):
                raise error
        if result is not None and (error is not None or task_error is not None):
            import logging
            logging.getLogger(__name__).warning(
                "Transport failed after response: %s", error or task_error,
            )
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

        if (finished := self._received(first)) is not None:
            return self._result(finished)

        async def forward_output():
            while self._output_error is None:
                enabled = await subscription.wait_for_change(self._output_enabled)
                if not await self._set_output(enabled):
                    return

        async def notify():
            # Borrow the native owner's signal. Cancelling this reader must
            # neither cancel the shared scheduler wait nor forward its result.
            await asyncio.wait((completion,))
            completion.result()
            await self._send_control(b"complete")

        controls = []
        if subscription is not None:
            controls.append(asyncio.create_task(forward_output()))
        if completion is not None:
            controls.append(asyncio.create_task(notify()))
        try:
            try:
                pending = {first, self._task, *controls}
                while self._received(first) is None:
                    done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    if self._received(first) is None:
                        for task in done:
                            task.result()
            finally:
                for task in controls:
                    task.cancel()
                if controls:
                    await asyncio.gather(*controls, return_exceptions=True)
        except asyncio.CancelledError:
            if self._received(first) is None:
                raise
        return self._result(self._received(first))
