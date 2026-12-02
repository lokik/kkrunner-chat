"""One invocation lifecycle shared by local and SSH transports."""

from __future__ import annotations

import asyncio
import inspect
import logging

from kkrunner.backends.contracts import ObservationUnavailable, confirmed_response
from kkrunner.execution import RunState
from kkrunner.remote.stream import StreamProtocolError


def validate_message(kind, data):
    if kind in ("started", "terminal"):
        if not isinstance(data, dict):
            raise StreamProtocolError("Invalid terminal frame outcome")
        if kind == "terminal" and "state" not in data:
            if not confirmed_response(data):
                raise StreamProtocolError("Invalid terminal frame outcome")
        else:
            try:
                RunState(data.get("state"))
            except (TypeError, ValueError) as exc:
                raise StreamProtocolError("Invalid terminal frame outcome") from exc
    elif kind not in ("out", "err") or not isinstance(data, bytes):
        raise StreamProtocolError("Invalid output message")


class Call:
    """Own acceptance, the invocation task and its transport control channel."""

    def __init__(self, invoke, send_control, *, on_output=None, retire=None,
                 observe_only=False, output=True, submitting=True):
        self.observe_only = observe_only
        self._output_enabled = output
        self._on_output = on_output
        self._output_error = None
        self._accepted = asyncio.get_running_loop().create_future() if submitting else None
        self._write_control = send_control
        self._retire = retire
        self._receipt = asyncio.get_running_loop().create_future()
        self._message_lock = asyncio.Lock()

        async def run():
            await invoke(self.emit)
            if not self._receipt.done():
                raise ObservationUnavailable("Execution stream ended without terminal frame")

        self._task = None
        self._task = asyncio.ensure_future(run())

    async def emit(self, kind, data, *, offset=None):
        """Own acceptance, delivery and the one terminal reply of this call."""
        async with self._message_lock:
            if self._receipt.done():
                raise StreamProtocolError("Remote stream contains data after terminal frame")
            validate_message(kind, data)
            if kind == "terminal":
                self._receipt.set_result(data)
            elif kind == "started":
                if self._accepted is None or self._accepted.done():
                    raise StreamProtocolError("Unexpected execution-start frame")
                self._accepted.set_result(data)
            elif self._output_error is None and self._on_output is not None:
                try:
                    pending = self._on_output(data, kind, offset)
                    if inspect.isawaitable(pending):
                        await pending
                except StreamProtocolError:
                    raise
                except Exception as exc:
                    self._output_error = str(exc) or type(exc).__name__
                    await self._set_output(False)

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

    def _confirmed(self):
        return self._receipt.done() and confirmed_response(self._receipt.result())

    def _ready(self, acceptance=False):
        return ((acceptance and self._accepted.done())
                or self._confirmed() or self._task.done())

    def _result(self, acceptance=False):
        if acceptance and self._accepted.done():
            return self._accepted.result()
        if not self._confirmed():
            try:
                self._task.result()
            except ObservationUnavailable as exc:
                if self._output_error is not None:
                    raise OSError(self._output_error) from exc
                raise
        facts = self._receipt.result()
        return dict(facts, output_error=self._output_error) if self._output_error is not None else facts

    async def follow(self, subscription=None, *, completion=None):
        """Own an independent observation through transport retirement."""
        try:
            result = await self.wait(subscription, completion=completion)
        except BaseException as error:
            try:
                received = await self.close()
            except (Exception, asyncio.CancelledError):
                logging.getLogger(__name__).warning("Observation cleanup failed", exc_info=True)
            else:
                if isinstance(error, (Exception, asyncio.CancelledError)) and self._confirmed():
                    return received
            raise
        await self.close()
        return result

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
                try:
                    await asyncio.gather(self._task, return_exceptions=True)
                except asyncio.CancelledError as exc:
                    error = error or exc
            task_error = None if self._task.cancelled() else self._task.exception()
        result = None
        if self._confirmed() or (not self._task.cancelled() and task_error is None):
            result = self._result()
        if error is not None and not self._confirmed():
            raise error
        if result is not None and (error is not None or task_error is not None):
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
        if acceptance and self._accepted is None:
            raise RuntimeError("An existing execution has no submission to confirm")

        if self._ready(acceptance):
            return self._result(acceptance)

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
                pending = {self._task, *controls}
                if not self._receipt.done():
                    pending.add(self._receipt)
                if acceptance:
                    pending.add(self._accepted)
                while not self._ready(acceptance):
                    done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    if not self._ready(acceptance):
                        for task in done:
                            task.result()
            finally:
                for task in controls:
                    task.cancel()
                if controls:
                    await asyncio.gather(*controls, return_exceptions=True)
        except asyncio.CancelledError:
            if not self._ready(acceptance):
                raise
        return self._result(acceptance)
