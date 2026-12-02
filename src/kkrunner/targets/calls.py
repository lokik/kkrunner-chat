"""One invocation lifecycle shared by local and SSH transports."""

from __future__ import annotations

import asyncio
import inspect
import logging

from kkrunner.backends.contracts import ObservationUnavailable, decode_reply
from kkrunner.remote.stream import StreamProtocolError


class Call:
    """Own acceptance, the invocation task and its transport control channel."""

    def __init__(self, invoke, send_control, *, on_output=None, retire=None,
                 output=True, submitting=True, decode=None):
        self._decode = decode or decode_reply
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
            if self._accepted is not None and not self._accepted.done():
                # A nonterminal result without identity is usable only after clean transport completion.
                self._accepted.set_result(({}, self._receipt.result()[0]))

        self._task = None
        self._task = asyncio.create_task(run())

    async def emit(self, kind, data, *, offset=None):
        """Own acceptance, delivery and the one terminal reply of this call."""
        async with self._message_lock:
            if self._receipt.done():
                raise StreamProtocolError("Remote stream contains data after terminal frame")
            if kind == "started":
                if self._accepted is None or self._accepted.done():
                    raise StreamProtocolError("Unexpected execution-start frame")
                self._accepted.set_result((data, None))
            elif kind == "terminal":
                submitting = self._accepted is not None and not self._accepted.done()
                try:
                    reply = self._decode(data)
                except (TypeError, ValueError) as exc:
                    if submitting and isinstance(data, dict) and data.get("remote_id") is not None:
                        self._accepted.set_result((data, None))
                    raise StreamProtocolError("Invalid terminal frame outcome") from exc
                if submitting and (reply[0].state.is_terminal or data.get("remote_id") is not None):
                    # A final response can also be the only submission reply.
                    # Share its decoded state, without carrying identity through observation.
                    self._accepted.set_result((
                        {key: data[key] for key in ("remote_id", "mpi_warning") if key in data}, reply[0],
                    ))
                if self._output_error is not None:
                    reply[1]["output_error"] = self._output_error
                self._receipt.set_result(reply)
            elif kind not in ("out", "err") or not isinstance(data, bytes):
                raise StreamProtocolError("Invalid output message")
            elif self._output_error is None and self._on_output is not None:
                try:
                    pending = self._on_output(data, kind, offset)
                    if inspect.isawaitable(pending):
                        await pending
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
        if not self._receipt.done():
            return False
        status, _ = self._receipt.result()
        return status is None or status.state.is_terminal

    def _result(self, future):
        """Return the chosen receipt, or None while still waiting."""
        if future.done() and (future is self._accepted or self._confirmed()):
            return future.result()
        if not self._task.done():
            return None
        try:
            self._task.result()
        except ObservationUnavailable as exc:
            if self._output_error is not None:
                raise OSError(self._output_error) from exc
            raise
        return future.result()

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
                if isinstance(error, (Exception, asyncio.CancelledError)) and received is not None:
                    return received
            raise
        await self.close()
        return result

    async def close(self):
        """Retire the invocation and return only authoritative completion facts."""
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
        if self._confirmed():
            if error is not None or task_error is not None:
                logging.getLogger(__name__).warning(
                    "Transport failed after response: %s", error or task_error,
                )
            return self._receipt.result()
        if error is not None:
            raise error

    async def _send_control(self, command):
        if self._task is not None and self._task.done():
            raise ConnectionError("Execution call is closed")
        await self._write_control(command)

    async def cancel(self):
        await self._send_control(b"cancel")

    async def wait(self, subscription=None, *, completion=None, acceptance=False):
        """Await acceptance or outcome, optionally forwarding observation controls."""
        future = self._accepted if acceptance else self._receipt
        if future is None:
            raise RuntimeError("An existing execution has no submission to confirm")

        if (result := self._result(future)) is not None:
            return result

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
                if not future.done():
                    pending.add(future)
                while True:
                    done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    if (result := self._result(future)) is not None:
                        return result
                    for task in done:
                        task.result()
            finally:
                for task in controls:
                    task.cancel()
                if controls:
                    await asyncio.gather(*controls, return_exceptions=True)
        except asyncio.CancelledError:
            if (result := self._result(future)) is None:
                raise
            return result
