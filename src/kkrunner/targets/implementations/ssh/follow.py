"""SSH framing, control channel and subprocess cleanup."""

import asyncio
import inspect
import logging
from contextlib import suppress

from kkrunner.backends.contracts import decode_job_status
from kkrunner.execution import RunState
from kkrunner.remote.stream import StreamProtocolError, read_stream_frames


def open_framed_call(process, on_output, *, observe_only=False, output=True, submitting=True):
    from ...calls import Call

    async def send(command):
        writer = process.stdin
        if writer is None or writer.is_closing():
            raise ConnectionError("Execution control channel is closed")
        writer.write(command + b"\n")
        await writer.drain()

    receipt = asyncio.get_running_loop().create_future()

    async def retire(task):
        writer = process.stdin
        if writer is not None and not writer.is_closing():
            writer.close()
        if not task.done():
            # Only SSH owns the cooperative EOF grace period.
            await asyncio.wait((task,), timeout=3)

    async def invoke(started, receive):
        try:
            return await follow_framed_command(process, receive, on_started=started,
                                               receipt=receipt)
        except Exception as exc:
            if not receipt.done():
                raise
            logging.getLogger(__name__).warning("SSH transport failed after native receipt: %s", exc)
            return receipt.result()

    return Call(invoke, send, on_output=on_output, retire=retire, receipt=receipt, observe_only=observe_only,
                output=output, submitting=submitting)


async def follow_framed_command(process, on_output, *, on_started=None, receipt=None):
    """Read calculation frames and diagnostics, then reap the SSH command.

    Cancelling this coroutine terminates only the transport observer. The
    independent supervisor or scheduler remains responsible for the job.
    """
    diagnostics = bytearray()

    async def drain_diagnostics():
        while data := await process.stderr.read(65536):
            diagnostics.extend(data[:max(0, 65536 - len(diagnostics))])

    async def receive():
        nonlocal on_started
        terminal = None
        async for kind, data in read_stream_frames(process.stdout):
            if kind == "terminal":
                terminal = data
                if receipt is not None and decode_job_status(data).state.is_terminal:
                    receipt.set_result(data)
            elif kind == "started":
                if on_started is None:
                    raise StreamProtocolError("Unexpected execution-start frame")
                on_started(data)
                on_started = None
            else:
                pending = on_output(data, kind)
                if inspect.isawaitable(pending):
                    await pending
        if terminal is None:
            raise StreamProtocolError("Remote stream ended without terminal frame")
        return terminal

    receiver = asyncio.create_task(receive())
    readers = [receiver, asyncio.create_task(drain_diagnostics())]
    waiting = asyncio.create_task(process.wait())
    protocol_error = None
    try:
        # wait() leaves the child tasks alive when observation is cancelled.
        # Cleanup can then drain/reap the helper and retrieve every exception,
        # without abandoned shield futures reporting errors during detach.
        tasks = (*readers, waiting)
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        # FIRST_EXCEPTION returns before all tasks finish only on failure.
        # Retrieve completed results in the same order as error precedence.
        terminal, _, code = (task.result() if task in done else None for task in tasks)
        if code and not RunState(terminal["state"]).is_terminal:
            raise StreamProtocolError(f"Remote stream helper exited with status {code}")
        # A valid terminal backend receipt remains authoritative even if the
        # SSH/helper process subsequently exits unsuccessfully during cleanup.
    except StreamProtocolError as exc:
        protocol_error = exc
    finally:
        # Close the observer before cancelling readers so a full pipe cannot
        # hold it alive. Reap even after malformed output or a writer error.
        try:
            if (not waiting.done() and receiver.done()
                    and (receiver.cancelled() or receiver.exception() is not None)):
                # A failed receiver may have left stdout unread.
                async def discard():
                    while await process.stdout.read(65536):
                        pass
                readers.append(asyncio.create_task(discard()))
            writer = process.stdin
            if writer is not None and not writer.is_closing():
                writer.close()
                if not waiting.done():
                    await asyncio.wait((waiting,), timeout=2)
            # If Call.close already requested EOF,
            # do not start another cooperative EOF grace period.
            if not waiting.done():
                with suppress(ProcessLookupError):
                    process.terminate()
                await asyncio.wait((waiting,), timeout=2)
        finally:
            # Even cancellation during the graceful cleanup must reap SSH
            # before retiring its pipe readers.
            try:
                if not waiting.done():
                    with suppress(ProcessLookupError):
                        process.kill()
                    await waiting
            finally:
                for task in readers:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*readers, waiting, return_exceptions=True)
    if protocol_error is not None:
        diagnostic = diagnostics.decode("utf8", errors="replace").strip()
        detail = f"; remote transport diagnostic: {diagnostic}" if diagnostic else ""
        raise StreamProtocolError(str(protocol_error) + detail) from protocol_error
    return terminal
