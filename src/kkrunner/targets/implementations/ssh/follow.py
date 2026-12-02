"""SSH framing, control channel and subprocess cleanup."""

import asyncio
from contextlib import suppress

from kkrunner.remote.stream import StreamProtocolError, receive_frames
from kkrunner.backends.contracts import ObservationUnavailable
from kkrunner.backends.support.process import finish_owned_task


_EOF_GRACE = 3


def _close_control(process):
    """Close the control channel once; report whether EOF was requested here."""
    writer = process.stdin
    if writer is not None and not writer.is_closing():
        writer.close()
        return True
    return False


def open_framed_call(process, on_output, *, output=True, submitting=True, decode=None):
    from ...calls import Call

    async def send(command):
        writer = process.stdin
        if writer is None or writer.is_closing():
            raise ConnectionError("Execution control channel is closed")
        writer.write(command + b"\n")
        await writer.drain()

    async def retire(task):
        _close_control(process)
        if not task.done():
            # A final receipt can still arrive with stdin already closed.
            await asyncio.wait((task,), timeout=_EOF_GRACE)

    async def invoke(emit):
        await follow_framed_command(process, emit)

    return Call(invoke, send, on_output=on_output, retire=retire,
                output=output, submitting=submitting, decode=decode)


async def follow_framed_command(process, emit):
    """Read calculation frames and diagnostics, then reap the SSH command.

    Cancelling this coroutine terminates only the transport observer. The
    independent supervisor or scheduler remains responsible for the job.
    """
    diagnostics = bytearray()

    async def drain_diagnostics():
        while data := await process.stderr.read(65536):
            diagnostics.extend(data[:max(0, 65536 - len(diagnostics))])

    receiver = asyncio.create_task(receive_frames(process.stdout, emit))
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
        _, _, code = (task.result() if task in done else None for task in tasks)
        if code:
            error_type = ObservationUnavailable if code == 255 or code < 0 else StreamProtocolError
            raise error_type(f"Remote stream helper exited with status {code}")
    except (StreamProtocolError, ObservationUnavailable) as exc:
        protocol_error = exc
    finally:
        if not receiver.done() or receiver.cancelled() or receiver.exception() is not None:
            async def discard():
                # Stop callbacks before reading the rest of the same pipe.
                receiver.cancel()
                await asyncio.gather(receiver, return_exceptions=True)
                while await process.stdout.read(65536):
                    pass
            readers[0] = asyncio.create_task(discard())
        try:
            if _close_control(process) and not waiting.done():
                await asyncio.wait((waiting,), timeout=_EOF_GRACE)
        finally:
            if not waiting.done():
                with suppress(ProcessLookupError):
                    process.kill()
            # Drain the pipes while reaping; wait() itself can depend on EOF.
            cleanup = asyncio.gather(*readers, waiting, return_exceptions=True)
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                await finish_owned_task(cleanup)
                raise
    if protocol_error is not None:
        diagnostic = diagnostics.decode("utf8", errors="replace").strip()
        detail = f"; remote transport diagnostic: {diagnostic}" if diagnostic else ""
        # An SSH transport loss (255) does not make a truncated frame malformed.
        error_type = (StreamProtocolError if process.returncode is not None
                      and 0 < process.returncode < 255 else type(protocol_error))
        raise error_type(str(protocol_error) + detail) from protocol_error
