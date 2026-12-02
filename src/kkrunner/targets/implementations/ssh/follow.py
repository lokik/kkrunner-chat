"""SSH framing, control channel and subprocess cleanup."""

import asyncio
from contextlib import suppress

from kkrunner.remote.stream import StreamProtocolError, receive_frames
from kkrunner.backends.contracts import ObservationUnavailable
from kkrunner.backends.support.process import finish_owned_task
from .diagnostics import diagnostic_tail


_EOF_GRACE = 3


def _close_control(process):
    """Close the control channel once; report whether EOF was requested here."""
    writer = process.stdin
    if writer is not None and not writer.is_closing():
        writer.close()
        return True
    return False


def open_framed_call(process, on_output, *, diagnostics, output=True, submitting=True, decode=None):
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
        with diagnostics:
            await follow_framed_command(process, emit, diagnostics)

    return Call(invoke, send, on_output=on_output, retire=retire,
                output=output, submitting=submitting, decode=decode)


async def follow_framed_command(process, emit, diagnostics):
    """Read calculation frames, then reap the SSH command.

    Cancelling this coroutine terminates only the transport observer. The
    independent supervisor or scheduler remains responsible for the job.
    """
    receiver = asyncio.create_task(receive_frames(process.stdout, emit))
    protocol_error = None
    try:
        await asyncio.shield(receiver)
        _close_control(process)
        if code := await process.wait():
            error_type = ObservationUnavailable if code == 255 or code < 0 else StreamProtocolError
            raise error_type(f"Remote stream helper exited with status {code}")
    except (StreamProtocolError, ObservationUnavailable) as exc:
        protocol_error = exc
    finally:
        grace = _close_control(process)
        if not receiver.done() or not process.stdout.at_eof() or process.returncode is None:
            async def discard():
                receiver.cancel()
                await asyncio.gather(receiver, return_exceptions=True)
                while await process.stdout.read(65536):
                    pass

            # Once callbacks stop, drain the remaining stdout while reaping.
            cleanup = asyncio.gather(discard(), process.wait(), return_exceptions=True)
            try:
                if grace:
                    await asyncio.wait((cleanup,), timeout=_EOF_GRACE)
            finally:
                if process.returncode is None:
                    with suppress(ProcessLookupError):
                        process.kill()
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    await finish_owned_task(cleanup)
                    raise
    if protocol_error is not None:
        diagnostic = diagnostic_tail(diagnostics).decode("utf8", errors="replace").strip()
        detail = f"; remote transport diagnostic: {diagnostic}" if diagnostic else ""
        # An SSH transport loss (255) does not make a truncated frame malformed.
        error_type = (StreamProtocolError if process.returncode is not None
                      and 0 < process.returncode < 255 else type(protocol_error))
        raise error_type(str(protocol_error) + detail) from protocol_error
