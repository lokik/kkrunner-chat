"""SSH framing, control channel and subprocess cleanup."""

import asyncio
from contextlib import suppress

from kkrunner.remote.stream import StreamProtocolError, receive_frames
from kkrunner.backends.contracts import ObservationUnavailable


def open_framed_call(process, on_output, *, observe_only=False, output=True, submitting=True):
    from ...calls import Call

    async def send(command):
        writer = process.stdin
        if writer is None or writer.is_closing():
            raise ConnectionError("Execution control channel is closed")
        writer.write(command + b"\n")
        await writer.drain()

    async def retire(task):
        writer = process.stdin
        if writer is not None and not writer.is_closing():
            writer.close()
        if not task.done():
            # Only SSH owns the cooperative EOF grace period.
            await asyncio.wait((task,), timeout=3)

    async def invoke(emit):
        await follow_framed_command(process, emit)

    return Call(invoke, send, on_output=on_output, retire=retire, observe_only=observe_only,
                output=output, submitting=submitting)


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
        # An SSH transport loss (255) does not make a truncated frame malformed.
        error_type = (StreamProtocolError if process.returncode is not None
                      and 0 < process.returncode < 255 else type(protocol_error))
        raise error_type(str(protocol_error) + detail) from protocol_error
