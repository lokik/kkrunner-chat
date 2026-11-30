"""FOLLOW output adaptation, framing and ownership of the SSH observer.

These are observation resources for an existing execution. Closing them
does not cancel the calculation; execution calls have a separate runtime.
"""

import asyncio
from contextlib import suppress

from kkrunner.execution import RunState
from kkrunner.remote.stream import StreamProtocolError, read_stream_frames


async def follow_framed_command(process, on_output, *, on_started=None):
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
            elif kind == "started":
                if on_started is None:
                    raise StreamProtocolError("Unexpected execution-start frame")
                on_started(data)
                on_started = None
            else:
                on_output(data, kind)
        if terminal is None:
            raise StreamProtocolError("Remote stream ended without terminal frame")
        return terminal

    readers = [asyncio.create_task(receive()), asyncio.create_task(drain_diagnostics())]
    waiting = asyncio.create_task(process.wait())
    discarding = None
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
            if not waiting.done() and readers[0].done():
                if readers[0].cancelled() or readers[0].exception() is not None:
                    # A failed receiver may have left stdout unread.
                    async def discard():
                        while await process.stdout.read(65536):
                            pass
                    discarding = asyncio.create_task(discard())
            writer = process.stdin
            if writer is not None and not writer.is_closing():
                writer.close()
                if not waiting.done():
                    await asyncio.wait((waiting,), timeout=2)
            # If SshCall.close already requested EOF and retired the invocation,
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
                for task in (*readers, *((discarding,) if discarding is not None else ())):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*readers, waiting,
                                     *((discarding,) if discarding is not None else ()),
                                     return_exceptions=True)
    if protocol_error is not None:
        diagnostic = diagnostics.decode("utf8", errors="replace").strip()
        detail = f"; remote transport diagnostic: {diagnostic}" if diagnostic else ""
        raise StreamProtocolError(str(protocol_error) + detail) from protocol_error
    return terminal
