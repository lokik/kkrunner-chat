"""Self-contained entry points delivered as Python source over SSH.

The client sends only these function definitions, not this module's imports.
The remote interpreter requires Python's standard library but not KKRunner.
"""

from kkrunner.support.decorators import depends_on, portable
from kkrunner.targets.contracts import invoke_sync


@portable
@depends_on(invoke_sync)
def _json_reply(raw, *, namespace):
    """Install missing definitions and invoke one synchronous session request."""
    import json
    import sys
    from contextlib import redirect_stdout

    payload = json.loads(raw)
    with redirect_stdout(sys.stderr):
        # A partial installation invalidates the interpreter, not the operation.
        for source in payload["definitions"]:
            exec(source, namespace, namespace)
        function = namespace[payload["function"]]
        try:
            result = invoke_sync(function, *payload["args"], **payload["kwargs"])
            return json.dumps({"version": 1, "result": result}, allow_nan=False, separators=(",", ":"))
        except Exception as exc:
            error = {
                "type": type(exc).__name__, "message": str(exc),
                "submission_started": getattr(exc, "submission_started", None),
                "errno": getattr(exc, "errno", None),
            }
            return json.dumps({"version": 1, "error": error}, separators=(",", ":"))


@portable
@depends_on(invoke_sync)
def _stream_call(function, direction):
    """Call a function with a binary stream, independently of its meaning.

    The first line is the ordinary JSON argument payload. For input calls,
    the remaining stdin is the binary stream and stdout is the JSON result.
    Output calls write binary data to stdout and must return None.
    """
    import json
    import sys
    from contextlib import redirect_stdout

    payload = json.loads(sys.stdin.buffer.readline())
    output = sys.stdout
    stream = sys.stdin.buffer if direction == "input" else output.buffer
    with redirect_stdout(sys.stderr):
        result = invoke_sync(function, *payload["args"], stream=stream, **payload["kwargs"])
    if direction == "input":
        json.dump(result, output, allow_nan=False)
    elif result is not None:
        raise TypeError("An output-stream operation must return None")


@portable
def _async_call(function):
    """Run an asynchronous operation with a transparent duplex byte channel."""
    import asyncio
    import json
    import os
    import sys
    from contextlib import suppress

    async def run():
        loop = asyncio.get_running_loop()
        control = asyncio.StreamReader()
        lock = asyncio.Lock()
        blocking = os.get_blocking(sys.stdout.fileno())
        with os.fdopen(os.dup(sys.stdin.fileno()), "rb", buffering=0) as source, \
             os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0) as sink:
            reader, _ = await loop.connect_read_pipe(
                lambda: asyncio.StreamReaderProtocol(control), source,
            )
            try:
                transport, protocol = await loop.connect_write_pipe(
                    lambda: asyncio.StreamReaderProtocol(None), sink,
                )
                writer = asyncio.StreamWriter(transport, protocol, None, loop)
                # Each completed write must have left the userspace buffer.
                transport.set_write_buffer_limits(high=0)

                async def write(data):
                    async with lock:
                        writer.write(data)
                        await writer.drain()

                try:
                    size = int.from_bytes(await control.readexactly(8), "big")
                    payload = json.loads(await control.readexactly(size))
                    await function(*payload["args"], write=write, control=control, **payload["kwargs"])
                finally:
                    # On cancellation discard a partial pending write rather
                    # than waiting for a peer which has stopped reading.
                    if not writer.is_closing():
                        transport.abort()
                    # A write error already belongs to the producer.
                    with suppress(OSError):
                        await writer.wait_closed()
            finally:
                reader.close()
                os.set_blocking(sys.stdout.fileno(), blocking)

    asyncio.run(run())
