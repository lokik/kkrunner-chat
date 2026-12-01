"""Self-contained entry points delivered as Python source over SSH.

The client sends only these function definitions, not this module's imports.
The remote interpreter requires Python's standard library but not KKRunner.
"""

from kkrunner.support.decorators import depends_on, portable
from kkrunner.targets.contracts import invoke_sync


@portable
@depends_on(invoke_sync)
def _json_reply(raw, function=None, *, namespace=None):
    """Invoke one synchronous JSON operation, optionally installing pooled definitions."""
    import json
    import sys
    from contextlib import redirect_stdout

    payload = json.loads(raw)
    with redirect_stdout(sys.stderr):
        # A partial installation invalidates the interpreter, not the operation.
        if namespace is not None:
            for name, source in payload["definitions"]:
                if not name.startswith("_kkrunner_"):
                    raise ValueError("Invalid portable function identity")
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
@depends_on(_json_reply)
def _json_call(function):
    """Target bootstrap for a completed JSON call; stdout is protocol-only."""
    import sys

    sys.stdout.write(_json_reply(sys.stdin.buffer.read(), function))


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
def _framed_call(function, protocol_factory, submitting):
    """Portable invocation carrying accepted identity, output and backend status."""
    import asyncio
    import json
    import os
    import sys

    payload = json.loads(sys.argv[1])
    protocol = protocol_factory()

    async def run():
        descriptor = sys.stdout.fileno()
        blocking = os.get_blocking(descriptor)
        os.set_blocking(descriptor, False)
        lock = asyncio.Lock()
        loop = asyncio.get_running_loop()

        async def write(data):
            async with lock:
                remaining = memoryview(data)
                while remaining:
                    try:
                        count = os.write(descriptor, remaining)
                    except BlockingIOError:
                        ready = loop.create_future()

                        def writable():
                            loop.remove_writer(descriptor)
                            if not ready.done():
                                ready.set_result(None)

                        loop.add_writer(descriptor, writable)
                        try:
                            await ready
                        finally:
                            loop.remove_writer(descriptor)
                    else:
                        remaining = remaining[count:]

        class Sink:
            def __init__(self, kind):
                self.kind = kind

            async def write(self, data):
                await write(protocol.encode(self.kind, data))
                return len(data)

            def flush(self):
                pass

        async def started(facts):
            await write(protocol.encode("started", facts))

        # Both execution and observation receive the transport control channel.
        forwarded = False

        class Channel(asyncio.StreamReader):
            async def forward_stream(self, source, description):
                nonlocal forwarded
                if forwarded:
                    raise RuntimeError("Invocation already forwarded a stream")
                forwarded = True
                await write(protocol.encode("relay", description))
                while chunk := await source.read(65536):
                    await write(chunk)

        control = Channel()
        pipe = os.fdopen(os.dup(sys.stdin.fileno()), "rb", buffering=0)
        try:
            transport, _ = await loop.connect_read_pipe(
                lambda: asyncio.StreamReaderProtocol(control), pipe,
            )
        except BaseException:
            pipe.close()
            os.set_blocking(descriptor, blocking)
            raise

        try:
            await write(protocol.magic)
            options = dict(payload["kwargs"], stdout=Sink("out"), stderr=Sink("err"), control=control)
            if submitting:
                options["started"] = started
            facts = await function(*payload["args"], **options)
            if not forwarded:
                await write(protocol.encode("terminal", facts))
        finally:
            transport.close()
            os.set_blocking(descriptor, blocking)

    asyncio.run(run())

