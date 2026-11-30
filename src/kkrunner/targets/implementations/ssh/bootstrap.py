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

    reply = {"version": 1}
    if namespace is not None:
        reply["loaded"] = False
    try:
        payload = json.loads(raw)
        with redirect_stdout(sys.stderr):
            if namespace is not None:
                for name, source in payload["definitions"]:
                    if not name.startswith("_kkrunner_"):
                        raise ValueError("Invalid portable function identity")
                    exec(source, namespace, namespace)
                reply["loaded"] = True
                function = namespace[payload["function"]]
            reply["result"] = invoke_sync(function, *payload["args"], **payload["kwargs"])
            return json.dumps(reply, allow_nan=False, separators=(",", ":"))
    except Exception as exc:
        reply.pop("result", None)
        reply["error"] = {
            "type": type(exc).__name__, "message": str(exc),
            "submission_started": getattr(exc, "submission_started", None),
            "errno": getattr(exc, "errno", None),
        }
        return json.dumps(reply, allow_nan=False, separators=(",", ":"))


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
def _framed_call(function, protocol_factory, mode):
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
        control = asyncio.StreamReader()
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
            if mode == "execute":
                options["started"] = started
            facts = await function(*payload["args"], **options)
            await write(protocol.encode("terminal", facts))
        finally:
            transport.close()
            os.set_blocking(descriptor, blocking)

    asyncio.run(run())

