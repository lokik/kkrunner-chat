"""Self-contained entry points delivered as Python source over SSH.

The client sends only these function definitions, not this module's imports.
The remote interpreter requires Python's standard library but not KKRunner.
"""

from kkrunner.support.decorators import depends_on, portable


@portable
def _json_reply(raw, function=None, *, namespace=None):
    """Invoke one JSON operation, optionally installing pooled definitions."""
    import asyncio
    import inspect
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
            reply["result"] = function(*payload["args"], **payload["kwargs"])
            if inspect.isawaitable(reply["result"]):
                reply["result"] = asyncio.run(reply["result"])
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
def _stream_call(function, direction):
    """Call a function with a binary stream, independently of its meaning.

    The first line is the ordinary JSON argument payload. For input calls,
    the remaining stdin is the binary stream and stdout is the JSON result.
    Output calls write binary data to stdout and must return None.
    """
    import asyncio
    import inspect
    import json
    import sys
    from contextlib import redirect_stdout

    payload = json.loads(sys.stdin.buffer.readline())
    output = sys.stdout
    stream = sys.stdin.buffer if direction == "input" else output.buffer
    with redirect_stdout(sys.stderr):
        result = function(*payload["args"], stream=stream, **payload["kwargs"])
        if inspect.isawaitable(result):
            result = asyncio.run(result)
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

        # The transport owns stdin. Starting and controlled observation
        # operations consume control messages; a passive observer watches EOF.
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

        async def invoke():
            options = dict(payload["kwargs"], stdout=Sink("out"), stderr=Sink("err"))
            if mode == "execute":
                options["started"] = started
            if mode != "follow":
                options["control"] = control
            return await function(*payload["args"], **options)

        try:
            await write(protocol.magic)
            if mode == "follow":
                running = asyncio.create_task(invoke())
                disconnected = asyncio.create_task(control.read(1))
                try:
                    done, _ = await asyncio.wait(
                        (running, disconnected), return_when=asyncio.FIRST_COMPLETED,
                    )
                    if running not in done:
                        if disconnected.result():
                            raise ValueError("Observation-only call received unexpected input")
                        return
                    facts = running.result()
                finally:
                    for task in (running, disconnected):
                        task.cancel()
                    await asyncio.gather(running, disconnected, return_exceptions=True)
            else:
                facts = await invoke()
            await write(protocol.encode("terminal", facts))
        finally:
            transport.close()
            os.set_blocking(descriptor, blocking)

    asyncio.run(run())

