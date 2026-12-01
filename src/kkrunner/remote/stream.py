"""Framing for calculation stdout/stderr over one transport data channel.

The protocol preserves stdout/stderr identity while the streams remain
separate. If a caller explicitly requests a merged sink (``error_file=True``
by the caller), the merge is intentionally lossy: all data is retained in
the output, but cross-stream ordering is not guaranteed to be reproducible and
the original channel identity cannot be recovered afterwards.
"""

from __future__ import annotations

import asyncio
import inspect
import json

from kkrunner.execution import RunState
from kkrunner.support.decorators import portable

@portable
def stream_protocol():
    """Self-contained wire encoder, also delivered to targets without KKRunner."""
    import json
    import struct

    class Protocol:
        magic = b"A2SSTRM2"
        header = struct.Struct("!cQQ")
        codes = {"out": b"O", "err": b"E", "started": b"S", "terminal": b"T", "relay": b"R"}

        @classmethod
        def encode(cls, kind, data, *, offset=0):
            if kind in ("started", "terminal", "relay"):
                data = json.dumps(data, separators=(",", ":"), allow_nan=False).encode("utf8")
            else:
                data = bytes(data)
            return cls.header.pack(cls.codes[kind], offset, len(data)) + data

    return Protocol


_PROTOCOL = stream_protocol()
STREAM_MAGIC = _PROTOCOL.magic
_HEADER = _PROTOCOL.header
_CODE_TO_KIND = {value: key for key, value in _PROTOCOL.codes.items()}
encode_frame = _PROTOCOL.encode
MAX_CHUNK = 65536


class StreamProtocolError(RuntimeError):
    """Malformed or unsupported remote stream protocol data."""


class StreamDisconnected(StreamProtocolError):
    """A forwarded producer stream ended without confirming completion."""

    def __init__(self, message, offsets):
        super().__init__(message)
        self.offsets = dict(offsets or {})
        self.output_error = None


def confirmed_response(facts):
    """A completed native operation or an independent reader's delivery receipt."""
    if not isinstance(facts, dict):
        return False
    if "state" not in facts:
        return (type(facts.get("output_drained")) is bool
                and facts.keys() <= {"output_drained", "output_error"}
                and ("output_error" not in facts or isinstance(facts["output_error"], str)))
    from kkrunner.backends.contracts import decode_job_status
    try:
        return decode_job_status(facts).state.is_terminal
    except (TypeError, ValueError):
        return False


async def read_frames(source):
    """Decode common frames; leave I/O errors and stream lifetime to the caller."""
    try:
        magic = await source.readexactly(len(STREAM_MAGIC))
    except asyncio.IncompleteReadError as exc:
        if not STREAM_MAGIC.startswith(exc.partial):
            raise StreamProtocolError("Remote stream has an unknown protocol header") from exc
        raise
    if magic != STREAM_MAGIC:
        raise StreamProtocolError("Remote stream has an unknown protocol header")

    while True:
        try:
            header = await source.readexactly(_HEADER.size)
        except asyncio.IncompleteReadError as exc:
            if not exc.partial:
                return
            raise
        code, offset, size = _HEADER.unpack(header)
        kind = _CODE_TO_KIND.get(code)
        if kind is None:
            raise StreamProtocolError(f"Remote stream contains an unknown channel code: {code!r}")
        if kind in ("terminal", "started", "relay"):
            if offset:
                raise StreamProtocolError("Invalid status frame offset")
            if size > 4096:
                raise StreamProtocolError("Status frame is too large")
            try:
                outcome = json.loads(await source.readexactly(size))
            except (ValueError, UnicodeError) as exc:
                raise StreamProtocolError("Invalid status frame JSON") from exc
            if not isinstance(outcome, dict):
                raise StreamProtocolError("Invalid terminal frame outcome")
            if kind == "relay":
                yield kind, offset, outcome
                return
            if kind == "terminal" and "state" not in outcome:
                if not confirmed_response(outcome):
                    raise StreamProtocolError("Invalid terminal frame outcome")
            else:
                try:
                    RunState(outcome.get("state"))
                except (TypeError, ValueError) as exc:
                    raise StreamProtocolError("Invalid terminal frame outcome") from exc
            yield kind, offset, outcome
            if kind == "terminal":
                return
        else:
            if size > MAX_CHUNK:
                raise StreamProtocolError("Stream frame is too large")
            yield kind, offset, await source.readexactly(size)


async def read_producer_frames(source, offsets=None, live=(), *, controlled=False):
    """Consume one producer stream; commit source cursors only after delivery."""
    frames = read_frames(source)
    try:
        async for kind, offset, data in frames:
            if kind == "terminal":
                yield kind, offset, data
                return
            if kind not in ("out", "err"):
                raise StreamProtocolError("Unexpected supervisor start frame")
            if offsets is not None:
                if kind not in offsets:
                    raise StreamProtocolError("Unexpected output channel")
                previous = offsets[kind]
                if (previous is not None and offset != previous
                        and not (controlled and kind in live and offset > previous)):
                    raise StreamProtocolError("Supervisor FOLLOW offset mismatch")
            yield kind, offset, data
            if offsets is not None:
                offsets[kind] = offset + len(data)
        raise StreamDisconnected("Producer stream ended without terminal frame", offsets)
    except (asyncio.IncompleteReadError, BrokenPipeError, ConnectionResetError, ConnectionAbortedError) as exc:
        raise StreamDisconnected(str(exc), offsets) from exc
    finally:
        await frames.aclose()


async def read_stream_frames(source):
    """Read invocation messages and any transparently forwarded producer stream."""
    frames = read_frames(source)
    producer = None
    try:
        async for kind, offset, data in frames:
            if offset:
                raise StreamProtocolError("Unexpected remote stream offset")
            if kind == "relay":
                offsets, live = data.get("offsets"), data.get("live")
                if (not isinstance(offsets, dict) or not offsets.keys() <= {"out", "err"}
                        or any(value is not None and (type(value) is not int or value < 0)
                               for value in offsets.values())
                        or not isinstance(live, list)
                        or any(not isinstance(key, str) or key not in offsets for key in live)):
                    raise StreamProtocolError("Invalid producer stream description")
                producer = read_producer_frames(source, offsets, live, controlled=True)
                async for kind, _, data in producer:
                    yield kind, data
                if await source.read(1):
                    raise StreamProtocolError("Remote stream contains data after terminal frame")
                return
            yield kind, data
            if kind == "terminal":
                # The SSH invocation owns the pipe through EOF.
                if await source.read(1):
                    raise StreamProtocolError("Remote stream contains data after terminal frame")
                return
    except asyncio.IncompleteReadError as exc:
        raise StreamProtocolError("Remote stream ended in the middle of a frame") from exc
    finally:
        if producer is not None:
            await producer.aclose()
        await frames.aclose()


async def receive_invocation(source, on_output, *, on_started=None, receipt=None):
    """Interpret the invocation at its receiving endpoint, independent of transport."""
    terminal = None
    async for kind, data in read_stream_frames(source):
        if kind == "terminal":
            terminal = data
            if receipt is not None and confirmed_response(data):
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
