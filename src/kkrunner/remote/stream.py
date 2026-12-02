"""Framing for calculation stdout/stderr over one transport data channel.

The protocol preserves stdout/stderr identity while the streams remain
separate. If a caller explicitly requests a merged sink (``error_file=True``
by the caller), the merge is intentionally lossy: all data is retained in
the output, but cross-stream ordering is not guaranteed to be reproducible and
the original channel identity cannot be recovered afterwards.
"""

from __future__ import annotations

import asyncio
import json

from kkrunner.backends.contracts import ObservationUnavailable
from kkrunner.support.decorators import depends_on, portable


@portable
def stream_protocol():
    """Self-contained wire encoder, also delivered to targets without KKRunner."""
    import json
    import struct

    class Protocol:
        magic = b"A2SSTRM3"
        header = struct.Struct("!cQQ")
        unpositioned = (1 << 64) - 1
        codes = {"out": b"O", "err": b"E", "started": b"S", "terminal": b"T"}

        @classmethod
        def encode(cls, kind, data, *, offset=None):
            if kind in ("started", "terminal"):
                data = json.dumps(data, separators=(",", ":"), allow_nan=False).encode("utf8")
                offset = 0 if offset is None else offset
            else:
                data = bytes(data)
                offset = cls.unpositioned if offset is None else offset
            return cls.header.pack(cls.codes[kind], offset, len(data)) + data

    return Protocol


@portable
@depends_on(stream_protocol)
async def message_writer(write):
    """Start a wire stream and encode application messages for its channel."""
    protocol = stream_protocol()
    await write(protocol.magic)

    async def send(kind, data, *, offset=None):
        await write(protocol.encode(kind, data, offset=offset))

    return send


@portable
@depends_on(message_writer)
def encode_operation(function):
    """Adapt a message producer to a wire transport, not to another backend."""
    async def invoke(*args, write, **kwargs):
        await function(*args, emit=await message_writer(write), **kwargs)

    return invoke


_PROTOCOL = stream_protocol()
STREAM_MAGIC = _PROTOCOL.magic
_HEADER = _PROTOCOL.header
_CODE_TO_KIND = {value: key for key, value in _PROTOCOL.codes.items()}
encode_frame = _PROTOCOL.encode
MAX_CHUNK = 65536


class StreamProtocolError(RuntimeError):
    """Malformed or unsupported remote stream protocol data."""


async def read_magic(source):
    """Read the connection greeting, not any execution message."""
    try:
        magic = await source.readexactly(len(STREAM_MAGIC))
    except asyncio.IncompleteReadError as exc:
        if not STREAM_MAGIC.startswith(exc.partial):
            raise StreamProtocolError("Remote stream has an unknown protocol header") from exc
        raise
    if magic != STREAM_MAGIC:
        raise StreamProtocolError("Remote stream has an unknown protocol header")


class FrameDecoder:
    """Incrementally decode a single invocation, independent of read boundaries."""

    def __init__(self, emit):
        self.emit = emit
        self.buffer = bytearray()
        self.greeting = False

    def feed(self, chunk):
        self.buffer.extend(chunk)
        if not self.greeting:
            if len(self.buffer) < len(STREAM_MAGIC):
                if not STREAM_MAGIC.startswith(self.buffer):
                    raise StreamProtocolError("Remote stream has an unknown protocol header")
                return
            if self.buffer[:len(STREAM_MAGIC)] != STREAM_MAGIC:
                raise StreamProtocolError("Remote stream has an unknown protocol header")
            del self.buffer[:len(STREAM_MAGIC)]
            self.greeting = True
        while self.buffer:
            if len(self.buffer) < _HEADER.size:
                return
            code, offset, size = _HEADER.unpack_from(self.buffer)
            kind = _CODE_TO_KIND.get(code)
            if kind is None:
                raise StreamProtocolError(f"Remote stream contains an unknown channel code: {code!r}")
            status = kind in ("started", "terminal")
            if status and offset:
                raise StreamProtocolError("Invalid status frame offset")
            if size > (4096 if status else MAX_CHUNK):
                raise StreamProtocolError("Status frame is too large" if status else "Stream frame is too large")
            end = _HEADER.size + size
            if len(self.buffer) < end:
                return
            data = bytes(self.buffer[_HEADER.size:end])
            del self.buffer[:end]
            if status:
                try:
                    data = json.loads(data)
                except (ValueError, UnicodeError) as exc:
                    raise StreamProtocolError("Invalid status frame JSON") from exc
            yield kind, None if offset == _PROTOCOL.unpositioned else offset, data

    async def write(self, chunk):
        for kind, offset, data in self.feed(chunk):
            await self.emit(kind, data, offset=offset)

    def finish(self):
        if not self.greeting or self.buffer:
            raise ObservationUnavailable("Execution stream ended in the middle of a frame")


async def receive_frames(source, emit):
    """Decode bytes and deliver messages without owning the invocation."""
    decoder = FrameDecoder(emit)
    try:
        while chunk := await source.read(MAX_CHUNK):
            await decoder.write(chunk)
    except (ConnectionResetError, ConnectionAbortedError) as exc:
        raise ObservationUnavailable("Execution stream disconnected") from exc
    decoder.finish()
