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
        codes = {"out": b"O", "err": b"E", "started": b"S", "terminal": b"T"}

        @classmethod
        def encode(cls, kind, data, *, offset=0):
            if kind in ("started", "terminal"):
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
        if kind in ("terminal", "started"):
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


async def read_stream_frames(source):
    """Read invocation frames; SSH carries no source offsets and ends at EOF."""
    frames = read_frames(source)
    try:
        async for kind, offset, data in frames:
            if offset:
                raise StreamProtocolError("Unexpected remote stream offset")
            yield kind, data
            if kind == "terminal":
                # The SSH invocation owns the pipe through EOF.
                if await source.read(1):
                    raise StreamProtocolError("Remote stream contains data after terminal frame")
                return
    except asyncio.IncompleteReadError as exc:
        raise StreamProtocolError("Remote stream ended in the middle of a frame") from exc
    finally:
        await frames.aclose()
