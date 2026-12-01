"""Framed FOLLOW streams and transient sockets."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from kkrunner.backends.contracts import decode_job_status
from kkrunner.files.streams import _close_distinct, deliver_output, open_new_output, validate_offsets
from kkrunner.support.durability import fsync_directory
from kkrunner.support.growing_file_tail import read_output_chunks
from kkrunner.remote.stream import (
    MAX_CHUNK as _CHUNK, STREAM_MAGIC, StreamProtocolError, encode_frame, read_frames,
)

CANCEL_ACK = b'{"accepted":true}\n'
_HIGH = 512 * 1024
_LOW = 128 * 1024
_MAX_REQUEST = 4096


class SupervisorConnectionError(ConnectionError):
    """Socket I/O failed, independently of the client's output consumer."""


async def receive(reader):
    """Receive supervisor frames, distinguishing a lost socket from invalid data."""
    frames = read_frames(reader)
    try:
        async for kind, offset, payload in frames:
            if kind == "started":
                raise StreamProtocolError("Unexpected supervisor start frame")
            yield kind, offset, payload
            if kind == "terminal":
                return
        raise SupervisorConnectionError("Supervisor stream ended without terminal frame")
    except StreamProtocolError as exc:
        raise ValueError(str(exc)) from exc
    except (asyncio.IncompleteReadError, BrokenPipeError, ConnectionResetError, ConnectionAbortedError) as exc:
        raise SupervisorConnectionError(str(exc)) from exc
    finally:
        await frames.aclose()


@dataclass(eq=False)
class _Connection:
    writer: asyncio.StreamWriter
    offsets: dict | None = None  # Named replay cursors; None until registered.
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    enabled: bool = True
    owner: bool = False


class SupervisorStreams:
    """One event loop writes the spools and fans out output to followers.

    Output parent directories are prepared by the launcher.
    The caller owns the socket's parent directory; this class owns only
    the endpoint, connections and opened streams.
    """

    def __init__(self, channels):
        self.channels = dict(channels)
        self._sizes = dict.fromkeys(self.channels, 0)
        self._spools = {}
        # Explicit cancellation or loss of the attached owner stops execution.
        self.stop_requested = asyncio.get_running_loop().create_future()
        # Each active connection is registered with its cleanup-owning handler.
        self._connections = {}
        self._server = None
        self._terminal = None
        self.socket_path = None

    def request_stop(self):
        if not self.stop_requested.done():
            self.stop_requested.set_result(True)

    async def start(self, socket_path):
        """Open resources; the caller must finish even after partial startup."""
        self.socket_path = socket_path
        for kind, path in self.channels.items():
            if path is not None:
                self._spools[kind] = open_new_output(path, "w+b", buffering=0)
        self._server = await asyncio.start_unix_server(self._start_connection, self.socket_path)
        os.chmod(self.socket_path, 0o600)

    async def publish(self, kind, data):
        if self._terminal is not None:
            raise RuntimeError("Output published after termination")
        if not data:
            return
        data = bytes(data)
        offset = self._sizes[kind]
        spool = self._spools.get(kind)
        if spool is not None:
            await deliver_output(spool, data)
        self._sizes[kind] += len(data)
        wire = None
        drain_writer = None
        for follower in self._connections:
            writer = follower.writer
            if follower.offsets is None or not follower.enabled or writer.is_closing():
                continue
            if spool is not None:
                # The open file is the sole source of named output. The
                # follower drains it independently of the producer.
                follower.wake.set()
                continue
            try:
                if follower.owner or writer.transport.get_write_buffer_size() < _HIGH:
                    if wire is None:
                        wire = encode_frame(kind, data, offset=offset)
                    writer.write(wire)
                    if writer.transport.get_write_buffer_size() < _HIGH:
                        continue
                if follower.owner:
                    drain_writer = writer
                else:
                    writer.transport.abort()
            except OSError:
                writer.transport.abort()
        if drain_writer is not None:
            try:
                await drain_writer.drain()
            except OSError:
                drain_writer.transport.abort()

    def sync(self):
        """Durability barrier before publishing successful terminal outcome."""
        directories = {}
        for kind, spool in self._spools.items():
            os.fsync(spool.fileno())
            directories[Path(self.channels[kind]).parent] = None
        for directory in directories:
            fsync_directory(directory)

    def _register_follower(self, connection, offsets, *, output):
        validate_offsets(self.channels, offsets)
        cursors = {}
        for kind in self.channels:
            offset = offsets[kind]
            size = self._sizes[kind]
            # from_bytes=None means observe only newly arriving bytes.
            offset = size if offset is None else offset
            if self.channels[kind] is None:
                if output and offset != size:
                    raise ValueError("Requested live-only output is no longer available")
            else:
                if offset > size:
                    raise ValueError("Offset is beyond the spool")
                cursors[kind] = offset
        connection.writer.transport.set_write_buffer_limits(high=_HIGH, low=_LOW)
        connection.writer.write(STREAM_MAGIC)
        connection.offsets = cursors
        connection.enabled = output

    async def attach_initial(self, connection, *, owner, output=True):
        """Install the inherited connection before the calculation can launch."""
        reader, writer = await asyncio.open_unix_connection(sock=connection)
        follower = _Connection(writer, owner=owner)
        try:
            self._register_follower(
                follower, dict.fromkeys(self.channels, 0), output=output,
            )
        except OSError:
            # Losing the initial socket is observer loss, not launch failure.
            pass
        except BaseException:
            writer.close()
            raise
        else:
            if not reader.at_eof() and not writer.is_closing():
                self._start_connection(reader, writer, connection=follower)
                return
        writer.transport.abort()
        if owner:
            self.request_stop()

    def _start_connection(self, reader, writer, *, connection=None):
        # A connection accepted just before server.close() can arrive here
        # after finish() has taken its snapshot. Do not start another handler.
        if connection is None:
            if self._server is not None and not self._server.is_serving():
                writer.transport.abort()
                return
            connection = _Connection(writer)
        task = asyncio.create_task(self._connect(reader, connection))
        self._connections[connection] = task

        def completed(task):
            del self._connections[connection]
            if not task.cancelled() and (error := task.exception()) is not None:
                task.get_loop().call_exception_handler({
                    "message": "Supervisor connection handler failed",
                    "exception": error,
                    "transport": writer.transport,
                })

        task.add_done_callback(completed)

    async def _connect(self, reader, follower):
        writer = follower.writer
        disconnect_watch = None
        try:
            if follower.offsets is None:
                if not self._server.is_serving():
                    return
                raw = await reader.readline()
                if not self._server.is_serving():
                    return
                if not raw or len(raw) > _MAX_REQUEST:
                    raise ValueError("Malformed supervisor request")
                request = json.loads(raw)
                command = request.get("command")
                if command == "cancel":
                    self.request_stop()
                    writer.write(CANCEL_ACK)
                    await writer.drain()
                    return
                output = request.get("output")
                if command != "observe" or type(output) is not bool:
                    raise ValueError("Invalid supervisor observation request")
                self._register_follower(follower, request.get("offsets"), output=output)
            # Detached clients can disconnect while a calculation is silent.
            # Observe EOF for *every* follower so an idle socket does not
            # remain registered until the next output or terminal event.
            async def read_control():
                while line := await reader.readline():
                    command = line.strip()
                    if command in (b"follow", b"unfollow"):
                        follower.enabled = command == b"follow"
                    else:
                        raise ValueError("Unknown supervisor control command")
                    follower.wake.set()

            # Only named streams have file cursors.
            paths = {kind: self.channels[kind] for kind in follower.offsets}
            disconnect_watch = asyncio.create_task(read_control())

            def on_disconnect(task):
                if task.cancelled():
                    return
                # Release the handler even if it is blocked in drain().
                # Its finally block decides whether the owner still needs to stop execution.
                writer.transport.abort()
                follower.wake.set()

            disconnect_watch.add_done_callback(on_disconnect)
            while True:
                if disconnect_watch.done():
                    return
                if follower.enabled and any(offset < self._sizes[kind] for kind, offset in follower.offsets.items()):
                    await writer.drain()
                    if not follower.enabled or disconnect_watch.done():
                        continue
                    # No await during iteration: published sizes and open
                    # sources are stable until this batch is sent.
                    copied = False
                    for kind, data in read_output_chunks(
                        paths, follower.offsets, self._spools, max_sizes=self._sizes, chunk_size=_CHUNK,
                    ):
                        writer.write(encode_frame(kind, data, offset=follower.offsets[kind]))
                        copied = True
                    if not copied:
                        raise RuntimeError("Supervisor spool truncated")
                    continue
                if self._terminal is not None:
                    # Observation facts belong to this connection, not the
                    # durable native outcome shared by all clients.
                    # Flush the last buffered bytes while the disconnect
                    # watcher still owns EOF detection. The ordinary high-water
                    # drain may return before close() has flushed the socket.
                    writer.transport.set_write_buffer_limits(high=0, low=0)
                    writer.write(encode_frame(
                        "terminal", dict(self._terminal, output_drained=follower.enabled),
                    ))
                    await writer.drain()
                    return
                await follower.wake.wait()
                follower.wake.clear()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, asyncio.IncompleteReadError):
            pass
        finally:
            # Socket failures in publish() also retire this handler.
            if follower.owner and self._terminal is None:
                self.request_stop()
            if disconnect_watch is not None:
                disconnect_watch.cancel()
                await asyncio.gather(disconnect_watch, return_exceptions=True)
            writer.close()
            try:
                await writer.wait_closed()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    async def finish(self, outcome=None):
        """Retire the endpoint, optionally delivering a final outcome to registered observers."""
        if outcome is not None:
            self._terminal = dict(outcome)
        if self._server is not None:
            self._server.close()
            Path(self.socket_path).unlink(missing_ok=True)
        # Only registered followers of a completed calculation can drain.
        # All handlers (including the inherited connection) have one task
        # which owns their cleanup and serves as their completion signal.
        for connection in self._connections:
            if self._terminal is None or connection.offsets is None:
                connection.writer.transport.abort()
            else:
                connection.wake.set()
        await asyncio.gather(*self._connections.values(), return_exceptions=True)
        if self._server is not None:
            await self._server.wait_closed()
        _close_distinct(self._spools.values())


async def follow_socket(path, offsets, stdout, stderr, *, paths,
                        connection=None, output=True, control=None):
    """Deliver FOLLOW output and commit its cursors after successful writes."""
    sinks = {"out": stdout, "err": stderr}
    try:
        reader, writer = await asyncio.open_unix_connection(path, sock=connection)
    except (FileNotFoundError, ConnectionRefusedError, ConnectionResetError,
            ConnectionAbortedError, BrokenPipeError) as exc:
        raise SupervisorConnectionError(str(exc)) from exc
    relay = terminal = None
    try:
        if connection is None:
            try:
                request = {"command": "observe", "offsets": offsets, "output": output}
                writer.write(json.dumps(request).encode() + b"\n")
                await writer.drain()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError) as exc:
                raise SupervisorConnectionError(str(exc)) from exc
        if control is not None:
            async def forward_control():
                try:
                    while line := await control.readline():
                        writer.write(line)
                        await writer.drain()
                finally:
                    writer.close()
            relay = asyncio.create_task(forward_control())
        frames = receive(reader)
        try:
            while True:
                try:
                    kind, offset, data = await frames.__anext__()
                except SupervisorConnectionError:
                    # A normally returned relay means control EOF. Its task
                    # already records the distinction from a failed relay.
                    if (relay is None or not relay.done() or relay.cancelled()
                            or relay.exception() is not None):
                        raise
                    # We deliberately closed this observation. It establishes
                    # neither successful execution nor a terminal receipt.
                    from kkrunner.backends.support.messages import status_reply
                    from kkrunner.execution import RunState
                    return status_reply(RunState.UNKNOWN)
                if kind == "terminal":
                    if control is None:
                        data.pop("output_drained", None)
                    terminal = data
                    return terminal
                previous = offsets[kind]
                if (previous is not None and offset != previous
                        and not (control is not None and paths[kind] is None and offset > previous)):
                    raise ValueError("Supervisor FOLLOW offset mismatch")
                await deliver_output(sinks[kind], data)
                offsets[kind] = offset + len(data)
        finally:
            await frames.aclose()
    finally:
        if relay is not None:
            relay.cancel()
        # Observation has ended. Pending subscription commands have no
        # consumer; do not wait for the peer to drain them before closing.
        writer.transport.abort()
        try:
            if relay is not None:
                await asyncio.gather(relay, return_exceptions=True)
            await writer.wait_closed()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except OSError:
            logging.getLogger(__name__).warning("Supervisor socket cleanup failed", exc_info=True)
        except asyncio.CancelledError:
            if terminal is None or not decode_job_status(terminal).state.is_terminal:
                raise
            logging.getLogger(__name__).warning("Supervisor socket cleanup interrupted after native receipt")
