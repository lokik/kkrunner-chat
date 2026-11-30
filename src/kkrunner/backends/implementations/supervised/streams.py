"""Framed FOLLOW streams and transient sockets."""

import asyncio
import inspect
import json
import os
import shutil
import struct
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

from kkrunner.files.streams import open_new_output
from kkrunner.support.durability import fsync_directory

MAGIC = b"A2SFOLL1"
CANCEL_ACK = b'{"accepted":true}\n'
_HEADER = struct.Struct("!cQQ")
_CODES = {"out": b"O", "err": b"E"}
_BACK = {code: kind for kind, code in _CODES.items()}
_CHUNK = 65536
_HIGH = 512 * 1024
_LOW = 128 * 1024
_MAX_REQUEST = 4096


def stream_paths(stdout_path, stderr_path):
    """Project declared output paths onto the actual FOLLOW channels."""
    paths = {
        "out": None if stdout_path is None else os.fspath(stdout_path),
        "err": None if stderr_path is None else os.fspath(stderr_path),
    }
    if (paths["out"] is not None and paths["err"] is not None
            and os.path.abspath(paths["out"]) == os.path.abspath(paths["err"])):
        del paths["err"]
    return paths


def validate_offsets(paths, offsets):
    """Validate the FOLLOW cursor shape independently of available bytes."""
    if not isinstance(offsets, dict) or offsets.keys() != paths.keys():
        raise ValueError("Invalid stream offsets")
    for kind, offset in offsets.items():
        if offset is not None and (type(offset) is not int or offset < 0):
            raise ValueError(f"Invalid {kind} output offset")


def frame(kind, offset, data):
    return _HEADER.pack(_CODES[kind], offset, len(data)) + data


class SupervisorConnectionError(ConnectionError):
    """Socket I/O failed, independently of the client's output consumer."""


async def receive(reader):
    """Yield offset-bearing stream frames followed by terminal facts."""
    try:
        try:
            magic = await reader.readexactly(len(MAGIC))
        except asyncio.IncompleteReadError as exc:
            if not MAGIC.startswith(exc.partial):
                raise ValueError("Unknown supervisor stream protocol") from exc
            raise
        if magic != MAGIC:
            raise ValueError("Unknown supervisor stream protocol")
        while True:
            code, offset, length = _HEADER.unpack(await reader.readexactly(_HEADER.size))
            if length > (_MAX_REQUEST if code == b"T" else _CHUNK):
                raise ValueError("Oversized supervisor frame")
            payload = await reader.readexactly(length)
            if code == b"T":
                yield "terminal", 0, json.loads(payload)
                return
            if code not in _BACK:
                raise ValueError("Invalid supervisor channel")
            yield _BACK[code], offset, payload
    except (asyncio.IncompleteReadError, BrokenPipeError, ConnectionResetError, ConnectionAbortedError) as exc:
        raise SupervisorConnectionError(str(exc)) from exc


@dataclass
class _Channel:
    path: str | None
    size: int = 0
    spool: BinaryIO | None = None


@dataclass(eq=False)
class _Connection:
    writer: asyncio.StreamWriter
    offsets: dict | None = None
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    enabled: bool = True
    task: asyncio.Task | None = None


class SupervisorStreams:
    """One event loop writes the spools and fans out output to followers.

    A supplied socket_path transfers ownership of its dedicated temporary
    parent directory to this instance; never pass a shared directory.
    """

    def __init__(self, stdout_path=None, stderr_path=None, *, detached=True, socket_path=None):
        self.channels = {kind: _Channel(path)
                         for kind, path in stream_paths(stdout_path, stderr_path).items()}
        self.detached = detached
        # Explicit cancellation or loss of the attached owner stops execution.
        self.stop_requested = asyncio.Event()
        self._session_follower = None
        self._connections = {}
        self._server = None
        self._terminal = None
        self.socket_path = socket_path

    async def start(self):
        try:
            for channel in self.channels.values():
                if channel.path is not None:
                    Path(channel.path).parent.mkdir(parents=True, exist_ok=True)
                    channel.spool = open_new_output(channel.path, "w+b", buffering=0)
            if self.socket_path is None:
                self.socket_path = os.path.join(tempfile.mkdtemp(prefix="kkrunner-follow-"), "socket")
            self._server = await asyncio.start_unix_server(self._start_connection, self.socket_path)
            os.chmod(self.socket_path, 0o600)
            return self.socket_path
        except BaseException as startup_error:
            # Keep the original startup failure as the raised exception,
            # while retaining the cleanup failure as its explicit cause.
            try:
                await self.finish()
            except BaseException as cleanup_error:
                raise startup_error from cleanup_error
            raise

    async def publish(self, kind, data):
        if self._terminal is not None:
            raise RuntimeError("Output published after termination")
        if not data:
            return
        data = bytes(data)
        channel = self.channels[kind]
        offset = channel.size
        if channel.spool is not None:
            if channel.spool.write(data) != len(data):
                raise OSError("Incomplete process output write")
        channel.size += len(data)
        wire = None
        drain_writer = None
        named = channel.path is not None
        for follower in self._connections.values():
            writer = follower.writer
            if follower.offsets is None or not follower.enabled or writer.is_closing():
                continue
            # A lagging named channel catches up from its original file.
            if named and follower.offsets[kind] < offset:
                follower.wake.set()
                continue
            owner = follower is self._session_follower
            blocking = owner and not named
            try:
                if blocking or writer.transport.get_write_buffer_size() < _HIGH:
                    if wire is None:
                        wire = frame(kind, offset, data)
                    writer.write(wire)
                    follower.offsets[kind] += len(data)
                if writer.transport.get_write_buffer_size() >= _HIGH:
                    if blocking:
                        # Only the attached live-only owner applies backpressure.
                        drain_writer = writer
                    elif not named:
                        writer.transport.abort()
                    elif follower.offsets[kind] < channel.size:
                        follower.wake.set()
            except (ConnectionError, OSError):
                # Failure of an observer is not failure of the output file.
                if owner:
                    self.stop_requested.set()
                writer.transport.abort()
        if drain_writer is not None:
            try:
                await drain_writer.drain()
            except (ConnectionError, OSError):
                self.stop_requested.set()
                drain_writer.transport.abort()

    def sync(self):
        """Durability barrier before publishing successful terminal outcome."""
        directories = {}
        for channel in self.channels.values():
            if channel.spool is not None:
                os.fsync(channel.spool.fileno())
                directories[Path(channel.path).parent] = None
        for directory in directories:
            fsync_directory(directory)

    def terminal(self, outcome):
        self._terminal = dict(outcome)
        for connection in self._connections.values():
            if connection.offsets is not None:
                connection.wake.set()

    def _register_follower(self, connection, offsets, *, output=True):
        if offsets is None:
            offsets = dict.fromkeys(self.channels, 0)
            output = False
        validate_offsets(self.channels, offsets)
        cursors = {}
        for kind, offset in offsets.items():
            channel = self.channels[kind]
            if offset is None:
                # from_bytes=None means observe only newly arriving bytes.
                cursors[kind] = channel.size
                continue
            if channel.path is not None and offset > channel.size:
                raise ValueError("Offset is beyond the spool")
            if output and channel.path is None and offset != channel.size:
                raise ValueError("Requested live-only output is no longer available")
            cursors[kind] = offset
        connection.writer.transport.set_write_buffer_limits(high=_HIGH, low=_LOW)
        connection.writer.write(MAGIC)
        connection.offsets = cursors
        connection.enabled = output

    async def attach_initial(self, connection, *, output=True):
        """Install the inherited connection before the calculation can launch."""
        reader, writer = await asyncio.open_unix_connection(sock=connection)
        follower = _Connection(writer)
        try:
            self._register_follower(
                follower, dict.fromkeys(self.channels, 0), output=output,
            )
        except BaseException:
            writer.close()
            raise
        if not self.detached:
            self._session_follower = follower
            if reader.at_eof() or writer.is_closing():
                self.stop_requested.set()
        self._start_connection(reader, writer, connection=follower)

    def _start_connection(self, reader, writer, *, connection=None):
        # A connection accepted just before server.close() can arrive here
        # after finish() has taken its snapshot. Do not start another handler.
        if connection is None:
            if self._server is not None and not self._server.is_serving():
                writer.transport.abort()
                return
            connection = _Connection(writer)
        task = asyncio.create_task(self._connect(reader, writer, connection=connection))
        connection.task = task
        self._connections[writer] = connection

        def completed(task):
            self._connections.pop(writer)
            if not task.cancelled() and (error := task.exception()) is not None:
                task.get_loop().call_exception_handler({
                    "message": "Supervisor connection handler failed",
                    "exception": error,
                    "transport": writer.transport,
                })

        task.add_done_callback(completed)

    async def _connect(self, reader, writer, *, connection):
        follower = connection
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
                if request.get("command") == "cancel":
                    self.stop_requested.set()
                    writer.write(CANCEL_ACK)
                    await writer.drain()
                    return
                if request.get("command") == "wait":
                    self._register_follower(follower, request.get("offsets"), output=False)
                elif request.get("command") == "follow" and isinstance(request.get("offsets"), dict):
                    self._register_follower(follower, request["offsets"])
                else:
                    raise ValueError("Unknown supervisor command or invalid offsets")
            # Detached clients can disconnect while a calculation is silent.
            # Observe EOF for *every* follower so an idle socket does not
            # remain registered until the next output or terminal event.
            async def read_control():
                while line := await reader.readline():
                    command = line.strip()
                    if command == b"unfollow":
                        follower.enabled = False
                    elif command == b"follow":
                        if not follower.enabled:
                            # Named files resume at their previous cursor.
                            # Unrecorded bytes from an unsubscribed interval
                            # cannot be replayed.
                            for kind, channel in self.channels.items():
                                if channel.path is None:
                                    follower.offsets[kind] = channel.size
                            follower.enabled = True
                    else:
                        raise ValueError("Unknown supervisor control command")
                    follower.wake.set()

            disconnect_watch = asyncio.create_task(read_control())

            def on_disconnect(task):
                if task.cancelled():
                    return
                if follower is self._session_follower:
                    self.stop_requested.set()
                # EOF also releases a writer blocked in drain().
                writer.transport.abort()
                follower.wake.set()

            disconnect_watch.add_done_callback(on_disconnect)
            while True:
                if disconnect_watch is not None and disconnect_watch.done():
                    return
                if follower.enabled and any(
                    offset < self.channels[kind].size for kind, offset in follower.offsets.items()
                ):
                    await writer.drain()
                    if not follower.enabled:
                        continue
                    for kind, offset in follower.offsets.items():
                        channel = self.channels[kind]
                        if offset < channel.size:
                            if channel.spool is None:
                                raise ConnectionError("Follower output is no longer available")
                            data = os.pread(channel.spool.fileno(), min(_CHUNK, channel.size - offset), offset)
                            if not data:
                                raise RuntimeError("Supervisor spool truncated")
                            writer.write(frame(kind, offset, data))
                            follower.offsets[kind] += len(data)
                            break
                    continue
                if self._terminal is not None:
                    # Observation facts belong to this connection, not the
                    # durable native outcome shared by all clients.
                    payload = json.dumps(
                        dict(self._terminal, output_drained=follower.enabled),
                        separators=(",", ":"),
                    ).encode()
                    writer.write(_HEADER.pack(b"T", 0, len(payload)) + payload)
                    await writer.drain()
                    return
                await follower.wake.wait()
                follower.wake.clear()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, asyncio.IncompleteReadError):
            pass
        finally:
            if follower is self._session_follower and self._terminal is None:
                self.stop_requested.set()
            if disconnect_watch is not None:
                disconnect_watch.cancel()
                await asyncio.gather(disconnect_watch, return_exceptions=True)
            writer.close()
            try:
                await writer.wait_closed()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    def stop_accepting(self):
        """Retire the execution endpoint without closing existing followers."""
        if self._server is not None:
            self._server.close()
            Path(self.socket_path).unlink(missing_ok=True)

    async def finish(self):
        """Let active clients drain their replay and close their connections."""
        self.stop_accepting()
        # Only registered followers of a completed calculation can drain.
        # All handlers (including the inherited connection) have one task
        # which owns their cleanup and serves as their completion signal.
        for connection in self._connections.values():
            if self._terminal is None or connection.offsets is None:
                connection.writer.transport.abort()
        await asyncio.gather(*(connection.task for connection in self._connections.values()),
                             return_exceptions=True)
        if self._server is not None:
            await self._server.wait_closed()
        for channel in self.channels.values():
            if channel.spool is not None:
                channel.spool.close()
        if self.socket_path is not None:
            shutil.rmtree(os.path.dirname(self.socket_path), ignore_errors=True)


def output_callback(stdout, stderr, offsets, *, live_only=()):
    """Validate byte positions and deliver to synchronous or asynchronous sinks."""
    streams = {"out": stdout, "err": stderr}

    async def on_chunk(kind, offset, data):
        previous = offsets[kind]
        if previous is not None and offset != previous and not (kind in live_only and offset > previous):
            raise ValueError("Supervisor FOLLOW offset mismatch")
        offsets[kind] = offset + len(data)
        sink = streams[kind]
        result = sink.write(data)
        if inspect.isawaitable(result):
            await result
        sink.flush()

    return on_chunk


async def follow_socket(path, offsets, on_chunk, *, connection=None, output=True, control=None):
    """Read an initial inherited connection or request FOLLOW on a named socket."""
    try:
        reader, writer = await asyncio.open_unix_connection(path, sock=connection)
    except (FileNotFoundError, ConnectionRefusedError, ConnectionResetError,
            ConnectionAbortedError, BrokenPipeError) as exc:
        raise SupervisorConnectionError(str(exc)) from exc
    relay = None
    control_eof = False
    try:
        if connection is None:
            try:
                request = {"command": "follow" if output and offsets is not None else "wait", "offsets": offsets}
                writer.write(json.dumps(request).encode() + b"\n")
                await writer.drain()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError) as exc:
                raise SupervisorConnectionError(str(exc)) from exc
        if control is not None:
            async def forward_control():
                nonlocal control_eof
                try:
                    while line := await control.readline():
                        writer.write(line)
                        await writer.drain()
                    control_eof = True
                finally:
                    writer.close()
            relay = asyncio.create_task(forward_control())
        frames = receive(reader)
        try:
            while True:
                try:
                    kind, offset, data = await frames.__anext__()
                except SupervisorConnectionError:
                    if not control_eof:
                        raise
                    # We deliberately closed this observation. It establishes
                    # neither successful execution nor a terminal receipt.
                    from kkrunner.backends.support.messages import status_reply
                    from kkrunner.execution import RunState
                    return status_reply(RunState.UNKNOWN)
                if kind == "terminal":
                    if control is None:
                        data.pop("output_drained", None)
                    return data
                result = on_chunk(kind, offset, data)
                if inspect.isawaitable(result):
                    await result
        finally:
            await frames.aclose()
    finally:
        if relay is not None:
            relay.cancel()
            await asyncio.gather(relay, return_exceptions=True)
        writer.close()
        try:
            await writer.wait_closed()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # Cleanup must preserve a received terminal result or the original
            # protocol/callback failure when the supervisor closes its socket.
            pass
