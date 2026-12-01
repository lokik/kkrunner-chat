"""Regression tests for the transient supervisor FOLLOW service."""

from pathlib import Path

import asyncio
import io
import tempfile

import pytest

from kkrunner.backends.implementations.supervised.streams import (
    _HIGH, SupervisorStreams, _Connection, follow_socket,
)
from kkrunner.files.streams import select_stream_paths
from kkrunner.remote.stream import STREAM_MAGIC, _HEADER, encode_frame


def _streams(stdout=None, stderr=None):
    return SupervisorStreams(select_stream_paths(
        {"out": stdout, "err": stderr}, include_unnamed=True,
    ))


@pytest.fixture
def _socket_path():
    with tempfile.TemporaryDirectory(prefix="kkrunner-test-") as directory:
        yield lambda: str(Path(tempfile.mkdtemp(dir=directory)) / "socket")


@pytest.fixture
def opened_spools(monkeypatch):
    from kkrunner.backends.implementations.supervised import streams as module

    opened = []
    original = module.open_new_output

    def track(*args, **kwargs):
        spool = original(*args, **kwargs)
        opened.append(spool)
        return spool

    monkeypatch.setattr(module, "open_new_output", track)
    return opened


def _registered(streams):
    return [connection for connection in streams._connections
            if connection.offsets is not None]


async def _wait_registered(streams):
    while not _registered(streams):
        await asyncio.sleep(0)


def test_supervisor_live_replay_and_terminal(tmp_path, _socket_path):

    async def run():
        output = tmp_path / "out"
        error = tmp_path / "err"
        streams = _streams(output, error)
        await streams.start(_socket_path())
        try:
            await streams.publish("out", b"before\n")
            await streams.publish("err", b"warning\n")
            offsets = {"out": 0, "err": 0}
            out, err = io.BytesIO(), io.BytesIO()
            follower = asyncio.create_task(follow_socket(streams.socket_path, offsets, out, err, paths=select_stream_paths({"out": output, "err": error}, include_unnamed=True)))
            await asyncio.wait_for(_wait_registered(streams), 2)
            await streams.publish("out", b"after\n")
            await asyncio.wait_for(streams.finish({"state": "finished", "return_code": 0}), 2)
            outcome = await asyncio.wait_for(follower, 2)
            assert outcome == {"state": "finished", "return_code": 0}
            assert out.getvalue() == b"before\nafter\n"
            assert err.getvalue() == b"warning\n"
            assert offsets == {"out": 13, "err": 8}
            assert output.read_bytes() == b"before\nafter\n"
            assert error.read_bytes() == b"warning\n"
        finally:
            await streams.finish()

    asyncio.run(run())


def test_replay_rechecks_subscription_after_drain(tmp_path, monkeypatch, _socket_path):
    from kkrunner.backends.implementations.supervised.streams import receive

    async def run():
        streams = _streams(tmp_path / "out", None)
        await streams.start(_socket_path())
        await streams.publish("out", b"saved")
        draining = asyncio.Event()
        release = asyncio.Event()
        original = asyncio.StreamWriter.drain

        async def drain(writer):
            if any(c.writer is writer for c in streams._connections) and not draining.is_set():
                draining.set()
                await release.wait()
            await original(writer)

        monkeypatch.setattr(asyncio.StreamWriter, "drain", drain)
        reader, writer = await asyncio.open_unix_connection(streams.socket_path)
        try:
            writer.write(b'{"command":"observe","output":true,"offsets":{"out":0,"err":0}}\n')
            await writer.drain()
            await asyncio.wait_for(draining.wait(), 2)
            follower = next(iter(_registered(streams)))
            writer.write(b"unfollow\n")
            await writer.drain()

            async def wait_disabled():
                while follower.enabled:
                    await asyncio.sleep(0)

            await asyncio.wait_for(wait_disabled(), 2)
            release.set()
            await asyncio.wait_for(streams.finish({"state": "finished", "return_code": 0}), 2)
            assert [item async for item in receive(reader)] == [
                ("terminal", 0, {"state": "finished", "return_code": 0, "output_drained": False}),
            ]
        finally:
            release.set()
            writer.close()
            await writer.wait_closed()
            await streams.finish()

    asyncio.run(run())


def test_supervisor_follow_resumes_from_offset(tmp_path, _socket_path):

    async def run():
        streams = _streams(tmp_path / "out", tmp_path / "err")
        await streams.start(_socket_path())
        try:
            await streams.publish("out", b"abcdef")
            await streams.publish("err", b"12345")
            offsets = {"out": 3, "err": 2}
            out, err = io.BytesIO(), io.BytesIO()
            follower = asyncio.create_task(follow_socket(streams.socket_path, offsets, out, err, paths=select_stream_paths({"out": tmp_path / "out", "err": tmp_path / "err"}, include_unnamed=True)))
            await asyncio.wait_for(_wait_registered(streams), 2)
            await asyncio.wait_for(streams.finish({"state": "failed", "return_code": 7}), 2)
            result = await asyncio.wait_for(follower, 2)
            assert out.getvalue() == b"def"
            assert err.getvalue() == b"345"
            assert offsets == {"out": 6, "err": 5}
            assert result["return_code"] == 7
        finally:
            await streams.finish()

    asyncio.run(run())


def test_supervisor_merged_output_uses_one_cursor(tmp_path, _socket_path):

    async def run():
        target = tmp_path / "merged"
        streams = _streams(target, target)
        await streams.start(_socket_path())
        try:
            await streams.publish("out", b"stdout")
            await streams.publish("out", b"stderr")
            offsets = {"out": 0}
            out = io.BytesIO()
            follower = asyncio.create_task(follow_socket(streams.socket_path, offsets, out, None, paths=select_stream_paths({"out": target, "err": target}, include_unnamed=True)))
            await asyncio.wait_for(_wait_registered(streams), 2)
            await asyncio.wait_for(streams.finish({"state": "finished", "return_code": 0}), 2)
            await asyncio.wait_for(follower, 2)
            assert out.getvalue() == b"stdoutstderr"
            assert offsets == {"out": 12}
            assert target.read_bytes() == b"stdoutstderr"
        finally:
            await streams.finish()

    asyncio.run(run())


@pytest.mark.parametrize("finished", [False, True])
def test_supervisor_follow_uses_one_channel_for_equivalent_paths(tmp_path, monkeypatch, finished, _socket_path):
    import io
    from kkrunner.backends.implementations.supervised import backend

    async def check():
        target = tmp_path / "merged"
        alias = str(tmp_path / "unused") + "/../merged"
        (tmp_path / "unused").mkdir()
        streams = _streams(target, alias)
        await streams.start(_socket_path())
        path = streams.socket_path
        facts = {"state": "finished", "return_code": 0}
        monkeypatch.setattr(backend, "decode_handle", lambda *args, **kwargs: {"socket_path": path})
        monkeypatch.setattr(backend, "_status", lambda handle: facts)
        try:
            await streams.publish("out", b"stdout")
            await streams.publish("out", b"stderr")
            if finished:
                await streams.finish(facts)
            out, err = io.BytesIO(), io.BytesIO()
            follower = asyncio.create_task(backend.SupervisedBackend.follow(
                "unused", out, err, stdout_path=target, stderr_path=alias,
                stdout_offset=3,
            ))
            if not finished:
                await asyncio.wait_for(_wait_registered(streams), 2)
                await asyncio.wait_for(streams.finish(facts), 2)
            result = await asyncio.wait_for(follower, 2)
            assert result == facts
            assert out.getvalue() == b"outstderr"
            assert err.getvalue() == b""
        finally:
            if not finished:
                await streams.finish()

    asyncio.run(check())


@pytest.mark.parametrize("merged", [False, True])
def test_initial_follow_uses_normalized_channel_projection(tmp_path, monkeypatch, merged):
    import io
    import sys
    from kkrunner.backends.implementations.supervised import backend

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    initial_cursors = []
    original = backend.follow_socket
    project = backend.select_stream_paths
    projections = []

    def project_once(paths, **kwargs):
        paths = project(paths, **kwargs)
        projections.append(paths)
        return paths

    monkeypatch.setattr(backend, "select_stream_paths", project_once)

    async def capture(path, offsets, stdout, stderr, **kwargs):
        initial_cursors.append(dict(offsets))
        return await original(path, offsets, stdout, stderr, **kwargs)

    monkeypatch.setattr(backend, "follow_socket", capture)

    async def check():
        out, err = io.BytesIO(), io.BytesIO()
        logs = tmp_path / "logs"
        logs.mkdir()
        (logs / "stale").write_bytes(b"old")
        target = logs / "merged"
        reply = await asyncio.wait_for(backend.SupervisedBackend.stream(
            {
                "directory": str(tmp_path),
                "argv": [sys.executable, "-c", "import os; os.write(1, b'out'); os.write(2, b'err')"],
                "output_file": "logs/merged",
                "error_file": str(target) if merged else "logs/stderr",
                "output_declarations": [["logs", "tree"]],
                "detached": False,
            },
            stdout=out, stderr=err, started=lambda reply: None,
        ), 10)
        assert reply["state"] == "finished"
        assert out.getvalue() == (b"outerr" if merged else b"out")
        assert err.getvalue() == (b"" if merged else b"err")
        assert initial_cursors == ([{"out": 0}] if merged else [{"out": 0, "err": 0}])
        assert projections == ([{"out": str(target)}] if merged else
                               [{"out": str(target), "err": str(logs / "stderr")}])
        assert not (logs / "stale").exists()
        assert target.read_bytes() == out.getvalue()
        if not merged:
            assert (logs / "stderr").read_bytes() == err.getvalue()

    asyncio.run(check())


@pytest.mark.parametrize("output", [False, True])
@pytest.mark.parametrize("offsets", [None, {}, {"out": 0}])
def test_supervisor_requires_complete_cursors_for_observation(tmp_path, output, offsets, _socket_path):
    import json


    async def check():
        streams = _streams(tmp_path / "out", tmp_path / "err")
        await streams.start(_socket_path())
        try:
            reader, writer = await asyncio.open_unix_connection(streams.socket_path)
            try:
                request = {"command": "observe", "output": output, "offsets": offsets}
                writer.write(json.dumps(request).encode() + b"\n")
                await writer.drain()
                assert await asyncio.wait_for(reader.read(), 2) == b""
                assert not _registered(streams)
            finally:
                writer.close()
                await writer.wait_closed()
            # A complete request is accepted with or without output.
            reader, writer = await asyncio.open_unix_connection(streams.socket_path)
            try:
                writer.write(json.dumps({
                    "command": "observe", "output": output, "offsets": {"out": 0, "err": 0},
                }).encode() + b"\n")
                await writer.drain()
                assert await asyncio.wait_for(reader.readexactly(len(STREAM_MAGIC)), 2) == STREAM_MAGIC
                follower, = _registered(streams)
                assert follower.enabled is output
            finally:
                writer.close()
                await writer.wait_closed()
        finally:
            await streams.finish()

    asyncio.run(check())


@pytest.mark.parametrize("output", [None, 0, "true"])
def test_supervisor_requires_explicit_boolean_subscription(tmp_path, output, _socket_path):
    import json

    async def check():
        streams = _streams()
        await streams.start(_socket_path())
        try:
            reader, writer = await asyncio.open_unix_connection(streams.socket_path)
            try:
                request = {"command": "observe", "offsets": {"out": 0, "err": 0}}
                if output is not None:
                    request["output"] = output
                writer.write(json.dumps(request).encode() + b"\n")
                await writer.drain()
                assert await asyncio.wait_for(reader.read(), 2) == b""
                assert not _registered(streams)
            finally:
                writer.close()
                await writer.wait_closed()
        finally:
            await streams.finish()

    asyncio.run(check())


def test_supervisor_rejects_offsets_outside_spool(tmp_path, _socket_path):

    async def run():
        streams = _streams(tmp_path / "out", tmp_path / "err")
        await streams.start(_socket_path())
        try:
            await streams.publish("out", b"a")
            with pytest.raises((asyncio.IncompleteReadError, ConnectionError)):
                await follow_socket(streams.socket_path, {"out": 2, "err": 0}, None, None,
                                    paths=select_stream_paths({"out": tmp_path / "out", "err": tmp_path / "err"}, include_unnamed=True))
        finally:
            await streams.finish()

    asyncio.run(run())


def test_attached_supervisor_detects_only_inherited_connection_disconnect(tmp_path, _socket_path):
    import socket

    async def run():
        streams = _streams(tmp_path / "out", tmp_path / "err")
        await streams.start(_socket_path())
        connection, supervisor = socket.socketpair()
        owner_writer = None
        try:
            # The listening socket can accept a subscriber while the inherited
            # connection is still being installed during supervisor startup.
            reader, writer = await asyncio.open_unix_connection(streams.socket_path)
            try:
                writer.write(b'{"command":"observe","output":true,"offsets":{"out":0,"err":0}}\n')
                await writer.drain()
                assert await asyncio.wait_for(reader.readexactly(8), 2) == STREAM_MAGIC
                subscriber = next(iter(_registered(streams)))
                assert not subscriber.owner

                await streams.attach_initial(supervisor, owner=True)
                owner_reader, owner_writer = await asyncio.open_unix_connection(sock=connection)
                assert await asyncio.wait_for(owner_reader.readexactly(8), 2) == STREAM_MAGIC
                assert {c for c in _registered(streams) if c.owner} == set(_registered(streams)) - {subscriber}

                subscriber_task = streams._connections[subscriber]
                writer.close()
                await writer.wait_closed()
                await asyncio.wait_for(subscriber_task, 2)
                assert subscriber not in streams._connections
                assert not streams.stop_requested.done()

                owner_writer.close()
                await owner_writer.wait_closed()
                await asyncio.wait_for(asyncio.shield(streams.stop_requested), 2)
                assert not subscriber.owner
            finally:
                writer.close()
                await writer.wait_closed()
        finally:
            if owner_writer is not None:
                owner_writer.close()
                await owner_writer.wait_closed()
            else:
                connection.close()
                supervisor.close()
            await streams.finish()

    asyncio.run(run())


@pytest.mark.parametrize("owner", [False, True])
def test_terminal_flush_can_be_interrupted_by_observer_eof(owner, _socket_path):
    import socket

    async def check():
        streams = _streams()
        await streams.start(_socket_path())
        client, supervisor = socket.socketpair()
        supervisor.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        finishing = None
        try:
            await streams.attach_initial(supervisor, owner=owner)
            follower, = _registered(streams)
            await streams.publish("out", b"x" * 65536)
            assert 0 < follower.writer.transport.get_write_buffer_size() < _HIGH
            finishing = asyncio.create_task(streams.finish({"state": "finished", "return_code": 0}))

            async def wait_for_flush():
                while follower.writer.transport.get_write_buffer_limits() != (0, 0):
                    await asyncio.sleep(0)

            await asyncio.wait_for(wait_for_flush(), 2)
            assert not finishing.done()
            # The peer stops sending commands while still not reading the
            # pending output. EOF must abort the terminal flush.
            client.shutdown(socket.SHUT_WR)
            await asyncio.wait_for(finishing, 2)
            assert not streams._connections
            assert not streams.stop_requested.done()
        finally:
            client.close()
            if finishing is None:
                await streams.finish()
            else:
                await asyncio.gather(finishing, return_exceptions=True)

    asyncio.run(check())


def test_owner_disconnect_during_terminal_delivery_does_not_request_stop(monkeypatch, _socket_path):
    import socket

    async def run():
        streams = _streams()
        await streams.start(_socket_path())
        client, supervisor = socket.socketpair()
        await streams.attach_initial(supervisor, owner=True)
        reader, writer = await asyncio.open_unix_connection(sock=client)
        follower = next(iter(_registered(streams)))
        draining = asyncio.Event()
        release = asyncio.Event()
        original = asyncio.StreamWriter.drain

        async def drain(stream):
            if stream is follower.writer:
                draining.set()
                await release.wait()
            await original(stream)

        monkeypatch.setattr(asyncio.StreamWriter, "drain", drain)
        finishing = None
        try:
            assert await asyncio.wait_for(reader.readexactly(8), 2) == STREAM_MAGIC
            finishing = asyncio.create_task(streams.finish({"state": "finished", "return_code": 0}))
            await asyncio.wait_for(draining.wait(), 2)
            writer.close()
            await writer.wait_closed()

            async def wait_disconnected():
                while not follower.writer.is_closing():
                    await asyncio.sleep(0)
                # Allow the control reader's completion callback to run.
                await asyncio.sleep(0)

            await asyncio.wait_for(wait_disconnected(), 2)
            release.set()
            await asyncio.wait_for(finishing, 2)
            assert not streams.stop_requested.done()
            assert not streams._connections
        finally:
            release.set()
            writer.close()
            await writer.wait_closed()
            if finishing is None:
                await streams.finish()
            else:
                await asyncio.gather(finishing, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("persist_streams", (False, True))
def test_detached_supervisor_releases_silent_disconnected_followers(tmp_path, persist_streams, _socket_path):

    async def run():
        out = tmp_path / "out" if persist_streams else None
        err = tmp_path / "err" if persist_streams else None
        streams = _streams(out, err)
        await streams.start(_socket_path())
        try:
            for _ in range(3):
                reader, writer = await asyncio.open_unix_connection(streams.socket_path)
                writer.write(b'{"command":"observe","output":true,"offsets":{"out":0,"err":0}}\n')
                await writer.drain()
                assert await reader.readexactly(8) == STREAM_MAGIC
                assert len(_registered(streams)) == 1
                follower = next(iter(_registered(streams)))
                task = streams._connections[follower]
                writer.close()
                await writer.wait_closed()
                await asyncio.wait_for(task, 2)
                assert not streams._connections
                assert not streams.stop_requested.done()
            await asyncio.wait_for(streams.finish({"state": "finished", "return_code": 0}), 2)
        finally:
            await streams.finish()

    asyncio.run(run())


def test_none_streams_live_only_without_spool_files(tmp_path, _socket_path):

    async def run():
        streams = _streams(None, None)
        await streams.start(_socket_path())
        try:
            out, err = io.BytesIO(), io.BytesIO()
            offsets = {"out": 0, "err": 0}
            task = asyncio.create_task(
                follow_socket(streams.socket_path, offsets, out, err, paths=select_stream_paths({"out": None, "err": None}, include_unnamed=True))
            )
            await asyncio.wait_for(_wait_registered(streams), 2)
            await streams.publish("out", b"observed")
            await streams.publish("err", b"warning")
            streams.sync()
            await asyncio.wait_for(streams.finish({"state": "finished", "return_code": 0}), 2)
            assert (await asyncio.wait_for(task, 2))["return_code"] == 0
            assert out.getvalue() == b"observed"
            assert err.getvalue() == b"warning"
            assert list(tmp_path.iterdir()) == []
            assert offsets == {"out": 8, "err": 7}
        finally:
            await streams.finish()

    asyncio.run(run())


def test_live_only_stream_does_not_replay_earlier_bytes(tmp_path, _socket_path):

    async def run():
        streams = _streams(None, None)
        await streams.start(_socket_path())
        try:
            await streams.publish("out", b"old")
            offsets = {"out": None, "err": None}
            out, err = io.BytesIO(), io.BytesIO()
            follower = asyncio.create_task(follow_socket(streams.socket_path, offsets, out, err, paths=select_stream_paths({"out": None, "err": None}, include_unnamed=True)))
            await asyncio.wait_for(_wait_registered(streams), 2)
            await streams.publish("out", b"new")
            await asyncio.wait_for(streams.finish({"state": "finished", "return_code": 0}), 2)
            await asyncio.wait_for(follower, 2)
            assert out.getvalue() == b"new"
            assert offsets == {"out": 6, "err": None}
        finally:
            await streams.finish()

    asyncio.run(run())


def test_supervisor_writes_declared_output_during_execution(tmp_path, _socket_path):

    async def run():
        output, error = (tmp_path / "out", tmp_path / "err")
        output.write_bytes(b"old")
        streams = _streams(output, error)
        await streams.start(_socket_path())
        try:
            assert output.read_bytes() == b""
            await streams.publish("out", b"partial")
            await streams.publish("err", b"diagnostic")
            assert output.read_bytes() == b"partial"
            assert error.read_bytes() == b"diagnostic"
            await asyncio.wait_for(streams.finish({"state": "cancelled", "return_code": -15}), 2)
        finally:
            await streams.finish()
        assert output.read_bytes() == b"partial"
        assert error.read_bytes() == b"diagnostic"

    asyncio.run(run())


def test_terminal_drains_slow_client_and_closes_connection(tmp_path, _socket_path):
    from kkrunner.backends.implementations.supervised.streams import receive

    async def run():
        output = tmp_path / "out"
        streams = _streams(output, None)
        await streams.start(_socket_path())
        reader, writer = await asyncio.open_unix_connection(streams.socket_path)
        writer.write(b'{"command":"observe","output":true,"offsets":{"out":0,"err":0}}\n')
        await writer.drain()
        # Wait until the observer is registered, without consuming its greeting.
        await asyncio.wait_for(_wait_registered(streams), 2)
        try:
            for _ in range(1024):
                await streams.publish("out", b"x" * 8192)
            finishing = asyncio.create_task(streams.finish({"state": "finished", "return_code": 0}))
            await asyncio.sleep(.1)
            assert not finishing.done()
            assert not Path(streams.socket_path).exists()
            with pytest.raises(FileNotFoundError):
                await asyncio.open_unix_connection(streams.socket_path)

            # A new calculation can use the same path once native completion
            # was published, while the old subscriber is still draining.
            second = _streams(output, None)
            await second.start(_socket_path())
            try:
                await second.publish("out", b"second calculation")
                assert output.read_bytes() == b"second calculation"
            finally:
                await second.finish()

            count = 0
            async for kind, offset, data in receive(reader):
                if kind == "terminal":
                    assert data["return_code"] == 0
                else:
                    assert offset == count
                    assert data == b"x" * len(data)
                    count += len(data)
            assert count == 1024 * 8192
            # The server closes its end without waiting for client close.
            assert await reader.read() == b""
            await asyncio.wait_for(finishing, 5)
        finally:
            writer.close()
            await writer.wait_closed()

    asyncio.run(run())


class _FakeFollowerTransport:
    def __init__(self, buffered=0):
        self.buffered = buffered
        self.aborted = False

    def get_write_buffer_size(self):
        return self.buffered

    def abort(self):
        self.aborted = True


class _FakeFollowerWriter:
    def __init__(self, buffered=0):
        self.transport = _FakeFollowerTransport(buffered)
        self.frames = []

    def is_closing(self):
        return self.transport.aborted

    def write(self, data):
        self.frames.append(data)
        self.transport.buffered += len(data)


@pytest.mark.parametrize("named", ["out", "err"])
def test_live_only_channel_is_delivered_during_named_channel_replay(tmp_path, _socket_path, named):
    async def run():
        live = "err" if named == "out" else "out"
        paths = {kind: tmp_path / kind if kind == named else None
                 for kind in ("out", "err")}
        streams = _streams(paths["out"], paths["err"])
        await streams.start(_socket_path())
        try:
            await streams.publish(named, b"previous named output")
            sinks = {kind: io.BytesIO() for kind in paths}
            task = asyncio.create_task(follow_socket(
                streams.socket_path, dict.fromkeys(paths, 0), sinks["out"], sinks["err"],
                paths=paths,
            ))
            await asyncio.wait_for(_wait_registered(streams), 2)
            await streams.publish(live, b"live output")
            await asyncio.wait_for(streams.finish({"state": "finished", "return_code": 0}), 2)
            assert (await asyncio.wait_for(task, 2))["state"] == "finished"
            assert sinks[named].getvalue() == b"previous named output"
            assert sinks[live].getvalue() == b"live output"
        finally:
            await streams.finish()

    asyncio.run(run())



@pytest.mark.parametrize("already_full", (False, True))
def test_live_only_publish_backpressure_before_and_after_write(already_full):

    async def check():
        streams = _streams()
        data = b"payload"
        wire = encode_frame("out", data, offset=0)
        buffered = _HIGH if already_full else _HIGH - len(wire) + 1
        writer = _FakeFollowerWriter(buffered=buffered)
        follower = _Connection(writer, {})
        streams._connections[follower] = None
        await streams.publish("out", data)
        assert writer.frames == ([] if already_full else [wire])
        assert writer.transport.aborted

    asyncio.run(check())


@pytest.mark.parametrize("offset", [0, 3])
@pytest.mark.parametrize("buffered", [0, _HIGH])
def test_named_publish_only_notifies_follower(tmp_path, monkeypatch, _socket_path, offset, buffered):
    from kkrunner.backends.implementations.supervised import streams as module

    def unexpected(*args, **kwargs):
        pytest.fail("Named publication must not encode a live frame")

    monkeypatch.setattr(module, "encode_frame", unexpected)

    async def check():
        path = tmp_path / "out"
        streams = _streams(path, None)
        await streams.start(_socket_path())
        try:
            await streams.publish("out", b"old")
            writer = _FakeFollowerWriter(buffered=buffered)
            follower = _Connection(writer, {"out": offset})
            streams._connections[follower] = None
            try:
                await streams.publish("out", b"new")
                assert path.read_bytes() == b"oldnew"
                assert writer.frames == []
                assert follower.offsets["out"] == offset
                assert follower.wake.is_set()
                assert not writer.transport.aborted
            finally:
                del streams._connections[follower]
        finally:
            await streams.finish()

    asyncio.run(check())


@pytest.mark.parametrize("disconnect", [False, True])
def test_attached_live_only_backpressure(tmp_path, disconnect, _socket_path):
    import socket
    from kkrunner.backends.implementations.supervised.streams import receive

    async def run():
        streams = _streams()
        await streams.start(_socket_path())
        client, supervisor = socket.socketpair()
        supervisor.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        await streams.attach_initial(supervisor, owner=True)
        reader, writer = await asyncio.open_unix_connection(sock=client)
        payload = b"x" * 65536

        async def produce():
            for _ in range(64):
                await streams.publish("out", payload)
            if disconnect:
                # The producer is still running when the owner disconnects.
                # Pipe drainage can resume before the connection handler
                # observes EOF; do not publish process exit before that decision.
                await streams.stop_requested
                await streams.finish({"state": "cancelled", "return_code": 130})
            else:
                await streams.finish({"state": "finished", "return_code": 0})

        producer = asyncio.create_task(produce())
        try:
            await asyncio.sleep(.1)
            assert not producer.done()
            if disconnect:
                writer.close()
                await writer.wait_closed()
                await asyncio.wait_for(producer, 5)
                assert streams.stop_requested.done()
            else:
                size = 0
                async for kind, offset, data in receive(reader):
                    if kind == "terminal":
                        assert data["return_code"] == 0
                    else:
                        assert offset == size
                        size += len(data)
                assert size == 64 * len(payload)
                await asyncio.wait_for(producer, 5)
        finally:
            writer.close()
            await writer.wait_closed()

    asyncio.run(run())


def test_supervisor_streams_never_remove_caller_owned_directory(_socket_path):
    async def check():
        path = Path(_socket_path())
        sibling = path.with_name("unrelated")
        sibling.write_text("keep")
        streams = _streams()
        await streams.start(str(path))
        await streams.finish({"state": "finished", "return_code": 0})
        assert not path.exists()
        assert sibling.read_text() == "keep"

    asyncio.run(check())


def test_finish_closes_other_spool_when_first_close_fails(tmp_path, monkeypatch, _socket_path, opened_spools):
    async def check():
        streams = _streams(tmp_path / "out", tmp_path / "err")
        await streams.start(_socket_path())
        first, second = opened_spools
        close = first.close

        def fail_close():
            close()
            raise OSError("close failed")

        try:
            with monkeypatch.context() as patch:
                patch.setattr(first, "close", fail_close)
                with pytest.raises(OSError, match="close failed"):
                    await streams.finish()
            assert first.closed and second.closed
        finally:
            first.close()
            second.close()

    asyncio.run(check())


@pytest.mark.parametrize("failure", ["open", "bind", "chmod"])
def test_finish_retires_partial_startup(tmp_path, monkeypatch, _socket_path, opened_spools, failure):
    from kkrunner.backends.implementations.supervised import streams as module

    out, err = tmp_path / "out", tmp_path / "err"
    if failure == "open":
        err.mkdir()
        expected = IsADirectoryError
    elif failure == "bind":
        async def fail_bind(*args, **kwargs):
            raise OSError("cannot bind supervisor socket")

        monkeypatch.setattr(asyncio, "start_unix_server", fail_bind)
        expected = OSError
    else:
        def fail_chmod(path, mode):
            raise OSError("socket permissions unavailable")

        monkeypatch.setattr(module.os, "chmod", fail_chmod)
        err = None
        expected = OSError

    async def check():
        streams = _streams(out, err)
        try:
            with pytest.raises(expected) as raised:
                await streams.start(_socket_path())
            if failure == "bind":
                assert str(raised.value) == "cannot bind supervisor socket"
            elif failure == "chmod":
                assert str(raised.value) == "socket permissions unavailable"
        finally:
            await streams.finish()
        assert len(opened_spools) == (2 if failure == "bind" else 1)
        assert all(spool.closed for spool in opened_spools)
        if failure == "chmod":
            assert not streams._server.is_serving()
        assert Path(streams.socket_path).parent.is_dir()
        assert not Path(streams.socket_path).exists()

    asyncio.run(check())


def test_live_only_numeric_offset_cannot_silently_skip_previous_bytes(_socket_path):
    async def run():
        streams = _streams()
        await streams.start(_socket_path())
        try:
            await streams.publish("out", b"already gone")
            with pytest.raises((asyncio.IncompleteReadError, ConnectionError)):
                await follow_socket(streams.socket_path, {"out": 0, "err": 0}, None, None,
                                    paths=select_stream_paths({"out": None, "err": None}, include_unnamed=True))
        finally:
            await streams.finish()

    asyncio.run(run())


@pytest.mark.parametrize("initial", [False, True])
def test_follow_supports_async_output_sinks_on_both_connections(tmp_path, initial, _socket_path):
    import io
    import socket

    class AsyncSink(io.BytesIO):
        async def write(self, data):
            await asyncio.sleep(0)
            return super().write(data)

    async def exercise():
        streams = _streams(tmp_path / "stdout", tmp_path / "stderr")
        await streams.start(_socket_path())
        connection = None
        try:
            if initial:
                connection, supervisor = socket.socketpair()
                await streams.attach_initial(supervisor, owner=False)
            await streams.publish("out", b"first")
            await streams.publish("err", b"warning")
            offsets = {"out": 0, "err": 0}
            out, err = AsyncSink(), AsyncSink()
            follower = asyncio.create_task(follow_socket(
                None if initial else streams.socket_path, offsets,
                out, err, paths=select_stream_paths({"out": tmp_path / "stdout", "err": tmp_path / "stderr"}, include_unnamed=True), connection=connection,
            ))
            await asyncio.wait_for(_wait_registered(streams), 2)
            await asyncio.wait_for(streams.finish({"state": "finished", "return_code": 0}), 5)
            terminal = await asyncio.wait_for(follower, 5)
            assert terminal["return_code"] == 0
            assert out.getvalue() == b"first"
            assert err.getvalue() == b"warning"
            assert offsets == {"out": 5, "err": 7}
        finally:
            if connection is not None:
                connection.close()
            await streams.finish()

    asyncio.run(exercise())


@pytest.mark.parametrize("payload", [b"", b"bad"])
def test_invalid_follow_header_does_not_trigger_historical_recovery(tmp_path, monkeypatch, payload):
    from kkrunner.backends.implementations.supervised import backend


    async def check():
        path = str(tmp_path / "socket")
        monkeypatch.setattr(backend, "decode_handle", lambda *args, **kwargs: {"socket_path": path})

        def unexpected_status(handle):
            pytest.fail("A malformed protocol frame is not a lost connection")

        monkeypatch.setattr(backend, "_status", unexpected_status)

        async def send(reader, writer):
            try:
                await reader.readline()
                writer.write(STREAM_MAGIC + _HEADER.pack(b"X", 0, 3) + payload)
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        async with await asyncio.start_unix_server(send, path):
            with pytest.raises(ValueError, match="unknown channel code"):
                await asyncio.wait_for(backend.SupervisedBackend.follow(
                    "unused", io.BytesIO(), io.BytesIO(),
                ), 2)

    asyncio.run(check())


@pytest.mark.parametrize("controlled, named, offset, allowed", [
    (True, False, 5, True),
    (True, False, 1, False),
    (True, True, 5, False),
    (False, False, 5, False),
    (False, True, 5, False),
])
def test_follow_socket_allows_only_controlled_forward_live_cursor_gaps(
    _socket_path, controlled, named, offset, allowed,
):
    from kkrunner.backends.implementations.supervised.streams import SupervisorConnectionError

    async def check():
        path = _socket_path()
        offsets = {"out": 3}
        out = io.BytesIO()

        async def send(reader, writer):
            try:
                await reader.readline()
                writer.write(STREAM_MAGIC + encode_frame("out", b"data", offset=offset))
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        async with await asyncio.start_unix_server(send, path):
            following = follow_socket(
                path, offsets, out, None, paths={"out": "saved" if named else None},
                control=asyncio.StreamReader() if controlled else None,
            )
            if allowed:
                with pytest.raises(SupervisorConnectionError):
                    await asyncio.wait_for(following, 2)
                assert offsets["out"] == offset + 4
                assert out.getvalue() == b"data"
            else:
                with pytest.raises(ValueError, match="offset mismatch"):
                    await asyncio.wait_for(following, 2)
                assert offsets["out"] == 3
                assert out.getvalue() == b""

    asyncio.run(check())


@pytest.mark.parametrize("failure", ["write", "flush", "short", "offset", None])
def test_follow_socket_commits_cursor_after_delivery(tmp_path, failure):
    from kkrunner.backends.implementations.supervised.streams import SupervisorConnectionError

    offsets = {"out": 3}

    class Sink:
        async def write(self, data):
            assert offsets["out"] == 3
            if failure == "write":
                raise OSError("write failed")
            await asyncio.sleep(0)
            assert offsets["out"] == 3
            if failure == "short":
                return len(data) - 1

        def flush(self):
            assert offsets["out"] == 3
            if failure == "flush":
                raise OSError("flush failed")

    async def check():
        path = str(tmp_path / "socket")

        async def send(reader, writer):
            try:
                await reader.readline()
                writer.write(STREAM_MAGIC + encode_frame("out", b"data", offset=4 if failure == "offset" else 3))
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        async with await asyncio.start_unix_server(send, path):
            following = follow_socket(path, offsets, Sink(), None, paths={"out": "saved"})
            if failure == "offset":
                with pytest.raises(ValueError, match="offset mismatch"):
                    await asyncio.wait_for(following, 2)
            elif failure is not None:
                message = "Incomplete process output write" if failure == "short" else f"{failure} failed"
                with pytest.raises(OSError, match=message) as error:
                    await asyncio.wait_for(following, 2)
                assert not isinstance(error.value, SupervisorConnectionError)
            else:
                # The frame was delivered, even though no terminal frame arrived.
                with pytest.raises(SupervisorConnectionError):
                    await asyncio.wait_for(following, 2)
            assert offsets == {"out": 3 if failure is not None else 7}

    asyncio.run(check())


@pytest.mark.parametrize("detached", [False, True])
def test_terminal_waiter_and_explicit_subscriber_are_independent(tmp_path, detached, _socket_path):
    import socket
    from kkrunner.backends.implementations.supervised.streams import receive

    async def check():
        streams = _streams(tmp_path / "out")
        await streams.start(_socket_path())
        connection, supervisor = socket.socketpair()
        await streams.attach_initial(supervisor, owner=not detached, output=False)
        owner_reader, owner_writer = await asyncio.open_unix_connection(sock=connection)
        try:
            await streams.publish("out", b"before")
            subscriber_reader, subscriber_writer = await asyncio.open_unix_connection(streams.socket_path)
            try:
                subscriber_writer.write(b'{"command":"observe","output":true,"offsets":{"out":0,"err":null}}\n')
                await subscriber_writer.drain()
                subscriber = receive(subscriber_reader)
                assert await asyncio.wait_for(subscriber.__anext__(), 2) == ("out", 0, b"before")
                subscriber_writer.close()
                await subscriber_writer.wait_closed()
                await subscriber.aclose()
            finally:
                subscriber_writer.close()
            await streams.publish("out", b"after")
            assert not streams.stop_requested.done()
            await asyncio.wait_for(streams.finish({"state": "finished", "return_code": 0}), 2)
            async def collect():
                return [kind async for kind, _, _ in receive(owner_reader)]
            assert await asyncio.wait_for(collect(), 2) == ["terminal"]
        finally:
            owner_writer.close()
            await owner_writer.wait_closed()
            await streams.finish()
        assert (tmp_path / "out").read_bytes() == b"beforeafter"

    asyncio.run(check())


@pytest.mark.parametrize("detached,named,failure", [
    (False, True, False), (True, True, False),
    (False, True, True), (False, False, True),
])
def test_supervisor_can_unsubscribe_without_closing_owner_connection(tmp_path, detached, named, failure, _socket_path):
    import socket
    from kkrunner.client.backend_execution import output_receiver
    from kkrunner.client.output import OutputObservers
    from kkrunner.targets import LocalTarget
    from kkrunner.targets.contracts import Operation

    async def exercise():
        path = tmp_path / "out" if named else None
        streams = _streams(path)
        await streams.start(_socket_path())
        client, supervisor = socket.socketpair()
        await streams.attach_initial(supervisor, owner=not detached, output=failure)
        follower, = _registered(streams)
        received = asyncio.Event()
        chunks = []
        offsets = dict(stdout_offset=0, stderr_offset=0)
        subscription = OutputObservers()
        listener = lambda *_: None

        def receive(data, kind):
            received.set()
            if failure:
                raise OSError("receiver failed")
            chunks.append((kind, data))

        async def observe(connection, *, stdout, stderr, output, control):
            return await follow_socket(
                None, {"out": 0, "err": 0}, stdout, stderr, paths=streams.channels,
                connection=connection, control=control, output=output,
            )

        call = await LocalTarget().open_call(
            Operation.standalone(observe), client, output_receiver(receive, offsets),
            submitting=False, observe_only=True, output=failure,
        )
        waiter = asyncio.create_task(call.wait(None if failure else subscription))
        try:
            await streams.publish("out", b"before")
            if not failure:
                subscription.add(listener)
            await asyncio.wait_for(received.wait(), 2)
            if not failure:
                subscription.remove(listener)

            async def unsubscribed():
                while follower.enabled:
                    await asyncio.sleep(0)

            await asyncio.wait_for(unsubscribed(), 2)
            assert not streams.stop_requested.done()
            await streams.publish("out", b"after")
            facts = {"state": "finished", "return_code": 0, "output_drained": False}
            if failure:
                facts["output_error"] = "receiver failed"
            await asyncio.wait_for(streams.finish({"state": "finished", "return_code": 0}), 2)
            assert await asyncio.wait_for(waiter, 2) == facts
            assert not streams.stop_requested.done()
            assert chunks == ([] if failure else [("out", b"before")])
            assert offsets == dict(stdout_offset=0 if failure else 6, stderr_offset=0)
            if named:
                assert path.read_bytes() == b"beforeafter"
        finally:
            client.close()
            await call.close()
            if not waiter.done():
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)
            await streams.finish()

    asyncio.run(exercise())

@pytest.mark.parametrize("same_directory", [True, False])
def test_supervisor_syncs_named_streams_before_their_distinct_parent_directories(
    tmp_path, monkeypatch, same_directory, _socket_path, opened_spools,
):
    import os
    from kkrunner.backends.implementations.supervised import streams as module

    async def run():
        output = tmp_path / "out"
        error = (tmp_path if same_directory else tmp_path / "nested") / "err"
        error.parent.mkdir(exist_ok=True)
        streams = _streams(output, error)
        await streams.start(_socket_path())
        events = []
        try:
            await streams.publish("out", b"first")
            await streams.publish("err", b"warning")
            assert output.read_bytes() == b"first"
            assert error.read_bytes() == b"warning"
            with monkeypatch.context() as patch:
                patch.setattr(os, "fsync", lambda fd: events.append(("file", fd)))
                patch.setattr(module, "fsync_directory", lambda path: events.append(("directory", path)))
                streams.sync()
            assert events == [
                *(("file", spool.fileno()) for spool in opened_spools),
                ("directory", output.parent),
                *([] if same_directory else [("directory", error.parent)]),
            ]
        finally:
            await streams.finish()

    asyncio.run(run())

@pytest.mark.parametrize("controlled", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_retired_supervisor_replays_named_output_using_confirmed_facts(tmp_path, monkeypatch, controlled, missing):
    import io
    from kkrunner.backends.implementations.supervised import backend

    output = tmp_path / "out"
    if not missing:
        output.write_bytes(b"firstsecond")
    facts = {"state": "finished", "return_code": 0}
    calls = []

    def status(handle):
        calls.append(handle)
        return facts

    handle = {"socket_path": str(tmp_path / "retired.sock")}
    monkeypatch.setattr(backend, "decode_handle", lambda *args, **kwargs: handle)
    monkeypatch.setattr(backend, "_status", status)

    async def check():
        sink = io.BytesIO()
        reply = await asyncio.wait_for(backend.SupervisedBackend.follow(
            "unused", sink, io.BytesIO(), stdout_path=str(output),
            stdout_offset=5, stderr_offset=None,
            control=asyncio.StreamReader() if controlled else None,
        ), 2)
        if missing:
            assert sink.getvalue() == b""
            error = reply["output_error"]
            assert str(output) in error
            expected = dict(facts, output_error=error)
            if controlled:
                expected["output_drained"] = False
            assert reply == expected
        else:
            assert sink.getvalue() == b"second"
            assert reply == (dict(facts, output_drained=True) if controlled else facts)
        assert calls == [handle]
        assert facts == {"state": "finished", "return_code": 0}

    asyncio.run(check())


@pytest.mark.parametrize("finished, scenario", [
    (False, "named"), (False, "partial"),
    (True, "named"), (True, "partial"),
    (True, "mixed"), (True, "no_greeting"), (True, "greeting_only"),
])
def test_supervisor_disconnect_recovers_only_available_output(tmp_path, monkeypatch, finished, scenario):
    from kkrunner.backends.implementations.supervised import backend
    from kkrunner.backends.implementations.supervised.streams import SupervisorConnectionError

    output = tmp_path / "out"
    named = scenario in ("named", "partial", "mixed")
    if named:
        output.write_bytes(b"saved" if scenario == "mixed" else b"firstsecond")
    facts = {"state": "finished" if finished else "running", "return_code": 0 if finished else None}
    monkeypatch.setattr(backend, "_status", lambda handle: facts)
    wire = {
        "named": STREAM_MAGIC + encode_frame("out", b"first", offset=0),
        "partial": STREAM_MAGIC + encode_frame("out", b"first", offset=0)
                   + encode_frame("out", b"second", offset=5)[:-2],
        "mixed": STREAM_MAGIC + encode_frame("err", b"live", offset=10),
        "no_greeting": b"",
        "greeting_only": STREAM_MAGIC,
    }[scenario]

    async def check():
        path = str(tmp_path / "socket")
        monkeypatch.setattr(backend, "decode_handle", lambda *args, **kwargs: {"socket_path": path})

        async def interrupted(reader, writer):
            try:
                await reader.readline()
                writer.write(wire)
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        stdout, stderr = io.BytesIO(), io.BytesIO()
        async with await asyncio.start_unix_server(interrupted, path):
            observation = backend.SupervisedBackend.follow(
                "unused", stdout, stderr, stdout_path=str(output) if named else None,
                stdout_offset=0, stderr_offset=None,
            )
            if not named:
                assert await asyncio.wait_for(observation, 2) == dict(
                    facts, output_error="Live-only output cannot be recovered after observation was lost",
                )
            elif not finished:
                with pytest.raises(SupervisorConnectionError):
                    await asyncio.wait_for(observation, 2)
                assert stdout.getvalue() == b"first"
            else:
                assert await asyncio.wait_for(observation, 2) == facts
                assert stdout.getvalue() == (b"saved" if scenario == "mixed" else b"firstsecond")
            assert stderr.getvalue() == (b"live" if scenario == "mixed" else b"")

    asyncio.run(check())


@pytest.mark.parametrize("initial", [False, True])
def test_supervisor_finish_aborts_pending_connections_and_drains_followers(tmp_path, initial, _socket_path):
    import socket

    async def run():
        streams = _streams(tmp_path / "out", tmp_path / "err")
        await streams.start(_socket_path())
        pending_reader, pending_writer = await asyncio.open_unix_connection(streams.socket_path)
        if initial:
            client, supervisor = socket.socketpair()
            await streams.attach_initial(supervisor, owner=False)
            reader, writer = await asyncio.open_unix_connection(sock=client)
        else:
            reader, writer = await asyncio.open_unix_connection(streams.socket_path)
        try:
            if not initial:
                writer.write(b'{"command":"observe","output":true,"offsets":{"out":0,"err":0}}\n')
                await writer.drain()
            assert await asyncio.wait_for(reader.readexactly(8), 2) == STREAM_MAGIC

            async def wait_for_pending():
                while len(streams._connections) < 2:
                    await asyncio.sleep(0)

            await asyncio.wait_for(wait_for_pending(), 2)
            assert len(streams._connections) == 2
            assert len(_registered(streams)) == 1
            pending = next(c for c in streams._connections if c.offsets is None)
            await streams.publish("out", b"result")
            assert pending.offsets is None
            assert not pending.wake.is_set()

            import json

            async def drain():
                code, offset, length = _HEADER.unpack(await reader.readexactly(_HEADER.size))
                assert (code, offset, await reader.readexactly(length)) == (b"O", 0, b"result")
                code, offset, length = _HEADER.unpack(await reader.readexactly(_HEADER.size))
                assert code == b"T"
                assert json.loads(await reader.readexactly(length))["return_code"] == 0

            await asyncio.wait_for(asyncio.gather(
                streams.finish({"state": "finished", "return_code": 0}), drain(),
            ), 2)
            assert await asyncio.wait_for(pending_reader.read(), 2) == b""
            assert not _registered(streams)
            assert not streams._connections
        finally:
            writer.close()
            pending_writer.close()
            await asyncio.gather(writer.wait_closed(), pending_writer.wait_closed(), return_exceptions=True)

    asyncio.run(run())


def test_pending_connection_cannot_cancel_after_server_retirement(tmp_path, monkeypatch, _socket_path):
    async def run():
        streams = _streams(tmp_path / "out", None)
        reading = asyncio.Event()
        release = asyncio.Event()
        original = streams._connect

        async def connect(reader, connection):
            readline = reader.readline

            async def observed_read():
                raw = await readline()
                reading.set()
                await release.wait()
                return raw

            reader.readline = observed_read
            await original(reader, connection)

        monkeypatch.setattr(streams, "_connect", connect)
        await streams.start(_socket_path())
        reader, writer = await asyncio.open_unix_connection(streams.socket_path)
        finishing = None
        try:
            writer.write(b'{"command":"cancel"}\n')
            await writer.drain()
            await asyncio.wait_for(reading.wait(), 2)
            finishing = asyncio.create_task(streams.finish())
            # finish() retires the endpoint before its first suspension.
            await asyncio.sleep(0)
            assert not streams._server.is_serving()
            release.set()
            await asyncio.wait_for(finishing, 2)
            assert await asyncio.wait_for(reader.read(), 2) == b""
            assert not streams.stop_requested.done()
        finally:
            release.set()
            writer.close()
            await writer.wait_closed()
            if finishing is None:
                await streams.finish()
            else:
                await asyncio.gather(finishing, return_exceptions=True)

    asyncio.run(run())


def test_initial_named_output_is_read_from_original_spool(tmp_path, _socket_path):
    import socket

    from kkrunner.backends.implementations.supervised.streams import receive

    async def check():
        output = tmp_path / "out"
        original = tmp_path / "original"
        streams = _streams(output, None)
        await streams.start(_socket_path())
        client, supervisor = socket.socketpair()
        await streams.attach_initial(supervisor, owner=False)
        reader, writer = await asyncio.open_unix_connection(sock=client)
        try:
            await streams.publish("out", b"first")
            frames = receive(reader)
            assert await asyncio.wait_for(frames.__anext__(), 2) == ("out", 0, b"first")
            # An already-open producer and observer retain their original file.
            output.rename(original)
            output.write_bytes(b"replacement")
            await streams.publish("out", b"second")
            await asyncio.wait_for(streams.finish({"state": "finished", "return_code": 0}), 2)
            assert await asyncio.wait_for(frames.__anext__(), 2) == ("out", 5, b"second")
            assert await asyncio.wait_for(frames.__anext__(), 2) == (
                "terminal", 0, {"state": "finished", "return_code": 0, "output_drained": True},
            )
            await frames.aclose()
            assert original.read_bytes() == b"firstsecond"
            assert output.read_bytes() == b"replacement"
        finally:
            writer.close()
            await writer.wait_closed()
            await streams.finish()

    asyncio.run(check())


def test_attached_backpressure_waits_after_distributing_to_other_followers():
    async def check():
        streams = _streams(None, None)
        other = _FakeFollowerWriter()

        class Owner(_FakeFollowerWriter):
            async def drain(self):
                assert other.frames == [encode_frame("out", b"chunk", offset=0)]

        owner = Owner(buffered=_HIGH)
        owner_follower = _Connection(owner, {}, owner=True)
        other_follower = _Connection(other, {})
        # Force owner-first traversal in this isolated publication test.
        streams._connections = dict.fromkeys((owner_follower, other_follower))
        await streams.publish("out", b"chunk")
        assert owner.frames == other.frames
        assert not other.transport.aborted

    asyncio.run(check())


@pytest.mark.parametrize("offset", [-1, True, 1.5, "0"])
def test_supervisor_follow_rejects_invalid_cursor_before_connecting(monkeypatch, offset):
    import io
    from kkrunner.backends.implementations.supervised import backend

    monkeypatch.setattr(backend, "decode_handle", lambda *args, **kwargs: {"socket_path": "unused"})

    async def unexpected(*args, **kwargs):
        pytest.fail("An invalid cursor must not reach the supervisor")

    monkeypatch.setattr(backend, "follow_socket", unexpected)
    with pytest.raises(ValueError, match="Invalid out output offset"):
        asyncio.run(backend.SupervisedBackend.follow(
            "unused", io.BytesIO(), io.BytesIO(), stdout_offset=offset,
        ))

    # The same validation applies to untrusted requests reaching the server.
    async def check():
        with pytest.raises(ValueError, match="Invalid out output offset"):
            _streams()._register_follower(_Connection(None), {"out": offset, "err": None}, output=True)

    asyncio.run(check())


def test_supervisor_stop_request_is_directly_waitable_and_idempotent():
    async def check():
        streams = _streams()
        signal = streams.stop_requested
        assert not signal.done()
        streams.request_stop()
        streams.request_stop()
        done, pending = await asyncio.wait([signal], timeout=0)
        assert done == {signal}
        assert not pending
        assert signal.result() is True

    asyncio.run(check())


@pytest.mark.parametrize("detached", [False, True])
def test_failed_live_only_follower_write_does_not_interrupt_other_followers(detached):
    async def check():
        streams = _streams()

        class Broken(_FakeFollowerWriter):
            def write(self, data):
                raise BrokenPipeError("observer disconnected")

        broken = Broken()
        healthy = _FakeFollowerWriter()
        failed = _Connection(broken, {})
        good = _Connection(healthy, {}, owner=not detached)
        streams._connections = dict.fromkeys((failed, good))
        await streams.publish("out", b"chunk")
        assert broken.transport.aborted
        assert healthy.frames == [encode_frame("out", b"chunk", offset=0)]
        assert not streams.stop_requested.done()

    asyncio.run(check())


@pytest.mark.parametrize("payload", [b"null", b"{}", b'{"state":"invalid"}', b"{invalid"])
def test_supervisor_rejects_invalid_terminal_facts_as_protocol_error(payload):
    from kkrunner.backends.implementations.supervised.streams import receive

    async def check():
        reader = asyncio.StreamReader()
        reader.feed_data(STREAM_MAGIC + _HEADER.pack(b"T", 0, len(payload)) + payload)
        reader.feed_eof()
        with pytest.raises(ValueError, match="terminal frame|status frame JSON"):
            await receive(reader).__anext__()

    asyncio.run(check())


@pytest.mark.parametrize("reason", ["control_eof", "control_error", "terminal"])
def test_follow_socket_uses_relay_outcome_for_disconnect(_socket_path, reason):
    from kkrunner.backends.implementations.supervised.streams import SupervisorConnectionError

    async def check():
        path = _socket_path()
        control_entered = asyncio.Event()
        peer_closed = asyncio.Event()

        class Control:
            async def readline(self):
                control_entered.set()
                if reason == "control_error":
                    raise OSError("control reader failed")
                if reason == "control_eof":
                    return b""
                await asyncio.Future()

        async def send(reader, writer):
            try:
                assert await reader.readline()
                if reason == "terminal":
                    await control_entered.wait()
                    writer.write(STREAM_MAGIC + encode_frame(
                        "terminal", {"state": "finished", "return_code": 0},
                    ))
                    await writer.drain()
                await reader.read()
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                finally:
                    peer_closed.set()

        async with await asyncio.start_unix_server(send, path):
            following = follow_socket(
                path, {"out": 0}, io.BytesIO(), None,
                paths={"out": "saved"}, control=Control(),
            )
            if reason == "control_error":
                with pytest.raises(SupervisorConnectionError):
                    await asyncio.wait_for(following, 2)
            else:
                facts = await asyncio.wait_for(following, 2)
                assert facts["state"] == ("unknown" if reason == "control_eof" else "finished")
            assert control_entered.is_set()
            await asyncio.wait_for(peer_closed.wait(), 2)

    asyncio.run(check())


@pytest.mark.parametrize("cleanup_error", [OSError, asyncio.CancelledError])
@pytest.mark.parametrize("terminal", [True, False])
def test_supervisor_follow_cleanup_preserves_received_facts(_socket_path, monkeypatch, cleanup_error, terminal):
    from kkrunner.backends.implementations.supervised.streams import SupervisorConnectionError

    async def check():
        path = _socket_path()
        closed = asyncio.Event()
        open_connection = asyncio.open_unix_connection

        async def open_with_failing_cleanup(*args, **kwargs):
            reader, writer = await open_connection(*args, **kwargs)
            wait_closed = writer.wait_closed

            async def fail_cleanup():
                await wait_closed()
                raise cleanup_error("cleanup interrupted")

            monkeypatch.setattr(writer, "wait_closed", fail_cleanup)
            return reader, writer

        async def send(reader, writer):
            try:
                await reader.readline()
                writer.write(STREAM_MAGIC)
                if terminal:
                    writer.write(encode_frame("terminal", {"state": "finished", "return_code": 0}))
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()
                closed.set()

        async with await asyncio.start_unix_server(send, path):
            monkeypatch.setattr(asyncio, "open_unix_connection", open_with_failing_cleanup)
            observation = follow_socket(path, {"out": 0}, io.BytesIO(), None, paths={"out": "saved"})
            if terminal:
                assert await asyncio.wait_for(observation, 2) == {"state": "finished", "return_code": 0}
            else:
                expected = asyncio.CancelledError if cleanup_error is asyncio.CancelledError else SupervisorConnectionError
                with pytest.raises(expected):
                    await asyncio.wait_for(observation, 2)
            await asyncio.wait_for(closed.wait(), 2)

    asyncio.run(check())


@pytest.mark.parametrize("offset", [None, 0, 1])
def test_retired_supervisor_launch_failure_preserves_native_receipt(tmp_path, monkeypatch, offset):
    from kkrunner.backends.implementations.supervised import backend

    facts = {"state": "failed", "return_code": 127, "failure_phase": "launch",
             "error": "Executable not found"}
    handle = {"socket_path": str(tmp_path / "retired")}
    monkeypatch.setattr(backend, "decode_handle", lambda *args, **kwargs: handle)
    queried = []

    def status(value):
        queried.append(value)
        return facts

    monkeypatch.setattr(backend, "_status", status)
    # A previous calculation's file must never be replayed after launch failure.
    path = tmp_path / "out"
    path.write_bytes(b"old output")

    async def exercise():
        sink = io.BytesIO()
        reply = await backend.SupervisedBackend.follow(
            "saved", sink, io.BytesIO(), stdout_path=path,
            stdout_offset=offset, stderr_offset=None,
        )
        expected = dict(facts)
        if offset == 1:
            expected["output_error"] = "Offset is beyond the spool of a calculation that never started"
        assert reply == expected
        assert sink.getvalue() == b""
        assert queried == [handle]
        assert "output_error" not in facts

    asyncio.run(exercise())
