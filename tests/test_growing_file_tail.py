"""Tests for the shared growing-file observation contract."""

from tests._helpers import async_test
from tests._helpers import emit_to

import asyncio
import io
import os
from contextlib import nullcontext

import pytest

from kkrunner.support.growing_file_tail import (
    close_output_sources, controlled_named_files, follow_growing_files, output_notifications,
    output_sizes, read_output_chunks, wait_for_output_change,
)


@pytest.fixture
def sources():
    opened = {}
    try:
        yield opened
    finally:
        close_output_sources(opened)


@pytest.fixture(params=[False, True], ids=["polling", "notifications"])
def notification_mode(request, monkeypatch):
    if not request.param:
        monkeypatch.setattr("kkrunner.support.growing_file_tail.output_notifications",
                            lambda paths: nullcontext())


async def _read_files(paths, emit, completion, *, offsets=None, poll_interval=1.0, stop=None):
    sources = {}
    try:
        return await follow_growing_files(
            paths, emit, completion, offsets=dict.fromkeys(paths, 0) if offsets is None else offsets,
            sources=sources, poll_interval=poll_interval, stop=stop,
        )
    finally:
        close_output_sources(sources)


@pytest.mark.parametrize("initial", ["existing", "empty", "missing", "missing_parent", "live_only", "frozen_eof", "append_during_stat", "portable", "borrowed"])
@async_test
async def test_growing_reader_continues_from_committed_cursor(tmp_path, sources, monkeypatch, initial):
    if initial == "portable":
        monkeypatch.delattr(os, "pread", raising=False)
        initial = "existing"
    path = tmp_path / "not-created/out" if initial == "missing_parent" else tmp_path / "out"
    if initial == "empty":
        path.touch()
    elif initial not in ("missing", "missing_parent"):
        path.write_bytes(b"first")
    paths = {"out": path}
    borrowed = initial == "borrowed"
    if borrowed:
        if not hasattr(os, "pread"):
            pytest.skip("pread is required for independent descriptor cursors")
        sources["out"] = path.open("a+b", buffering=0)
        sources["out"].seek(5)
        initial = "existing"
    if initial in ("missing", "empty"):
        limits = output_sizes(paths, sources)
        for offset in (None, 0, 1):
            cursor = {"out": offset}
            if offset == 1:
                with pytest.raises(ValueError, match="Offset is beyond the spool"):
                    list(read_output_chunks(paths, cursor, sources, max_sizes=limits))
            else:
                assert list(read_output_chunks(paths, cursor, sources, max_sizes=limits)) == []
                assert cursor == {"out": 0}
    offsets = {"out": None if initial in ("live_only", "frozen_eof") else 0}
    with output_notifications(paths) as changed:
        if initial == "append_during_stat":
            original_stat = os.fstat

            def observe(fd):
                info = original_stat(fd)
                if fd == sources["out"].fileno() and info.st_size == 5:
                    with path.open("ab") as stream:
                        stream.write(b"second")
                return info

            with monkeypatch.context() as patch:
                patch.setattr(os, "fstat", observe)
                assert list(read_output_chunks(paths, offsets, sources)) == [("out", 0, b"first")]
        elif initial == "frozen_eof":
            limits = output_sizes(paths, sources)
            with path.open("ab") as stream:
                stream.write(b"second")
            assert list(read_output_chunks(paths, offsets, sources, max_sizes=limits)) == []
            assert offsets == {"out": 5}
        else:
            assert list(read_output_chunks(paths, offsets, sources)) == (
                [("out", 0, b"first")] if initial == "existing" else [])
            assert offsets == {"out": 0 if initial in ("empty", "missing", "missing_parent") else 5}
            assert list(read_output_chunks(paths, offsets, sources)) == []
            path.parent.mkdir(exist_ok=True)
            with path.open("ab") as stream:
                stream.write(b"second")
            await wait_for_output_change(.01, changed=changed)
        start = offsets["out"]
        for offset, chunk in zip(range(start, start + 6, 2), (b"se", b"co", b"nd")):
            assert list(read_output_chunks(paths, offsets, sources, chunk_size=2)) == [("out", offset, chunk)]
        assert offsets == {"out": start + 6}
        assert list(read_output_chunks(paths, offsets, sources)) == []
        if borrowed:
            assert sources["out"].tell() == 5


def _completed(value):
    future = asyncio.get_running_loop().create_future()
    future.set_result(value)
    return future


@pytest.mark.parametrize("scenario", ["delivery", "scheduler", "late_file", "remove", "truncate"])
@async_test
async def test_terminal_output_drain_uses_one_frozen_range(tmp_path, monkeypatch, scenario):
    path = tmp_path / "out"
    initial = b"A" * (65536 * (10 if scenario == "scheduler" else 3 if scenario in ("remove", "truncate") else 2))
    if scenario != "late_file":
        path.write_bytes(initial)
    snapshots, received = [], []
    finished = asyncio.get_running_loop().create_future()

    if scenario in ("remove", "truncate"):
        def snapshot(paths, sources, **options):
            sizes = output_sizes(paths, sources, **options)
            snapshots.append(sizes)
            if len(snapshots) == 1:
                if scenario == "remove":
                    path.unlink()
                else:
                    path.write_bytes(b"")
            return sizes
        monkeypatch.setattr("kkrunner.support.growing_file_tail.output_sizes", snapshot)

    async def mark_terminal():
        await asyncio.sleep(0)
        if scenario == "late_file":
            path.write_bytes(b"last bytes")
        finished.set_result("finished")

    def on_chunk(kind, data, *, offset):
        received.append(data)
        if scenario not in ("remove", "truncate"):
            with path.open("ab") as sink:
                sink.write(data if scenario == "scheduler" else b"more data")
        if scenario in ("delivery", "remove", "truncate") and not finished.done():
            finished.set_result("finished")

    completion = asyncio.create_task(mark_terminal()) if scenario in ("scheduler", "late_file") else None
    try:
        following = _read_files({"out": path}, on_chunk, finished, poll_interval=.01)
        if scenario == "truncate":
            with pytest.raises(ValueError, match="Frozen output range was truncated"):
                await asyncio.wait_for(following, 3)
            assert received == [initial[:65536]]
        else:
            assert await asyncio.wait_for(following, 3) is True
            if scenario == "delivery":
                assert b"".join(received) == initial + b"more data"
            elif scenario == "late_file":
                assert received == [b"last bytes"]
            elif scenario == "remove":
                assert b"".join(received) == initial
            else:
                assert 0 < len(received) < 100
        assert finished.result() == "finished"
        if snapshots:
            assert snapshots[0] == {"out": len(initial)}
        else:
            assert path.stat().st_size > len(b"".join(received))
    finally:
        if completion is not None:
            await completion


@pytest.mark.parametrize("scenario", ["append", "reuse-paused", "removed-paused"])
@async_test
async def test_subscription_retains_cursor_and_open_source(tmp_path, notification_mode, monkeypatch, scenario):
    """Subscription controls reading, not the identity or lifetime of its source."""

    path = tmp_path / "out"
    reuse = scenario != "append"
    initial = b"A" * (65536 * 3) if reuse else b"first"
    path.write_bytes(initial)
    control = asyncio.StreamReader()
    completed, delivered, release, stopped, restarted = (asyncio.Event() for _ in range(5))
    starts = []

    async def completion():
        await completed.wait()
        return {"state": "finished", "return_code": 0}

    async def reader(*args, **kwargs):
        starts.append(True)
        if len(starts) == 2:
            restarted.set()
        try:
            return await follow_growing_files(*args, **kwargs)
        finally:
            stopped.set()

    monkeypatch.setattr("kkrunner.support.growing_file_tail.follow_growing_files", reader)

    class Sink(io.BytesIO):
        async def write(self, data):
            count = super().write(data)
            delivered.set()
            if reuse:
                await release.wait()
            return count

    sink = Sink()
    task = asyncio.create_task(controlled_named_files(
        completion(), emit_to(sink, None), stdout_path=path, control=control,
        output=reuse, poll_interval=.02,
    ))
    try:
        if not reuse:
            await asyncio.sleep(.05)
            assert not starts
            control.feed_data(b"follow\n")
        await asyncio.wait_for(delivered.wait(), 2)
        control.feed_data(b"unfollow\n")
        release.set()
        await asyncio.wait_for(stopped.wait(), 2)
        if reuse:
            moved = tmp_path / "moved"
            path.rename(moved)
            if scenario == "reuse-paused":
                path.write_bytes(b"B" * (65536 * 4))
            with moved.open("ab") as stream:
                stream.write(b"remainder")
            expected = initial + b"remainder"
        else:
            assert sink.getvalue() == initial
            with path.open("ab") as file:
                file.write(b"second")
            await asyncio.sleep(.05)
            assert sink.getvalue() == initial
            expected = initial + b"second"
        delivered.clear()
        control.feed_data(b"follow\n")
        await asyncio.wait_for(restarted.wait(), 2)
        if not reuse:
            await asyncio.wait_for(delivered.wait(), 2)
        completed.set()
        release.set()
        assert await asyncio.wait_for(task, 2) == {
            "state": "finished", "return_code": 0, "output_drained": True,
        }
        assert len(starts) == 2
        assert sink.getvalue() == expected
        if scenario == "removed-paused":
            assert not path.exists()
        else:
            assert path.read_bytes() == (b"B" * (65536 * 4) if reuse else expected)
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("mode", ["uncontrolled", "controlled", "empty", "retry", "read_retry"])
@async_test
async def test_named_replay_preserves_native_facts_and_failed_delivery_cursor(tmp_path, monkeypatch, mode):
    path = tmp_path / "out"
    path.write_bytes(b"output")
    facts = {"state": "finished", "return_code": 0}
    controlled = mode != "uncontrolled"
    control = asyncio.StreamReader() if controlled else None
    retry = mode in ("retry", "read_retry")
    completion = asyncio.get_running_loop().create_future() if retry else _completed(facts)
    attempts = []
    if mode == "read_retry":
        def fail_once(*args, **kwargs):
            monkeypatch.setattr("kkrunner.support.growing_file_tail.read_output_chunks", read_output_chunks)
            control.feed_data(b"unfollow\nfollow\n")
            raise PermissionError("cannot read output")
        monkeypatch.setattr("kkrunner.support.growing_file_tail.read_output_chunks", fail_once)

    class Sink(io.BytesIO):
        async def write(self, data):
            attempts.append(data)
            if len(attempts) == 1 and mode != "read_retry":
                if mode == "retry":
                    control.feed_data(b"unfollow\nfollow\n")
                raise OSError() if mode == "empty" else OSError("receiver unavailable")
            assert retry
            result = super().write(data)
            if not completion.done():
                if mode == "read_retry":
                    with path.open("ab") as stream:
                        stream.write(b"last")
                completion.set_result(facts)
            return result

    sink = Sink()
    reply = await asyncio.wait_for(controlled_named_files(
        completion, emit_to(sink, None), stdout_path=path, control=control,
    ), 2)
    expected = dict(facts, output_error={"empty": "OSError", "read_retry": "cannot read output"}.get(mode, "receiver unavailable"))
    if controlled:
        expected["output_drained"] = retry
    assert reply == expected
    assert facts == {"state": "finished", "return_code": 0}
    assert attempts == ([b"output", b"last"] if mode == "read_retry" else [b"output"] * (2 if mode == "retry" else 1))
    assert sink.getvalue() == (path.read_bytes() if retry else b"")


@pytest.mark.parametrize("invalid, offset, output, message", [
    ("control", 0, False, "requires a control channel"),
    ("command", 0, False, "Unknown observation control command"),
    *(("offset", offset, output, "Invalid out output offset")
      for offset, output in ((-1, False), (True, True), (1.5, False), ("0", True))),
])
@async_test
async def test_invalid_named_observation_does_not_start_or_leak_native_wait(tmp_path, invalid, offset, output, message):
    async def unexpected():
        pytest.fail("An invalid cursor must not start native observation")

    control = None if invalid == "control" else asyncio.StreamReader()
    native = asyncio.get_running_loop().create_future() if invalid == "command" else None
    if native is not None:
        control.feed_data(b"complete\n")
    with pytest.raises(ValueError, match=message):
        await asyncio.wait_for(controlled_named_files(
            False if invalid == "control" else native if native is not None else unexpected(),
            emit_to(io.BytesIO(), None), stdout_path=tmp_path / "output",
            stdout_offset=offset, output=output, control=control, poll_interval=.02,
        ), 2)
    if native is not None:
        assert native.cancelled()


def test_close_output_sources_retires_all_distinct_handles_after_error():
    from unittest.mock import Mock, call

    owner = Mock()
    first, second, last = owner.first, owner.second, owner.last
    first.close.side_effect = OSError("first close failed")
    second.close.side_effect = OSError("second close failed")
    opened = {"out": first, "err": second, "alias": first, "last": last}
    with pytest.raises(OSError, match="first close failed"):
        close_output_sources(opened)
    assert not opened
    close_output_sources(opened)
    assert owner.mock_calls == [call.first.close(), call.second.close(), call.last.close()]


@pytest.mark.parametrize("race", [False, True])
@async_test
async def test_unsubscribe_invalidates_concurrent_reader_drain_confirmation(tmp_path, monkeypatch, race):
    completion = asyncio.get_running_loop().create_future() if race else True
    entered = asyncio.Event()
    control = asyncio.StreamReader()
    path = tmp_path / "out"
    path.write_bytes(b"x" * (65536 * 8))
    received = bytearray()

    async def reader(*args, stop, **kwargs):
        entered.set()
        await stop
        completion.set_result({"state": "finished", "return_code": 0})
        return True

    async def emit(kind, data, *, offset):
        received.extend(data)
        control.feed_data(b"unfollow\n")
        await asyncio.sleep(0)

    if race:
        monkeypatch.setattr("kkrunner.support.growing_file_tail.follow_growing_files", reader)
    task = asyncio.create_task(controlled_named_files(
        completion, emit, stdout_path=path, control=control, output=True, poll_interval=.2,
    ))
    try:
        if race:
            await asyncio.wait_for(entered.wait(), 2)
            control.feed_data(b"unfollow\n")
        expected = {"output_drained": False}
        if race:
            expected.update(state="finished", return_code=0)
        assert await asyncio.wait_for(task, 2) == expected
        if not race:
            assert 0 < len(received) < path.stat().st_size
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("interruption, completion_kind", [
    *((interruption, completion) for interruption in ("disconnect", "cancel")
      for completion in ("pending", "native", "known")),
    ("read_error", "borrowed"), ("cancel", "borrowed"),
])
@async_test
async def test_observation_interruption_preserves_only_confirmed_completion(tmp_path, interruption, completion_kind):
    path = tmp_path / "stdout"
    borrowed = completion_kind == "borrowed"
    if interruption == "read_error":
        path.mkdir()
    elif not borrowed:
        path.write_bytes(b"output")
    entered, released = asyncio.Event(), asyncio.Event()
    control = asyncio.StreamReader()
    native = {} if completion_kind == "known" else {"state": "failed", "return_code": 7}

    async def pending_completion():
        entered.set()
        try:
            await asyncio.Future()
        finally:
            released.set()

    pending = completion_kind == "pending"
    completion = (pending_completion() if pending else True if completion_kind == "known"
                  else asyncio.get_running_loop().create_future())

    class Sink:
        async def write(self, data):
            entered.set()
            await asyncio.Future()

    if borrowed:
        task = asyncio.create_task(_read_files(
            {"out": path}, lambda *_, **kw: pytest.fail("No output expected"), completion, poll_interval=30))
        try:
            if interruption == "cancel":
                await asyncio.sleep(0)
                task.cancel()
            with pytest.raises(IsADirectoryError if interruption == "read_error" else asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
            assert not completion.done()
            completion.set_result("finished")
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        return
    task = asyncio.create_task(controlled_named_files(
        completion, emit_to(Sink(), None), stdout_path=str(path), control=control, output=not pending,
        cancel=lambda: pytest.fail("Observation loss must not request native cancellation"),
    ))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        if completion_kind == "native":
            completion.set_result(native)
        if interruption == "disconnect":
            control.feed_eof()
        else:
            task.cancel()
        if pending:
            with pytest.raises(ConnectionError if interruption == "disconnect" else asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
            assert released.is_set()
        else:
            facts = await asyncio.wait_for(task, 2)
            assert facts.pop("output_drained") is False
            assert facts.pop("output_error")
            assert facts == native
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
