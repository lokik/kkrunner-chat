"""Tests for the shared growing-file observation contract."""

import asyncio
import os
from contextlib import nullcontext
from threading import Event

import pytest

from kkrunner.support.growing_file_tail import (
    close_output_sources, follow_growing_files, output_notifications,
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


async def _follow_with_mock_scheduler(paths, on_chunk, wait, *, terminal=None, poll_interval=1.0):
    """Exercise file observation against an independent native scheduler wait."""
    async def complete():
        native_status = await asyncio.to_thread(wait)
        return await terminal(native_status) if terminal is not None else native_status

    finished = asyncio.create_task(complete())
    await _read_files(
        paths, on_chunk, finished, poll_interval=poll_interval,
    )
    return finished.result()


def test_append_and_eof(tmp_path, sources):
    async def check():
        path = tmp_path / "out"
        path.write_bytes(b"first")
        paths, offsets = {"out": path}, {"out": 0}
        with output_notifications(paths) as changed:
            assert list(read_output_chunks(paths, offsets, sources)) == [("out", b"first")]
            assert list(read_output_chunks(paths, offsets, sources)) == []
            path.open("ab").write(b"second")
            await wait_for_output_change(.01, changed=changed)
            assert list(read_output_chunks(paths, offsets, sources)) == [("out", b"second")]
            assert list(read_output_chunks(paths, offsets, sources)) == []

    asyncio.run(check())


def test_missing_then_created(tmp_path, sources):
    async def check():
        path = tmp_path / "new"
        paths, offsets = {"out": path}, {"out": 0}
        with output_notifications(paths) as changed:
            assert list(read_output_chunks(paths, offsets, sources)) == []
            path.write_bytes(b"ready")
            await wait_for_output_change(.01, changed=changed)
            assert list(read_output_chunks(paths, offsets, sources)) == [("out", b"ready")]

    asyncio.run(check())


def test_file_notification_is_reused_until_a_change_is_consumed(tmp_path):
    async def check():
        path = tmp_path / "out"
        with output_notifications({"out": path}) as changed:
            if changed is None:
                pytest.skip("File notifications unavailable")
            initial = changed()
            await wait_for_output_change(.01, changed=changed)
            assert changed() is initial
            assert not initial.done()
            for data in (b"first", b"second"):
                pending = changed()
                with path.open("ab") as stream:
                    stream.write(data)
                await asyncio.wait_for(wait_for_output_change(30, changed=changed), 2)
                assert pending.done() and not pending.cancelled()
                assert changed() is not pending

    asyncio.run(check())


def test_rename_keeps_offset(tmp_path, sources):
    temporary = tmp_path / "launching"
    final = tmp_path / "out"
    temporary.write_bytes(b"abc")
    paths, offsets = {"out": temporary}, {"out": 0}
    assert list(read_output_chunks(paths, offsets, sources)) == [("out", b"abc")]
    os.replace(temporary, final)
    with final.open("ab") as destination:
        destination.write(b"def")
    assert list(read_output_chunks(paths, offsets, sources)) == [("out", b"def")]


def test_live_only_starts_at_eof(tmp_path, sources):
    path = tmp_path / "out"
    path.write_bytes(b"previous")
    paths, offsets = {"out": path}, {"out": None}
    assert list(read_output_chunks(paths, offsets, sources)) == []
    with path.open("ab") as destination:
        destination.write(b"new")
    assert list(read_output_chunks(paths, offsets, sources)) == [("out", b"new")]


def test_bounded_chunks(tmp_path, sources):
    path = tmp_path / "out"
    path.write_bytes(b"123456")
    paths, offsets = {"out": path}, {"out": 0}
    for chunk in (b"12", b"34", b"56"):
        assert list(read_output_chunks(paths, offsets, sources, chunk_size=2)) == [("out", chunk)]
    assert list(read_output_chunks(paths, offsets, sources, chunk_size=2)) == []


@pytest.mark.parametrize("frozen", [False, True])
def test_read_batch_respects_observed_end_during_append(tmp_path, monkeypatch, sources, frozen):
    path = tmp_path / "out"
    path.write_bytes(b"first")
    paths, offsets = {"out": path}, {"out": 0}
    limits = output_sizes(paths, sources)
    original_stat = os.fstat

    def observe(fd):
        info = original_stat(fd)
        if fd == sources["out"].fileno() and info.st_size == 5:
            with path.open("ab") as stream:
                stream.write(b"second")
        return info

    with monkeypatch.context() as patch:
        patch.setattr(os, "fstat", observe)
        assert list(read_output_chunks(
            paths, offsets, sources, max_sizes=limits if frozen else None,
        )) == [("out", b"first")]
    assert list(read_output_chunks(paths, offsets, sources)) == [("out", b"second")]


def test_replaced_path_keeps_original_inode(tmp_path, sources):
    path = tmp_path / "out"
    path.write_bytes(b"old")
    paths, offsets = {"out": path}, {"out": 0}
    with path.open("ab") as original:
        assert list(read_output_chunks(paths, offsets, sources)) == [("out", b"old")]
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"new content")
        os.replace(replacement, path)
        original.write(b" remainder")
        original.flush()
        assert list(read_output_chunks(paths, offsets, sources)) == [("out", b" remainder")]
        assert list(read_output_chunks(paths, offsets, sources)) == []
        assert output_sizes(paths, sources) == {"out": len(b"old remainder")}


def _completed(value):
    future = asyncio.get_running_loop().create_future()
    future.set_result(value)
    return future


def test_invalid_fallback_interval():
    with pytest.raises(ValueError, match="poll_interval"):
        asyncio.run(_read_files({}, lambda *_: None, None, poll_interval=0))


def test_follow_growing_files_drains_both_channels_before_terminal(tmp_path):

    async def check():
        out, err = (tmp_path / "out", tmp_path / "err")
        out.write_bytes(b"123456")
        err.write_bytes(b"xyz")
        observed = []
        drained = await _read_files(
            {"out": out, "err": err}, lambda kind, data: observed.append((kind, data)), _completed("done")
        )
        assert drained is True
        assert observed == [("out", b"123456"), ("err", b"xyz")]

    asyncio.run(check())


def test_follow_growing_files_drains_empty_collection(tmp_path):

    async def check():
        seen = []

        drained = await _read_files(
            {}, lambda kind, data: seen.append((kind, data)), _completed("done")
        )
        assert drained is True
        assert seen == []
        assert list(tmp_path.iterdir()) == []

    asyncio.run(check())


def test_follow_job_files_drains_output_created_at_completion(tmp_path):

    async def check():
        path = tmp_path / "later.out"
        entered, release = (Event(), Event())
        seen = []
        calls = []

        def wait():
            calls.append("wait")
            entered.set()
            assert release.wait(2)
            path.write_bytes(b"final bytes")
            return "done"

        following = asyncio.create_task(
            _follow_with_mock_scheduler({"out": path}, lambda kind, data: seen.append((kind, data)), wait, poll_interval=0.01)
        )
        try:
            assert await asyncio.to_thread(entered.wait, 2)
        finally:
            release.set()
        assert await asyncio.wait_for(following, 3) == "done"
        assert calls == ["wait"]
        assert seen == [("out", b"final bytes")]

    asyncio.run(check())


def test_follow_job_files_maps_terminal_status(tmp_path):

    async def check():
        observed = []

        async def terminal(native_status):
            observed.append(native_status)
            return {"state": "finished", "return_code": native_status}

        return_value = await _follow_with_mock_scheduler(
            {"out": tmp_path / "missing"}, lambda *_: None, lambda: 42, terminal=terminal, poll_interval=0.01
        )
        assert return_value == {"state": "finished", "return_code": 42}
        assert observed == [42]

    asyncio.run(check())


def test_follow_job_files_propagates_wait_errors(tmp_path):

    def wait():
        raise RuntimeError("scheduler wait failed")

    async def check():
        with pytest.raises(RuntimeError, match="scheduler wait failed"):
            await asyncio.wait_for(
                _follow_with_mock_scheduler({"out": tmp_path / "missing"}, lambda *_: None, wait, poll_interval=0.01), 3
            )

    asyncio.run(check())


def test_follow_job_files_cancelled_observation_does_not_cancel_job(tmp_path):

    async def check():
        entered, release, exited = (Event(), Event(), Event())

        def wait():
            entered.set()
            assert release.wait(2)
            exited.set()
            return "finished"

        follower = asyncio.create_task(
            _follow_with_mock_scheduler({"out": tmp_path / "missing"}, lambda *_: None, wait, poll_interval=0.01)
        )
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            follower.cancel()
            with pytest.raises(asyncio.CancelledError):
                await follower
            assert not exited.is_set()
        finally:
            release.set()
        assert await asyncio.to_thread(exited.wait, 2)

    asyncio.run(check())


def test_terminal_output_drain_is_bounded_when_producer_keeps_writing(tmp_path):

    async def check():
        path = tmp_path / "stream"
        path.write_bytes(b"A" * (65536 * 2))
        received = []
        finished = asyncio.get_running_loop().create_future()

        def on_chunk(kind, data):
            received.append(data)
            with path.open("ab") as sink:
                sink.write(b"more data")
            if not finished.done():
                finished.set_result("unknown")

        drained = await asyncio.wait_for(_read_files({"out": path}, on_chunk, finished, poll_interval=0.01), 3)
        assert drained is True
        assert finished.result() == "unknown"
        assert b"".join(received) == b"A" * (65536 * 2) + b"more data"

    asyncio.run(check())


def test_read_error_does_not_wait_for_scheduler_job_to_end(tmp_path, monkeypatch):
    from threading import Event

    entered, release = (Event(), Event())

    def wait():
        entered.set()
        release.wait(10)
        return "finished"

    def unreadable(*args, **kwargs):
        raise PermissionError("output inaccessible")

    monkeypatch.setattr("kkrunner.support.growing_file_tail.read_output_chunks", unreadable)

    async def check():
        try:
            with pytest.raises(PermissionError, match="inaccessible"):
                await asyncio.wait_for(
                    _follow_with_mock_scheduler({"out": tmp_path / "job.out"}, lambda *_: None, wait, poll_interval=0.01), 2
                )
            assert await asyncio.to_thread(entered.wait, 1)
            assert not release.is_set()
        finally:
            # asyncio.run() waits for executor threads to finish. Unblock the
            # simulated scheduler *before* that shutdown, not afterwards.
            release.set()

    asyncio.run(check())


def test_terminal_creates_output_after_empty_read(tmp_path):

    async def check():
        path = tmp_path / "late.out"
        seen = []

        async def complete():
            await asyncio.sleep(0)
            path.write_bytes(b"last bytes")
            return "finished"

        def emit(kind, data):
            if not seen:
                with path.open("ab") as stream:
                    stream.write(b"later")
            seen.append((kind, data))

        drained = await asyncio.wait_for(
            _read_files(
                {"out": path}, emit,
                asyncio.create_task(complete()), poll_interval=0.01
            ),
            2,
        )
        assert drained is True
        assert seen == [("out", b"last bytes")]
        assert path.read_bytes() == b"last byteslater"

    asyncio.run(check())


@pytest.mark.parametrize("change", ("remove", "truncate"))
def test_terminal_drain_when_path_is_removed_or_inode_truncated(tmp_path, monkeypatch, change):
    """Removing a pathname retains its inode; truncating that inode is an error."""

    async def check():
        path = tmp_path / "out"
        path.write_bytes(b"X" * (65536 * 3))
        from kkrunner.support.growing_file_tail import output_sizes

        snapshots = []

        def snapshot(paths, sources, **options):
            sizes = output_sizes(paths, sources, **options)
            snapshots.append(sizes)
            if len(snapshots) == 1:
                if change == "remove":
                    path.unlink()
                else:
                    path.write_bytes(b"")
            return sizes

        monkeypatch.setattr("kkrunner.support.growing_file_tail.output_sizes", snapshot)

        finished = asyncio.get_running_loop().create_future()
        seen = []

        def emit(kind, data):
            seen.append(data)
            if not finished.done():
                finished.set_result("finished")

        following = _read_files(
            {"out": path}, emit, finished, poll_interval=0.01,
        )
        if change == "remove":
            assert await asyncio.wait_for(following, 1) is True
            assert b"".join(seen) == b"X" * (65536 * 3)
        else:
            with pytest.raises(ValueError, match="Offset is beyond the spool"):
                await asyncio.wait_for(following, 1)
            assert seen == [b"X" * 65536]
        assert snapshots[0] == {"out": 65536 * 3}

    asyncio.run(check())


def test_continuous_output_yields_to_scheduler_completion(tmp_path):

    async def check():
        path = tmp_path / "busy"
        path.write_bytes(b"X" * (65536 * 10))
        received = []

        def on_chunk(kind, data):
            received.append(data)
            with path.open("ab") as stream:
                stream.write(data)

        async def mark_terminal():
            await asyncio.sleep(0)
            return "finished"

        completed = asyncio.create_task(mark_terminal())
        drained = await asyncio.wait_for(_read_files({"out": path}, on_chunk, completed, poll_interval=0.01), 1)
        assert drained is True
        assert len(received) < 100

    asyncio.run(check())


def test_completed_none_is_a_valid_completion(tmp_path, notification_mode):
    async def check():
        result = await asyncio.wait_for(follow_growing_files(
            {"out": tmp_path / "missing"}, lambda *_: None, _completed(None),
            poll_interval=.02, offsets={"out": 0}, sources={},
        ), 1)
        assert result is True

    asyncio.run(check())


def test_callback_wakes_silent_file_follower_without_poll_timeout(tmp_path):

    async def check():
        loop = asyncio.get_running_loop()
        completed = loop.create_future()
        seen = []

        task = asyncio.create_task(
            _read_files(
                {"out": tmp_path / "does-not-exist"},
                lambda *args: seen.append(args),
                completed,
                poll_interval=30,
            )
        )
        await asyncio.sleep(0)
        completed.set_result("finished")
        assert await asyncio.wait_for(task, 2) is True
        assert seen == []

    asyncio.run(check())



def test_completed_named_replay_without_subscription_never_opens_stream(tmp_path):
    from kkrunner.support.growing_file_tail import controlled_named_files

    facts = {"state": "finished", "return_code": 0}

    async def check():
        return await controlled_named_files(
            facts, None, None, stdout_path=tmp_path / "missing", stderr_path=None,
            stdout_offset=0, stderr_offset=0, output=False,
            control=asyncio.StreamReader() if controlled else None,
        )

    assert asyncio.run(check()) == (dict(facts, output_drained=False) if controlled else facts)


def test_completed_named_replay_stops_on_unsubscribe(tmp_path):
    from kkrunner.support.growing_file_tail import controlled_named_files

    async def check():
        path = tmp_path / "out"
        path.write_bytes(b"x" * (65536 * 8))
        control = asyncio.StreamReader()
        received = bytearray()

        class Sink:
            async def write(self, data):
                received.extend(data)
                control.feed_data(b"unfollow\n")
                await asyncio.sleep(0)

            def flush(self):
                pass

        facts = await asyncio.wait_for(controlled_named_files(
            {"state": "finished"}, Sink(), Sink(), stdout_path=path, stderr_path=None,
            stdout_offset=0, stderr_offset=0, poll_interval=.1, output=True, control=control,
        ), 2)
        assert facts["state"] == "finished"
        assert facts["output_drained"] is False
        assert 0 < len(received) < path.stat().st_size

    asyncio.run(check())



def test_output_cursor_advances_only_after_delivery(tmp_path):
    async def check():
        path = tmp_path / "out"
        path.write_bytes(b"output")
        offsets = {"out": 0}

        finished = _completed("finished")

        def fail(kind, data):
            raise OSError("receiver failed")

        with pytest.raises(OSError, match="receiver failed"):
            await _read_files({"out": path}, fail, finished, offsets=offsets)
        assert offsets == {"out": 0}
        received = []
        drained = await _read_files(
            {"out": path}, lambda kind, data: received.append(data), finished, offsets=offsets,
        )
        assert drained is True
        assert received == [b"output"]

    asyncio.run(check())


def test_control_eof_ends_observation_without_requesting_native_cancellation():
    from kkrunner.support.growing_file_tail import controlled_named_files

    async def check():
        control = asyncio.StreamReader()
        entered = asyncio.Event()
        released = asyncio.Event()
        cancellations = []

        async def completion():
            entered.set()
            try:
                await asyncio.Future()
            finally:
                released.set()

        task = asyncio.create_task(controlled_named_files(
            completion(), None, None, control=control, output=False, poll_interval=.02,
            cancel=lambda: cancellations.append(True),
        ))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            control.feed_eof()
            with pytest.raises(ConnectionError, match="File observation disconnected"):
                await asyncio.wait_for(task, 2)
            assert released.is_set()
            assert cancellations == []
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


def test_file_subscription_does_not_read_without_subscriber(tmp_path, notification_mode, monkeypatch):
    import io
    from kkrunner.support.growing_file_tail import controlled_named_files

    async def check():
        path = tmp_path / "out"
        path.write_bytes(b"first")
        control = asyncio.StreamReader()
        completed = asyncio.Event()
        delivered = asyncio.Event()
        stopped = asyncio.Event()
        starts = []

        async def completion():
            await completed.wait()
            return {"state": "finished", "return_code": 0}

        async def reader(*args, **kwargs):
            starts.append(True)
            try:
                return await follow_growing_files(*args, **kwargs)
            finally:
                stopped.set()

        monkeypatch.setattr("kkrunner.support.growing_file_tail.follow_growing_files", reader)

        class Sink(io.BytesIO):
            def write(self, data):
                count = super().write(data)
                delivered.set()
                return count

        sink = Sink()
        task = asyncio.create_task(controlled_named_files(
            completion(), sink, None, stdout_path=path, control=control,
            output=False, poll_interval=.02,
        ))
        try:
            await asyncio.sleep(.05)
            assert not starts
            control.feed_data(b"follow\n")
            await asyncio.wait_for(delivered.wait(), 2)
            assert sink.getvalue() == b"first"
            control.feed_data(b"unfollow\n")
            await asyncio.wait_for(stopped.wait(), 2)
            with path.open("ab") as file:
                file.write(b"second")
            await asyncio.sleep(.05)
            assert sink.getvalue() == b"first"
            delivered.clear()
            control.feed_data(b"follow\n")
            await asyncio.wait_for(delivered.wait(), 2)
            completed.set()
            assert await asyncio.wait_for(task, 2) == {"state": "finished", "return_code": 0, "output_drained": True}
            assert starts == [True, True]
            assert sink.getvalue() == b"firstsecond"
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


@pytest.mark.parametrize("pause", [False, True])
def test_subscription_drains_original_inode_after_path_reuse(tmp_path, notification_mode, pause, monkeypatch):
    import io
    from kkrunner.support.growing_file_tail import controlled_named_files

    async def check():
        path = tmp_path / "out"
        original_bytes = b"A" * (65536 * 3)
        path.write_bytes(original_bytes)
        control = asyncio.StreamReader()
        completed = asyncio.Event()
        first_chunk = asyncio.Event()
        release = asyncio.Event()
        stopped = asyncio.Event()
        async def completion():
            await completed.wait()
            return {"state": "finished", "return_code": 0}

        async def reader(*args, **kwargs):
            try:
                return await follow_growing_files(*args, **kwargs)
            finally:
                stopped.set()

        monkeypatch.setattr("kkrunner.support.growing_file_tail.follow_growing_files", reader)

        class Sink(io.BytesIO):
            async def write(self, data):
                count = super().write(data)
                if not first_chunk.is_set():
                    first_chunk.set()
                    await release.wait()
                return count

        sink = Sink()
        task = asyncio.create_task(controlled_named_files(
            completion(), sink, None, stdout_path=path, control=control,
            output=True, poll_interval=.02,
        ))
        try:
            await asyncio.wait_for(first_chunk.wait(), 2)
            if pause:
                control.feed_data(b"unfollow\n")
                release.set()
                await asyncio.wait_for(stopped.wait(), 2)
            replacement = tmp_path / "next"
            replacement.write_bytes(b"B" * (65536 * 4))
            os.replace(replacement, path)
            if pause:
                control.feed_data(b"follow\n")
                # Let the new subscription start before reporting completion.
                await asyncio.sleep(.05)
            completed.set()
            release.set()
            assert await asyncio.wait_for(task, 2) == {"state": "finished", "return_code": 0, "output_drained": True}
            assert sink.getvalue() == original_bytes
            assert path.read_bytes() == b"B" * (65536 * 4)
        finally:
            release.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


def test_missing_parent_falls_back_to_polling_and_native_wakeup(tmp_path, sources):
    async def check():
        path = tmp_path / "not-created" / "out"
        paths, offsets = {"out": path}, {"out": 0}
        with output_notifications(paths) as changed:
            assert changed is None
            assert list(read_output_chunks(paths, offsets, sources)) == []
            path.parent.mkdir()
            path.write_bytes(b"late")
            await wait_for_output_change(.01, changed=changed)
            assert list(read_output_chunks(paths, offsets, sources)) == [("out", b"late")]
            finished = asyncio.get_running_loop().create_future()
            waiter = asyncio.create_task(wait_for_output_change(30, wakeup=finished))
            await asyncio.sleep(0)
            finished.set_result(None)
            await asyncio.wait_for(waiter, 1)
            assert not finished.cancelled()

    asyncio.run(check())


def test_idle_and_drained_channels_do_not_read_but_still_detect_truncation(tmp_path, monkeypatch):
    # Count reads on the portable seek/read path as well.
    monkeypatch.delattr(os, "pread", raising=False)
    from kkrunner.support.growing_file_tail import read_output_chunks

    path = tmp_path / "out"
    path.write_bytes(b"first")
    offsets = {"out": 5}
    calls = []

    with path.open("rb", buffering=0) as stream:
        class Observed:
            def fileno(self):
                return stream.fileno()

            def seek(self, offset):
                calls.append("seek")
                return stream.seek(offset)

            def read(self, size):
                calls.append("read")
                return stream.read(size)

        paths = {"out": path}
        sources = {"out": Observed()}
        assert list(read_output_chunks(paths, offsets, sources)) == []
        with path.open("ab") as writer:
            writer.write(b"second")
        assert list(read_output_chunks(paths, offsets, sources, max_sizes={"out": 5})) == []
        assert calls == []
        assert offsets == {"out": 5}
        assert list(read_output_chunks(paths, offsets, sources)) == [("out", b"second")]
        assert offsets == {"out": 11}
        assert calls == ["seek", "read"]
        path.write_bytes(b"")
        with pytest.raises(ValueError, match="Offset is beyond the spool"):
            list(read_output_chunks(paths, offsets, sources))


@pytest.mark.parametrize("controlled", [False, True])
@pytest.mark.parametrize("failure", ["write", "flush", "short", "empty"])
def test_named_replay_reports_delivery_error_without_changing_native_facts(tmp_path, controlled, failure):
    from kkrunner.support.growing_file_tail import controlled_named_files

    async def check():
        path = tmp_path / "out"
        path.write_bytes(b"output")
        facts = {"state": "finished", "return_code": 0}

        class Sink:
            async def write(self, data):
                await asyncio.sleep(0)
                if failure == "write":
                    raise OSError("receiver unavailable")
                if failure == "empty":
                    raise OSError()
                if failure == "short":
                    return len(data) - 1

            def flush(self):
                if failure == "flush":
                    raise OSError("receiver unavailable")

        result = await asyncio.wait_for(controlled_named_files(
            facts, Sink(), None, stdout_path=path, stderr_path=None,
            stdout_offset=0, stderr_offset=0,
            control=asyncio.StreamReader() if controlled else None,
        ), 2)
        expected = dict(facts, output_error={
            "short": "Incomplete process output write", "empty": "OSError",
        }.get(failure, "receiver unavailable"))
        if controlled:
            expected["output_drained"] = False
        assert result == expected
        assert facts == {"state": "finished", "return_code": 0}

    asyncio.run(check())


def test_subscription_retains_delivery_error_after_successful_retry(tmp_path):
    import io
    from kkrunner.support.growing_file_tail import controlled_named_files

    path = tmp_path / "out"
    path.write_bytes(b"output")

    async def check():
        facts = {"state": "finished", "return_code": 0}
        completion = asyncio.get_running_loop().create_future()
        control = asyncio.StreamReader()

        class Sink(io.BytesIO):
            def write(self, data):
                if not failed.is_set():
                    failed.set()
                    control.feed_data(b"unfollow\nfollow\n")
                    raise OSError("receiver unavailable")
                written = super().write(data)
                completion.set_result(facts)
                return written

        failed = asyncio.Event()
        sink = Sink()
        reply = await asyncio.wait_for(controlled_named_files(
            completion, sink, None, stdout_path=path, control=control,
        ), 2)
        assert failed.is_set()
        assert sink.getvalue() == b"output"
        assert reply == dict(facts, output_drained=True, output_error="receiver unavailable")
        assert facts == {"state": "finished", "return_code": 0}

    asyncio.run(check())


@pytest.mark.parametrize("controlled", [False, True])
def test_completed_replay_freezes_range_before_first_delivery(tmp_path, monkeypatch, notification_mode, controlled):
    import io
    from kkrunner.support.growing_file_tail import controlled_named_files

    if controlled:
        def unexpected_watch(paths):
            pytest.fail("A completed replay must not watch for new output")
        monkeypatch.setattr("kkrunner.support.growing_file_tail.output_notifications", unexpected_watch)
    path = tmp_path / "out"
    original = b"x" * (65536 * 2)
    path.write_bytes(original)

    class Sink(io.BytesIO):
        def write(self, data):
            with path.open("ab") as stream:
                stream.write(b"not part of completed output")
            return super().write(data)

    async def check():
        facts = {"state": "finished", "return_code": 0}
        completion = facts
        if not controlled:
            completion = asyncio.get_running_loop().create_future()
            completion.set_result(facts)
        sink = Sink()
        reply = await asyncio.wait_for(controlled_named_files(
            completion, sink, None, stdout_path=path, stderr_path=None,
            stdout_offset=0, stderr_offset=None, output=True, poll_interval=3600,
            control=asyncio.StreamReader() if controlled else None,
        ), 2)
        assert reply == (dict(facts, output_drained=True) if controlled else facts)
        assert sink.getvalue() == original
        assert path.stat().st_size > len(original)

    asyncio.run(check())


@pytest.mark.parametrize("already_completed", [False, True])
@pytest.mark.parametrize("size, offset", [(0, None), (5, None), (5, 0), (5, 5)])
def test_terminal_drain_checks_one_frozen_range(already_completed, size, offset, monkeypatch):
    reads = []
    snapshots = []
    finished = None

    def read(paths, offsets, sources, *, max_sizes):
        reads.append(max_sizes)
        if not finished.done():
            finished.set_result("finished")
        return ()

    def sizes(paths, sources, **options):
        snapshots.append(True)
        return {"out": size}

    monkeypatch.setattr("kkrunner.support.growing_file_tail.read_output_chunks", read)
    monkeypatch.setattr("kkrunner.support.growing_file_tail.output_sizes", sizes)

    async def wait(*args, **kwargs):
        pytest.fail("A known terminal range must not wait for further output")

    monkeypatch.setattr("kkrunner.support.growing_file_tail.wait_for_output_change", wait)
    drained = size == 0 or offset == size
    async def check():
        nonlocal finished
        finished = asyncio.get_running_loop().create_future()
        if already_completed:
            finished.set_result("finished")
        return await follow_growing_files(
            {}, lambda *_: pytest.fail("No data available"), finished,
            offsets={"out": offset}, sources={}, poll_interval=.02,
        )

    result = asyncio.run(check())
    assert result is drained
    assert snapshots == [True]
    frozen = {"out": size}
    assert reads[-1] == frozen


def test_terminal_drain_respects_stop_during_size_snapshot(monkeypatch):
    async def wait(*args, **kwargs):
        pytest.fail("Unexpected wait")

    monkeypatch.setattr("kkrunner.support.growing_file_tail.wait_for_output_change", wait)

    async def check():
        stop = asyncio.get_running_loop().create_future()

        def sizes(paths, sources, **options):
            stop.set_result(None)
            return {"out": 0}

        monkeypatch.setattr("kkrunner.support.growing_file_tail.output_sizes", sizes)
        return await follow_growing_files(
            {}, lambda *_: None, _completed("finished"),
            offsets={"out": 0}, sources={}, poll_interval=.02, stop=stop,
        )

    assert asyncio.run(check()) is False


@pytest.mark.parametrize("notifications", [False, True])
@pytest.mark.parametrize("reason", ["timeout", "wakeup", "stop", "cancel", "file"])
def test_wait_for_change_never_cancels_borrowed_futures(notifications, reason):
    if reason == "file" and not notifications:
        pytest.skip("No file notification source")

    async def check():
        interval = .01 if reason == "timeout" else 30
        loop = asyncio.get_running_loop()
        notification = loop.create_future() if notifications else None
        changed = (lambda **_: notification) if notifications else None
        wakeup, stop = loop.create_future(), loop.create_future()
        task = asyncio.create_task(wait_for_output_change(interval, wakeup=wakeup, stop=stop, changed=changed))
        await asyncio.sleep(0)
        if reason == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            if reason == "wakeup":
                wakeup.set_result(None)
            elif reason == "stop":
                stop.set_result(None)
            elif reason == "file":
                notification.set_result(None)
            await asyncio.wait_for(task, 1)
        assert not wakeup.cancelled() and not stop.cancelled()
        assert wakeup.done() == (reason == "wakeup")
        assert stop.done() == (reason == "stop")
        if notification is not None:
            assert not notification.cancelled()
            assert notification.done() == (reason == "file")

    asyncio.run(check())


@pytest.mark.parametrize("output", [False, True])
def test_client_managed_completion_owns_its_future(tmp_path, output):
    import io
    import json
    from kkrunner.support.growing_file_tail import controlled_named_files

    async def check():
        path = tmp_path / "out"
        path.write_bytes(b"output")
        sink = io.BytesIO()
        control = asyncio.StreamReader()
        facts = {"state": "finished", "return_code": 7}
        control.feed_data(b"complete " + json.dumps(facts).encode() + b"\n")
        reply = await asyncio.wait_for(controlled_named_files(
            None, sink, None, stdout_path=path, stderr_path=None,
            stdout_offset=0, stderr_offset=0, poll_interval=.02, output=output, control=control,
        ), 2)
        assert reply == {**facts, "output_drained": output}
        assert sink.getvalue() == (b"output" if output else b"")

    asyncio.run(check())


def test_client_managed_completion_requires_control_channel():
    from kkrunner.support.growing_file_tail import controlled_named_files

    with pytest.raises(ValueError, match="requires a control channel"):
        asyncio.run(controlled_named_files(
            None, None, None, stdout_path=None, stderr_path=None,
            stdout_offset=0, stderr_offset=0, poll_interval=.02, output=False, control=None,
        ))


def test_native_completion_rejects_client_completion_command():
    from kkrunner.support.growing_file_tail import controlled_named_files

    async def check():
        control = asyncio.StreamReader()
        control.feed_data(b'complete {"state":"finished"}\n')
        native = asyncio.get_running_loop().create_future()
        with pytest.raises(ValueError, match="Unknown observation control command"):
            await asyncio.wait_for(controlled_named_files(
                native, None, None, stdout_path=None, stderr_path=None,
                stdout_offset=0, stderr_offset=0, poll_interval=.02, output=False, control=control,
            ), 2)
        assert native.cancelled()

    asyncio.run(check())


def test_named_file_observation_projects_both_streams_and_offsets(tmp_path):
    import io
    from kkrunner.support.growing_file_tail import controlled_named_files

    async def check():
        out, err = tmp_path / "out", tmp_path / "err"
        out.write_bytes(b"old-output")
        err.write_bytes(b"prefix-error")
        stdout, stderr = io.BytesIO(), io.BytesIO()
        finished = asyncio.get_running_loop().create_future()
        facts = {"state": "finished", "return_code": 0}
        finished.set_result(facts)
        reply = await controlled_named_files(
            finished, stdout, stderr, stdout_path=out, stderr_path=err,
            stdout_offset=4, stderr_offset=7, poll_interval=.02, output=True, control=None,
        )
        assert reply == facts
        assert stdout.getvalue() == b"output"
        assert stderr.getvalue() == b"error"

    asyncio.run(check())


@pytest.mark.parametrize("stopped", [False, True])
def test_completed_wakeup_returns_without_polling(stopped):
    from kkrunner.support.growing_file_tail import wait_for_output_change

    async def check():
        loop = asyncio.get_running_loop()
        wakeup, stop = loop.create_future(), loop.create_future()
        wakeup.set_result(None)
        if stopped:
            stop.set_result(None)
        await asyncio.wait_for(wait_for_output_change(30, wakeup=wakeup, stop=stop), 1)
        assert not wakeup.cancelled() and not stop.cancelled()
        assert stop.done() is stopped

    asyncio.run(check())


@pytest.mark.parametrize("required", [False, True])
def test_stopped_reader_neither_reads_nor_confirms_completion(tmp_path, notification_mode, required):

    async def check():
        loop = asyncio.get_running_loop()
        stop, wakeup = loop.create_future(), loop.create_future()
        stop.set_result(None)
        wakeup.set_result(None)
        sources = {}
        path = tmp_path / "out"
        path.write_bytes(b"output")
        result = await follow_growing_files(
            {"out": path}, lambda *_: pytest.fail("Unexpected output"), wakeup,
            offsets={"out": 0}, poll_interval=.02, stop=stop, sources=sources, required=required,
        )
        assert result is False
        assert not sources

    asyncio.run(check())


@pytest.mark.parametrize("observer", [False, True])
def test_observer_owns_sources_and_reader_borrows_them(tmp_path, monkeypatch, observer):
    import io
    from kkrunner.support.growing_file_tail import controlled_named_files

    path = tmp_path / "out"
    path.write_bytes(b"output")
    opened = {}
    closed = []

    def close(sources):
        closed.extend(sources.values())
        close_output_sources(sources)

    monkeypatch.setattr("kkrunner.support.growing_file_tail.close_output_sources", close)
    try:
        async def check():
            if observer:
                assert await controlled_named_files(
                    _completed({"state": "finished", "return_code": 0}),
                    io.BytesIO(), None, stdout_path=path,
                    output=True, poll_interval=.02,
                ) == {"state": "finished", "return_code": 0}
            else:
                assert await follow_growing_files(
                    {"out": path}, lambda *_: None, _completed(0),
                    offsets={"out": 0}, sources=opened, poll_interval=.02,
                ) is True

        asyncio.run(check())
        if observer:
            assert len(closed) == 1 and closed[0].closed
        else:
            assert not closed and not opened["out"].closed
    finally:
        close_output_sources(opened)


@pytest.mark.parametrize("output", [False, True])
def test_subscription_retains_native_facts_independent_of_reader(tmp_path, output):
    import io
    from kkrunner.support.growing_file_tail import controlled_named_files

    async def check():
        path = tmp_path / "out"
        path.write_bytes(b"output")
        facts = {"state": "finished", "return_code": 7}
        completion = _completed(facts)
        sink = io.BytesIO()
        observed = await controlled_named_files(
            completion, sink, None, stdout_path=path,
            output=output, poll_interval=.02,
        )
        assert observed is facts
        assert sink.getvalue() == (b"output" if output else b"")

    asyncio.run(check())


def test_known_completion_cannot_be_replaced_by_client_command(tmp_path):
    import io
    from kkrunner.support.growing_file_tail import controlled_named_files

    async def check():
        path = tmp_path / "out"
        path.write_bytes(b"x" * (65536 * 3))
        facts = {"state": "finished", "return_code": 0}
        control = asyncio.StreamReader()
        control.feed_data(b'complete {"state":"failed"}\n')

        class Sink(io.BytesIO):
            async def write(self, data):
                await asyncio.sleep(.01)
                return super().write(data)

        with pytest.raises(ValueError, match="Unknown observation control command"):
            await asyncio.wait_for(controlled_named_files(
                facts, Sink(), None, stdout_path=path, stderr_path=None,
                stdout_offset=0, stderr_offset=0, control=control,
            ), 2)
        assert facts == {"state": "finished", "return_code": 0}

    asyncio.run(check())


@pytest.mark.parametrize("alias", [False, True])
def test_merged_stream_is_opened_and_delivered_only_once(tmp_path, notification_mode, alias):
    import io
    from kkrunner.support.growing_file_tail import controlled_named_files

    async def check():
        path = tmp_path / "merged"
        path.write_bytes(b"merged output")
        (tmp_path / "subdir").mkdir()
        other = str(tmp_path / "subdir" / ".." / "merged") if alias else str(path)
        out, err = io.BytesIO(), io.BytesIO()
        assert await controlled_named_files(
            _completed({"state": "finished", "return_code": 0}),
            out, err, stdout_path=path, stderr_path=other,
            output=True, poll_interval=.02,
        ) == {"state": "finished", "return_code": 0}
        assert out.getvalue() == b"merged output"
        assert err.getvalue() == b""

    asyncio.run(check())


def test_late_stream_preserves_declared_order_and_eager_opening(tmp_path, sources):
    out, err = tmp_path / "out", tmp_path / "err"
    err.write_bytes(b"first error")
    paths = {"out": out, "err": err}
    offsets = dict.fromkeys(paths, 0)
    assert list(read_output_chunks(paths, offsets, sources)) == [("err", b"first error")]
    out.write_bytes(b"output")
    with err.open("ab") as stream:
        stream.write(b"more error")
    # Out was opened later, but still precedes err in each delivery batch.
    assert list(read_output_chunks(paths, offsets, sources)) == [
        ("out", b"output"), ("err", b"more error"),
    ]


def test_read_batch_opens_both_sources_before_first_delivery(tmp_path, sources):
    out, err = tmp_path / "out", tmp_path / "err"
    out.write_bytes(b"output")
    err.write_bytes(b"original error")
    paths = {"out": out, "err": err}
    offsets = dict.fromkeys(paths, 0)
    chunks = read_output_chunks(paths, offsets, sources)
    assert next(chunks) == ("out", b"output")
    assert set(sources) == {"out", "err"}
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"replacement error")
    os.replace(replacement, err)
    assert list(chunks) == [("err", b"original error")]


@pytest.mark.parametrize("late_entry", ["file", "directory"])
def test_frozen_range_never_opens_a_later_path(tmp_path, sources, late_entry):
    out, err = tmp_path / "out", tmp_path / "err"
    out.write_bytes(b"output")
    paths = {"out": out, "err": err}
    offsets = dict.fromkeys(paths, 0)
    limits = output_sizes(paths, sources)
    assert limits == {"out": 6, "err": 0}
    assert set(sources) == {"out"}
    if late_entry == "file":
        err.write_bytes(b"not part of the frozen range")
    else:
        err.mkdir()
    assert list(read_output_chunks(paths, offsets, sources, max_sizes=limits)) == [
        ("out", b"output"),
    ]
    assert set(sources) == {"out"}
    assert offsets == {"out": 6, "err": 0}


def test_replay_does_not_open_a_path_created_after_completion_snapshot(tmp_path, notification_mode):
    import io
    from kkrunner.support.growing_file_tail import controlled_named_files

    out, err = tmp_path / "out", tmp_path / "err"
    original = b"x" * (65536 * 3)
    out.write_bytes(original)

    class Sink(io.BytesIO):
        def write(self, data):
            if not err.exists():
                err.mkdir()
            return super().write(data)

    async def check():
        sink = Sink()
        errors = io.BytesIO()
        facts = {"state": "finished", "return_code": 0}
        reply = await controlled_named_files(
            facts, sink, errors, stdout_path=out, stderr_path=err,
            stdout_offset=0, stderr_offset=0, control=asyncio.StreamReader(),
        )
        assert reply == dict(facts, output_drained=True)
        assert sink.getvalue() == original
        assert errors.getvalue() == b""

    asyncio.run(check())


def test_stream_projection_keeps_independent_unnamed_channels_and_first_named_role(tmp_path):
    from kkrunner.files.streams import select_stream_paths

    named = tmp_path / "output"
    alias = str(tmp_path / "subdir" / ".." / "output")
    paths = {"out": named, "err": alias}
    assert select_stream_paths(paths) == {"out": str(named)}
    assert select_stream_paths(paths, include_unnamed=True) == {"out": str(named)}
    assert select_stream_paths({"out": None, "err": named}) == {"err": str(named)}
    assert select_stream_paths({"out": None, "err": None}, include_unnamed=True) == {
        "out": None, "err": None,
    }


@pytest.mark.parametrize("offset", [-1, True, 1.5, "0"])
@pytest.mark.parametrize("output", [False, True])
def test_named_observation_rejects_invalid_cursor_before_native_wait(tmp_path, offset, output):
    import io
    from kkrunner.support.growing_file_tail import controlled_named_files

    async def completion():
        pytest.fail("An invalid cursor must not start native observation")

    async def check():
        with pytest.raises(ValueError, match="Invalid out output offset"):
            await controlled_named_files(
                completion(), io.BytesIO(), None, stdout_path=tmp_path / "output",
                stdout_offset=offset, output=output,
            )

    asyncio.run(check())


def test_close_output_sources_retires_all_distinct_handles_after_error():
    closed = []

    class Source:
        def __init__(self, kind, error=None):
            self.kind = kind
            self.error = error

        def close(self):
            closed.append(self.kind)
            if self.error is not None:
                raise self.error

    first = Source("out", OSError("first close failed"))
    second = Source("err", OSError("second close failed"))
    last = Source("last")
    opened = {"out": first, "err": second, "alias": first, "last": last}
    with pytest.raises(OSError, match="first close failed"):
        close_output_sources(opened)
    assert closed == ["out", "err", "last"]
    assert not opened
    close_output_sources(opened)
    assert closed == ["out", "err", "last"]


def test_eof_cursor_uses_frozen_range_not_later_appends(tmp_path, sources):
    path = tmp_path / "output"
    path.write_bytes(b"old")
    paths = {"out": path}
    offsets = {"out": None}
    limits = output_sizes(paths, sources)
    with path.open("ab") as stream:
        stream.write(b"new")
    assert list(read_output_chunks(paths, offsets, sources, max_sizes=limits)) == []
    assert offsets == {"out": 3}
    assert list(read_output_chunks(paths, offsets, sources)) == [("out", b"new")]
    assert offsets == {"out": 6}


def test_unsubscribe_invalidates_concurrent_reader_drain_confirmation(tmp_path, monkeypatch):
    import io
    from kkrunner.support.growing_file_tail import controlled_named_files

    async def check():
        loop = asyncio.get_running_loop()
        completion = loop.create_future()
        entered = asyncio.Event()
        control = asyncio.StreamReader()

        async def reader(*args, stop, **kwargs):
            entered.set()
            await stop
            # Native completion and a successful last read can coincide with
            # withdrawal of the subscription. The stop request wins.
            completion.set_result({"state": "finished", "return_code": 0})
            return True

        monkeypatch.setattr("kkrunner.support.growing_file_tail.follow_growing_files", reader)
        task = asyncio.create_task(controlled_named_files(
            completion, io.BytesIO(), None, stdout_path=tmp_path / "out",
            control=control, output=True, poll_interval=.2,
        ))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            control.feed_data(b"unfollow\n")
            assert await asyncio.wait_for(task, 2) == {"state": "finished", "return_code": 0, "output_drained": False}
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


@pytest.mark.parametrize("client_completion", [False, True])
def test_file_observer_only_reads_control_while_observing(client_completion):
    from kkrunner.support.growing_file_tail import controlled_named_files

    facts = {"state": "finished", "return_code": 0}
    reads = []

    class Control:
        def readline(self):
            assert client_completion and not reads
            reads.append(True)

            async def read():
                return b'complete {"state":"finished","return_code":0}\n'

            return read()

    async def check():
        result = await controlled_named_files(
            None if client_completion else facts, None, None,
            control=Control(), output=False,
        )
        assert result == dict(facts, output_drained=False)
        assert len(reads) == int(client_completion)

    asyncio.run(check())


@pytest.mark.parametrize("resolved_future", [False, True])
@pytest.mark.parametrize("output", [False, True])
def test_known_uncontrolled_replay_needs_no_tasks_or_futures(tmp_path, monkeypatch, output, resolved_future):
    import io
    from kkrunner.support.growing_file_tail import controlled_named_files

    path = tmp_path / "out"
    data = b"x" * (65536 * 3)
    path.write_bytes(data)
    facts = {"state": "finished"}

    def unexpected(*args, **kwargs):
        pytest.fail("Known replay requires no task, future, or live watch")

    async def check():
        completion = _completed(facts) if resolved_future else facts
        sink = io.BytesIO()
        with monkeypatch.context() as patch:
            patch.setattr(asyncio, "create_task", unexpected)
            patch.setattr(asyncio.get_running_loop(), "create_future", unexpected)
            patch.setattr("kkrunner.support.growing_file_tail.output_notifications", unexpected)
            observed = await controlled_named_files(
                completion, sink, None, stdout_path=path,
                output=output, poll_interval=.2,
            )
        assert observed is facts
        assert sink.getvalue() == (data if output else b"")

    asyncio.run(check())


@pytest.mark.parametrize("output", [False, True])
def test_uncontrolled_native_wait_without_output_needs_no_wait_set(tmp_path, monkeypatch, output):
    from kkrunner.support.growing_file_tail import controlled_named_files

    async def check():
        loop = asyncio.get_running_loop()
        completion = loop.create_future()
        facts = {"state": "finished", "return_code": 0}
        loop.call_soon(completion.set_result, facts)

        def unexpected(*args, **kwargs):
            pytest.fail("A single native completion needs no wait set or reader")

        with monkeypatch.context() as patch:
            patch.setattr(asyncio, "wait", unexpected)
            patch.setattr(asyncio, "create_task", unexpected)
            patch.setattr("kkrunner.support.growing_file_tail.output_notifications", unexpected)
            observed = await controlled_named_files(
                completion, None, None,
                stdout_path=None if output else tmp_path / "out",
                output=output,
            )
        assert observed is facts

    asyncio.run(check())


@pytest.mark.skipif(not hasattr(os, "pread"), reason="POSIX positional reads")
def test_shared_reader_does_not_move_producer_cursor(tmp_path):
    path = tmp_path / "out"
    offsets = {"out": 0}
    with path.open("w+b", buffering=0) as writer:
        writer.write(b"first")
        paths = {"out": path}
        sources = {"out": writer}
        assert list(read_output_chunks(paths, offsets, sources, chunk_size=2)) == [("out", b"fi")]
        assert writer.tell() == 5
        writer.write(b"second")
        assert list(read_output_chunks(paths, offsets, sources)) == [("out", b"rstsecond")]
        assert path.read_bytes() == b"firstsecond"


@pytest.mark.parametrize("interruption", ["disconnect", "cancel"])
def test_interrupted_reader_preserves_confirmed_native_exit(tmp_path, interruption):
    from kkrunner.support.growing_file_tail import controlled_named_files

    async def exercise():
        path = tmp_path / "stdout"
        path.write_bytes(b"output")
        entered = asyncio.Event()
        control = asyncio.StreamReader()
        completion = asyncio.get_running_loop().create_future()

        class Sink:
            async def write(self, data):
                entered.set()
                await asyncio.Future()

        task = asyncio.create_task(controlled_named_files(
            completion, Sink(), None, stdout_path=str(path), control=control,
        ))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            completion.set_result({"state": "failed", "return_code": 7})
            if interruption == "disconnect":
                control.feed_eof()
            else:
                task.cancel()
            facts = await asyncio.wait_for(task, 2)
            assert facts["state"] == "failed"
            assert facts["return_code"] == 7
            assert facts["output_drained"] is False
            assert facts["output_error"]
            assert "file_error" not in facts
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())


@pytest.mark.parametrize("present", [False, True])
@pytest.mark.parametrize("offset", [None, 0, 1])
def test_terminal_empty_or_missing_stream_validates_cursor(tmp_path, present, offset):
    import io
    from kkrunner.support.growing_file_tail import controlled_named_files

    path = tmp_path / "out"
    if present:
        path.touch()
    facts = {"state": "finished", "return_code": 0}
    sink = io.BytesIO()

    async def check():
        reply = await controlled_named_files(
            facts, sink, None, stdout_path=path, stdout_offset=offset,
            control=asyncio.StreamReader(),
        )
        assert reply["state"] == "finished"
        assert reply["return_code"] == 0
        assert reply["output_drained"] is (offset != 1)
        if offset == 1:
            assert "Offset is beyond the spool" in reply["output_error"]
        else:
            assert "output_error" not in reply
        assert sink.getvalue() == b""

    asyncio.run(check())
