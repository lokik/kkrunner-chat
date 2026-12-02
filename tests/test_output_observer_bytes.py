"""Byte-output decoding and delivery for local, remote and PSI/J execution."""

import asyncio

from tests._helpers import native_run


import pytest

from kkrunner.client.output import OutputObserverWarning
from kkrunner.client.output import OutputObservers


@pytest.mark.parametrize(
    "data, expected",
    [
        (b"", []),
        (b"ASCII", [("ASCII", "err")]),
        ("Příliš".encode("utf8"), [("Příliš", "err")]),
        (b"broken:\xff", [("broken:�", "err")]),
    ],
)
def test_emit_bytes_decodes_nonempty_chunks(data, expected):
    received = []
    observers = OutputObservers(lambda text, kind: received.append((text, kind)))
    observers.emit_bytes(data, "err")
    assert received == expected


@pytest.mark.parametrize("kind", ("out", "err"))
def test_observed_output_delivers_decoded_bytes(kind):
    received = []
    job = native_run(detached=True)
    job.add_output_listener(lambda text, stream: received.append((text, stream)))
    job._output_observers.emit_bytes("výstup".encode("utf8"), kind)
    job._output_observers.emit_bytes(b"message:\xff", kind)
    job._output_observers.emit_bytes(b"", kind)
    assert received == [("výstup", kind), ("message:�", kind)]


def test_observer_failure_does_not_prevent_other_byte_listeners():
    received = []
    observers = OutputObservers()

    def broken(text, kind):
        raise RuntimeError("listener failed")

    observers.add(broken)
    observers.add(lambda text, kind: received.append((text, kind)))
    with pytest.warns(OutputObserverWarning, match="listener failed") as caught:
        observers.emit_bytes(b"first", "out")
        observers.emit_bytes(b"second", "out")
    assert len(caught) == 1
    assert received == [("first", "out"), ("second", "out")]


def test_removing_output_listener_does_not_remove_other_listeners():
    received = []
    observers = OutputObservers()

    def removed(text, kind):
        pytest.fail("Removed listener was called")

    def kept(text, kind):
        received.append((text, kind))

    observers.add(removed)
    observers.add(kept)
    observers.remove(removed)
    observers.remove(removed)
    observers.emit_bytes(b"first", "out")
    assert received == [("first", "out")]
    assert observers.enabled
    observers.remove(kept)
    assert not observers.enabled
    observers.emit_bytes(b"second", "out")
    assert received == [("first", "out")]


def test_listener_restart_discards_incomplete_utf8():
    received = []
    observers = OutputObservers()
    listener = lambda text, kind: received.append((text, kind))
    observers.emit_bytes(b"ignored", "out")
    observers.add(listener)
    observers.emit_bytes(b"\xc5", "out")
    observers.remove(listener)
    observers.add(listener)
    observers.emit_bytes(b"new", "out")
    assert received == [("new", "out")]


@pytest.mark.parametrize("leave", ["remove", "fail", "stop"])
def test_subscription_ends_on_last_listener_removal_failure_or_stop(leave):
    import asyncio

    async def exercise():
        job = native_run(detached=True)
        subscription = job._output_observers
        def listener(text, kind):
            if text == "last":
                if leave == "remove":
                    job.remove_output_listener(listener)
                elif leave == "fail":
                    raise RuntimeError("listener failed")
                else:
                    job.stop_observation()

        job.add_output_listener(listener)
        assert await subscription.wait_for_change(False) is True
        waiting = asyncio.create_task(subscription.wait_for_change(True))
        await asyncio.sleep(0)
        job._output_observers.emit_bytes(b"first", "out")
        job._output_observers.emit_bytes(b"second", "err")
        assert not waiting.done()
        if leave == "fail":
            with pytest.warns(OutputObserverWarning, match="listener failed"):
                job._output_observers.emit_bytes(b"last", "out")
        else:
            job._output_observers.emit_bytes(b"last", "out")
        assert await asyncio.wait_for(waiting, 5) is False
        assert not subscription.enabled
        job._output_observers.emit_bytes(b"ignored", "out")

    from kkrunner.support.client_loop import run_on_client_loop_sync

    run_on_client_loop_sync(exercise)


def test_foreign_thread_subscription_tracks_only_first_and_last_listener():
    import asyncio

    async def exercise():
        job = native_run(detached=True)
        subscription = job._output_observers
        def listener(text, kind):
            pass

        def other(text, kind):
            pass

        waiting = asyncio.create_task(subscription.wait_for_change(False))
        await asyncio.sleep(0)
        await asyncio.to_thread(job.add_output_listener, listener)
        assert await asyncio.wait_for(waiting, 5) is True

        waiting = asyncio.create_task(subscription.wait_for_change(True))
        await asyncio.sleep(0)
        await asyncio.to_thread(job.add_output_listener, other)
        await asyncio.to_thread(job.remove_output_listener, listener)
        assert not waiting.done()
        await asyncio.to_thread(job.remove_output_listener, other)
        assert await asyncio.wait_for(waiting, 5) is False

    from kkrunner.support.client_loop import run_on_client_loop_sync

    run_on_client_loop_sync(exercise)


def test_listener_changes_apply_to_next_delivery():
    received = []
    observers = OutputObservers()

    def first(text, kind):
        received.append(("first", text))
        observers.remove(first)
        observers.add(third)

    def second(text, kind):
        received.append(("second", text))

    def third(text, kind):
        received.append(("third", text))

    observers.add(first)
    observers.add(second)
    observers.emit_bytes(b"one", "out")
    observers.emit_bytes(b"two", "out")
    observers.emit_bytes(b"three", "out")
    assert received == [
        ("first", "one"), ("second", "one"),
        ("second", "two"), ("third", "two"),
        ("second", "three"), ("third", "three"),
    ]


def test_duplicate_listener_removal_removes_one_registration():
    received = []
    observers = OutputObservers()
    listener = lambda text, kind: received.append(text)
    observers.add(listener)
    observers.add(listener)
    observers.remove(listener)
    observers.emit_bytes(b"once", "out")
    assert received == ["once"]
    observers.remove(listener)
    assert not observers.enabled


def test_flush_uses_updated_listener_registrations_between_streams():
    received = []
    observers = OutputObservers()

    def first(text, kind):
        received.append(("first", kind, text))
        observers.remove(first)
        observers.add(second)

    def second(text, kind):
        received.append(("second", kind, text))

    observers.add(first)
    observers.emit_bytes(b"\xc5", "out")
    observers.emit_bytes(b"\xc5", "err")
    observers.finish_bytes()
    assert received == [("first", "out", "\ufffd"), ("second", "err", "\ufffd")]


def test_split_utf8_and_incomplete_eof_are_independent_per_channel():
    seen = []
    observers = OutputObservers(lambda text, kind: seen.append((text, kind)))
    observers.emit_bytes(b"out:\xe2", "out")
    observers.emit_bytes(b"err:\xc5", "err")
    observers.emit_bytes(b"\x82\xac", "out")
    observers.finish_bytes()
    observers.finish_bytes()
    assert seen == [("out:", "out"), ("err:", "err"), ("€", "out"), ("�", "err")]


@pytest.mark.parametrize("path, initial, source_offset, rejected", [
    ("named", 3, 3, False), ("named", 3, 5, True),
    (None, 3, 5, False), (None, 3, 1, True),
    ("named", None, 7, False), ("named", 3, None, False),
    ("named", None, None, False),
])
@pytest.mark.parametrize("sink_fails", [False, True])
def test_client_cursor_commits_only_after_receiver_accepts_chunk(path, initial, source_offset, rejected, sink_fails):
    from kkrunner.remote.stream import StreamProtocolError
    from kkrunner.targets import LocalTarget
    from kkrunner.targets.contracts import Operation

    async def check():
        options = dict(stdout_path=path, stdout_offset=initial, stderr_offset=13)
        accepted = []

        async def observe(argument, *, emit, **kwargs):
            await emit("out", b"ok", offset=source_offset)
            await emit("terminal", {"state": "finished", "return_code": 0})

        def receive(data, kind):
            assert options["stdout_offset"] == initial
            if sink_fails:
                raise OSError("receiver rejected chunk")
            accepted.append((data, kind))

        from kkrunner.client.output import output_receiver
        call = await LocalTarget().open_call(
            Operation.standalone(observe), None, output_receiver(receive, options),
            submitting=False,
        )
        try:
            if rejected:
                with pytest.raises(StreamProtocolError, match="offset mismatch"):
                    await call.wait()
            else:
                facts = await call.wait()
                assert facts.get("output_error") == ("receiver rejected chunk" if sink_fails else None)
        finally:
            await call.close()
        position = initial if source_offset is None else source_offset
        assert options["stdout_offset"] == (
            initial if rejected or sink_fails or position is None else position + 2
        )
        assert options["stderr_offset"] == 13
        assert accepted == ([] if rejected or sink_fails else [(b"ok", "out")])

    asyncio.run(check())


def test_listener_warning_as_error_does_not_interrupt_other_listeners(caplog):
    import warnings

    seen = []
    observers = OutputObservers()

    def broken(*args):
        raise RuntimeError("listener failed")

    observers.add(broken)
    observers.add(lambda text, kind: seen.append((text, kind)))
    with warnings.catch_warnings():
        warnings.simplefilter("error", OutputObserverWarning)
        observers.emit_bytes(b"first", "out")
        observers.emit_bytes(b"second", "out")
    assert seen == [("first", "out"), ("second", "out")]
    assert "listener failed" in caplog.text
