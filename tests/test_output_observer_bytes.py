"""Byte-output decoding and delivery for local, remote and PSI/J execution."""

from tests._helpers import native_run


import pytest

from kkrunner.backends.config import BackendConfig
from kkrunner.client.output import OutputObserverWarning
from kkrunner.client.backend_execution import ExecutionBinding
from kkrunner.targets import LocalTarget
from kkrunner.backends import DirectBackend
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
    job = native_run(ExecutionBinding(BackendConfig("direct"), LocalTarget()), detached=True)
    job.add_output_listener(lambda text, stream: received.append((text, stream)))
    job._observed_output(b"message:\xff", kind)
    job._observed_output(b"", kind)
    assert received == [("message:�", kind)]


def test_observed_output_without_file_sink_decodes_bytes():
    received = []
    job = native_run(ExecutionBinding(BackendConfig("direct"), LocalTarget()), detached=True)
    job.add_output_listener(lambda text, kind: received.append((text, kind)))
    job._observed_output("výstup".encode("utf8"), "out")
    assert received == [("výstup", "out")]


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
    assert observers.has_listeners
    observers.remove(kept)
    assert not observers.has_listeners
    observers.emit_bytes(b"second", "out")
    assert received == [("first", "out")]


def test_incremental_decoder_is_created_only_for_new_stream(monkeypatch):
    import codecs

    factory = codecs.getincrementaldecoder("utf8")
    created = []

    def make_decoder(encoding):
        assert encoding == "utf8"

        def create(**kwargs):
            created.append(encoding)
            return factory(**kwargs)

        return create

    monkeypatch.setattr(codecs, "getincrementaldecoder", make_decoder)
    received = []
    observers = OutputObservers()
    listener = lambda text, kind: received.append((text, kind))
    observers.emit_bytes(b"ignored", "out")
    assert not created

    observers.add(listener)
    observers.emit_bytes(b"\xc5", "out")
    observers.emit_bytes(b"error", "err")
    observers.emit_bytes(b"\x99", "out")
    observers.emit_bytes(b"!", "out")
    assert received == [("error", "err"), ("ř", "out"), ("!", "out")]
    assert len(created) == 2

    observers.remove(listener)
    observers.add(listener)
    observers.emit_bytes(b"new", "out")
    assert received[-1] == ("new", "out")
    assert len(created) == 3


@pytest.mark.parametrize("leave", ["remove", "fail", "stop"])
def test_subscription_updates_on_listener_changes_not_output_chunks(leave, monkeypatch):
    import asyncio
    from kkrunner.client.contracts import OutputSubscription

    async def exercise():
        job = native_run(ExecutionBinding(BackendConfig("direct"), LocalTarget()), detached=True)
        subscription = job._output_requested = OutputSubscription(lambda: job._has_output_listeners)
        changes = []
        original_notify = subscription.notify

        def notify():
            changes.append(subscription.enabled)
            original_notify()

        monkeypatch.setattr(subscription, "notify", notify)

        def listener(text, kind):
            if text == "last":
                if leave == "remove":
                    job.remove_output_listener(listener)
                elif leave == "fail":
                    raise RuntimeError("listener failed")
                else:
                    job.stop_observation()

        job.add_output_listener(listener)
        assert changes == [True]
        job._observed_output(b"first", "out")
        job._observed_output(b"second", "err")
        assert changes == [True]
        if leave == "fail":
            with pytest.warns(OutputObserverWarning, match="listener failed"):
                job._observed_output(b"last", "out")
        else:
            job._observed_output(b"last", "out")
        assert changes == [True, False]
        assert not subscription.enabled
        job._observed_output(b"ignored", "out")
        assert changes == [True, False]

    from kkrunner.support.client_loop import run_on_client_loop_sync

    run_on_client_loop_sync(exercise)


def test_foreign_thread_subscription_tracks_only_first_and_last_listener():
    import asyncio
    from kkrunner.client.contracts import OutputSubscription

    async def exercise():
        job = native_run(ExecutionBinding(BackendConfig("direct"), LocalTarget()), detached=True)
        subscription = job._output_requested = OutputSubscription(lambda: job._has_output_listeners)
        changes = []

        def listener(text, kind):
            pass

        def other(text, kind):
            pass

        original_notify = subscription.notify

        def record():
            changes.append(subscription.enabled)
            original_notify()

        subscription.notify = record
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
        assert changes == [True, False]
        assert subscription._waiting is None

    from kkrunner.support.client_loop import run_on_client_loop_sync

    run_on_client_loop_sync(exercise)


def test_output_delivery_reuses_registration_snapshot(monkeypatch):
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
    original_emit = observers._emit
    snapshots = []

    def emit(text, kind, listeners):
        assert listeners is observers._listeners
        snapshots.append(listeners)
        original_emit(text, kind, listeners)

    monkeypatch.setattr(observers, "_emit", emit)
    observers.emit_bytes(b"one", "out")
    observers.emit_bytes(b"two", "out")
    observers.emit_bytes(b"three", "out")
    assert received == [
        ("first", "one"), ("second", "one"),
        ("second", "two"), ("third", "two"),
        ("second", "three"), ("third", "three"),
    ]
    assert snapshots[0] is not snapshots[1]
    assert snapshots[1] is snapshots[2]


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
    assert not observers.has_listeners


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
