"""Byte-output decoding and delivery for local, remote and PSI/J execution."""

import asyncio

import pytest

from kkrunner.client.output import OutputObserverWarning
from kkrunner.client.output import OutputObservers


@pytest.mark.parametrize("warning_as_error", [False, True])
def test_observers_decode_independent_channels_and_isolate_listener_changes(warning_as_error, caplog):
    import warnings

    received = []
    observers = OutputObservers()

    def broken(text, kind):
        raise RuntimeError("listener failed")

    def first(text, kind):
        received.append(("first", text, kind))
        observers.remove(first)
        observers.remove(first)
        observers.add(third)

    def second(text, kind):
        received.append(("second", text, kind))

    def third(text, kind):
        received.append(("third", text, kind))

    observers.add(broken)
    observers.add(first)
    observers.add(second)
    observers.add(second)
    observers.remove(second)

    def deliver():
        for data, kind in ((b"", "out"), (b"bad:\xff", "err"), (b"out:\xe2", "out"),
                           (b"err:\xc5", "err"), (b"\x82\xac", "out")):
            observers.emit_bytes(data, kind)
        observers.finish_bytes()
        observers.finish_bytes()

    if warning_as_error:
        with warnings.catch_warnings():
            warnings.simplefilter("error", OutputObserverWarning)
            deliver()
        assert "listener failed" in caplog.text
    else:
        with pytest.warns(OutputObserverWarning, match="listener failed") as caught:
            deliver()
        assert len(caught) == 1
    assert received == [
        ("first", "bad:�", "err"), ("second", "bad:�", "err"),
        *((listener, text, kind) for text, kind in (("out:", "out"), ("err:", "err"), ("€", "out"), ("�", "err"))
          for listener in ("second", "third")),
    ]
    received.clear()
    observers.emit_bytes(b"\xc5", "out")
    observers.remove(second)
    observers.remove(third)
    observers.emit_bytes(b"ignored", "out")
    observers.add(second)
    observers.emit_bytes(b"new", "out")
    assert received == [("second", "new", "out")]


@pytest.mark.parametrize("path, initial, source_offset, rejected", [
    ("named", 3, 3, False), ("named", 3, 5, True),
    (None, 3, 5, False), (None, 3, 1, True),
    ("named", None, 7, False), ("named", 3, None, False),
    ("named", None, None, False),
])
def test_client_cursor_commits_only_after_receiver_accepts_chunk(path, initial, source_offset, rejected):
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
            accepted.append((data, kind))

        from kkrunner.client.output import output_receiver
        call = await LocalTarget().open_call(
            Operation.standalone(observe), None, output_receiver(receive, options),
            submitting=False,
        )
        try:
            status, delivery = await call.wait()
            assert status.state.value == "finished" and status.return_code == 0
            assert delivery.get("output_error") == (
                "Output offset mismatch" if rejected else None
            )
        finally:
            await call.close()
        position = initial if source_offset is None else source_offset
        assert options["stdout_offset"] == (
            initial if rejected or position is None else position + 2
        )
        assert options["stderr_offset"] == 13
        assert accepted == ([] if rejected else [(b"ok", "out")])

    asyncio.run(check())
