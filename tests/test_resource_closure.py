"""Shared close semantics for execution-owned streams."""

import pytest

from kkrunner.files.streams import _close_distinct


class _Closable:
    def __init__(self, name, calls, error=None):
        self.name = name
        self.calls = calls
        self.error = error
        self.closed = False

    def close(self):
        if self.closed:
            return
        self.calls.append(self.name)
        self.closed = True
        if self.error is not None:
            raise self.error


def test_owned_streams_close_attempts_all_and_preserves_first_failure():
    calls = []
    error = ValueError("broken close")
    first = _Closable("first", calls, error)
    second = _Closable("second", calls)
    with pytest.raises(ValueError, match="broken close") as caught:
        _close_distinct((first, first, second))
    assert caught.value is error
    assert first.closed and second.closed
    assert calls == ["first", "second"]


def test_owned_streams_can_suppress_close_errors_with_preclosed_resources():
    calls = []
    already = _Closable("preclosed", calls)
    already.closed = True
    failure = _Closable("failure", calls, RuntimeError("ignored"))
    final = _Closable("final", calls)
    _close_distinct((already, failure, final), suppress_errors=True)
    assert calls == ["failure", "final"]
    assert failure.closed and final.closed
