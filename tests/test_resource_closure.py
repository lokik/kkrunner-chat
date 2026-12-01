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
        self.calls.append(self.name)
        if self.closed:
            return
        self.closed = True
        if self.error is not None:
            raise self.error


@pytest.mark.parametrize("suppress", [False, True])
def test_owned_streams_close_once_and_preserve_first_failure(suppress):
    calls = []
    error = ValueError("broken close")
    already = _Closable("preclosed", calls)
    already.closed = True
    first = _Closable("first", calls, error)
    second = _Closable("second", calls, RuntimeError("another failure"))
    final = _Closable("final", calls)
    resources = (already, first, None, first, second, final)
    if suppress:
        _close_distinct(resources, suppress_errors=True)
    else:
        with pytest.raises(ValueError, match="broken close") as caught:
            _close_distinct(resources)
        assert caught.value is error
    assert first.closed and second.closed and final.closed
    assert [name for name in calls if name != "preclosed"] == ["first", "second", "final"]
