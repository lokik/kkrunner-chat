import os
from pathlib import Path

import pytest

from kkrunner.support.file_locks import FileLock


def test_nonblocking_file_lock_ownership_and_context_release(tmp_path):
    path = tmp_path / "resource.lock"
    first = FileLock(path)
    contender = FileLock(path)

    # A second owner must not acquire the locked file.
    with first:
        assert not contender.acquire(blocking=False)
        # Releasing an unsuccessful contender must not affect the owner.
        contender.release()
        assert not contender.acquire(blocking=False)
        with pytest.raises(RuntimeError, match="already acquired"):
            first.acquire(blocking=False)

    # Context exit releases the lock; the contender can then acquire it.
    assert contender.acquire(blocking=False)
    contender.release()

    # Explicit release must also make the same resource reacquirable.
    assert first.acquire(blocking=False)
    try:
        assert not contender.acquire(blocking=False)
    finally:
        first.release()
    assert contender.acquire(blocking=False)
    contender.release()


def test_failed_file_lock_acquisition_releases_open_handle(tmp_path, monkeypatch):
    path = tmp_path / "resource.lock"
    lock = FileLock(path)
    opened = []
    original_open = Path.open

    def track_open(self, *args, **kwargs):
        file = original_open(self, *args, **kwargs)
        if self == path:
            opened.append(file)
        return file

    def fail(*args):
        raise OSError("lock operation failed")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", track_open)
        if os.name == "nt":
            import msvcrt
            patch.setattr(msvcrt, "locking", fail)
        else:
            import fcntl
            patch.setattr(fcntl, "flock", fail)
        with pytest.raises(OSError, match="lock operation failed"):
            lock.acquire()
        assert len(opened) == 1 and opened[0].closed

    # Failure leaves no owned handle and the same lock can be acquired again.
    with lock:
        assert not FileLock(path).acquire(blocking=False)
