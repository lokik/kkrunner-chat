
import os
import stat
from pathlib import Path

import pytest


import kkrunner.support.durability as durability

pytestmark = pytest.mark.skipif(os.name != "posix", reason="strong directory fsync semantics are currently POSIX-only")


@pytest.mark.parametrize("parents, failure", [
    (0, None), (1, None), (2, None), (2, "chmod"),
    (0, "file_fsync"), (0, "replace"), (0, "directory_fsync"),
    (1, "directory_fsync"), (1, "collision"),
])
def test_durable_write_orders_barriers_and_preserves_last_publication(tmp_path, monkeypatch, parents, failure):
    from threading import get_ident
    from uuid import UUID

    path = (tmp_path / "state" / "receipts" if parents == 2 else tmp_path / "state" if parents else tmp_path) / "state.json"
    if not parents:
        path.write_text("old")
    owner, events = get_ident(), []
    real_fsync, real_replace, unlink = os.fsync, os.replace, Path.unlink

    def fail(stage):
        if failure == stage:
            raise OSError(stage + " failed")

    def sync(fd):
        if get_ident() == owner:
            directory = stat.S_ISDIR(os.fstat(fd).st_mode)
            events.append(("fsync", "directory" if directory else "file"))
            if not directory or path.exists():
                fail("directory_fsync" if directory else "file_fsync")
        return real_fsync(fd)

    def replace(source, destination):
        if get_ident() == owner:
            events.append(("replace", Path(destination).name))
            fail("replace")
        return real_replace(source, destination)

    def remove(self, *args, **kwargs):
        if self.parent == path.parent:
            assert self.exists(), "publication already consumed this name"
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(Path, "unlink", remove)
    if failure == "chmod":
        monkeypatch.setattr(os, "chmod", lambda *a, **k: fail("chmod"))
    if failure == "collision":
        path.parent.mkdir()
        monkeypatch.setattr("uuid.uuid4", lambda: UUID(int=1))
        temporary = path.with_name(f".{path.name}.{UUID(int=1).hex}.tmp")
        temporary.write_text("another writer's data")
        with pytest.raises(FileExistsError):
            durability.durable_write_text(path, "new")
        assert temporary.read_text() == "another writer's data" and not path.exists()
        return

    from contextlib import nullcontext
    failed = failure not in (None, "chmod")
    previous_umask = os.umask(0)
    try:
        with pytest.raises(OSError, match=failure + " failed") if failed else nullcontext():
            durability.durable_write_json(path, {"state": "running"})
    finally:
        os.umask(previous_umask)
    steps = [("fsync", "directory")] * parents + [
        ("fsync", "file"), ("replace", "state.json"), ("fsync", "directory")]
    assert events == (steps[:1] if failure == "file_fsync" else steps[:2] if failure == "replace" else steps)
    published = failure not in ("file_fsync", "replace")
    assert path.read_text() == ('{"state": "running"}' if published else "old")
    assert list(path.parent.iterdir()) == [path]
    if published:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    if not failed:
        events.clear()
        durability.durable_mkdir(path.parent)
        assert events == [("fsync", "directory")]


@pytest.mark.parametrize("operation, failure", [
    ("replace", None), ("replace", "source"), ("replace", "dest"),
    ("unlink", None), ("unlink_optional", None), ("unlink_optional", "source"),
])
def test_namespace_change_precedes_directory_barrier(tmp_path, monkeypatch, operation, failure):
    from tests._helpers import paired_directories

    replacing = operation == "replace"
    source_dir, destination_dir = paired_directories(tmp_path, ("source", "dest"))
    source, destination = source_dir / "file", destination_dir / "file"
    source.write_text("new")
    visited = []

    def sync(directory):
        assert not source.exists()
        if replacing:
            assert destination.read_text() == "new"
        visited.append(Path(directory))
        if Path(directory).name == failure:
            raise OSError("directory sync failed") if replacing else FileNotFoundError("directory disappeared")

    monkeypatch.setattr(durability, "fsync_directory", sync)
    def change():
        return (durability.durable_replace(source, destination) if replacing
                else durability.durable_unlink(source, missing_ok=operation == "unlink_optional"))

    if failure:
        with pytest.raises(OSError if replacing else FileNotFoundError,
                           match="directory sync failed" if replacing else "directory disappeared"):
            change()
    elif replacing:
        change()
    else:
        assert change()
        if operation == "unlink_optional":
            assert not change()
        else:
            with pytest.raises(FileNotFoundError):
                change()
    assert not source.exists()
    if replacing:
        assert destination.read_text() == "new"
    assert visited == ([destination_dir] if failure == "dest" else
                       [destination_dir, source_dir] if replacing else [source_dir])
