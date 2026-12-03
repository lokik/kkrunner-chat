
import os
import stat
from pathlib import Path

import pytest


from kkrunner.files import queries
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


@pytest.mark.parametrize("failed_parent", [None, "source", "dest"])
def test_durable_replace_publishes_before_syncing_both_parent_directories(tmp_path, monkeypatch, failed_parent):
    source_dir, destination_dir = tmp_path / "source", tmp_path / "dest"
    source_dir.mkdir()
    destination_dir.mkdir()
    source, destination = source_dir / "file", destination_dir / "file"
    source.write_text("new")
    visited = []

    def sync(directory):
        assert destination.read_text() == "new" and not source.exists()
        visited.append(Path(directory))
        if Path(directory).name == failed_parent:
            raise OSError("directory sync failed")

    monkeypatch.setattr(durability, "fsync_directory", sync)
    if failed_parent is None:
        durability.durable_replace(source, destination)
        assert visited == [destination_dir, source_dir]
    else:
        with pytest.raises(OSError, match="directory sync failed"):
            durability.durable_replace(source, destination)
    assert destination.read_text() == "new"
    assert not source.exists()


@pytest.mark.parametrize("case", ["required", "optional", "barrier-failure"])
def test_durable_unlink_removes_name_before_directory_barrier(tmp_path, monkeypatch, case):
    path = tmp_path / "receipt.json"
    path.write_text("receipt")
    synced = []

    def sync(directory):
        assert not path.exists()
        synced.append(directory)
        if case == "barrier-failure":
            raise FileNotFoundError("directory disappeared")

    monkeypatch.setattr(durability, "fsync_directory", sync)
    if case == "barrier-failure":
        with pytest.raises(FileNotFoundError, match="directory disappeared"):
            durability.durable_unlink(path, missing_ok=True)
    else:
        assert durability.durable_unlink(path, missing_ok=case == "optional")
        if case == "optional":
            assert not durability.durable_unlink(path, missing_ok=True)
        else:
            with pytest.raises(FileNotFoundError):
                durability.durable_unlink(path)
    assert not path.exists()
    assert synced == [tmp_path]


@pytest.mark.parametrize("when", ["before", "during", "fifo"])
def test_capture_synchronizes_only_the_verified_file(tmp_path, monkeypatch, when):
    from kkrunner.files import FileEntry, FileVersion
    from kkrunner.files.availability import capture_members

    path = tmp_path / "output"
    path.write_bytes(b"published")
    previous = FileVersion.capture(path, strict=True)
    replacement = tmp_path / "replacement"
    if when == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("FIFO unavailable")
        os.mkfifo(replacement)
    else:
        replacement.write_bytes(b"published")
    open_file = queries.open_regular_file
    real_fsync = os.fsync
    synced = []

    def synchronize(path, **kwargs):
        if when in ("before", "fifo"):
            replacement.replace(path)
        return open_file(path, **kwargs)

    def fsync(fd):
        synced.append(fd)
        real_fsync(fd)
        if when == "during":
            replacement.replace(path)

    monkeypatch.setattr(queries, "open_regular_file", synchronize)
    monkeypatch.setattr(os, "fsync", fsync)
    entry = FileEntry(path, version=previous, availability_state="available")
    with pytest.raises((OSError, ValueError), match="changed|regular file"):
        capture_members((entry,), sync=True)
    assert entry.version is previous
    assert len(synced) == (1 if when == "during" else 0)


