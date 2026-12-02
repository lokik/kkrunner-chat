
import os
import stat
from pathlib import Path

import pytest


from kkrunner.files import queries
import kkrunner.support.durability as durability

pytestmark = pytest.mark.skipif(os.name != "posix", reason="strong directory fsync semantics are currently POSIX-only")


@pytest.mark.parametrize("existing, chmod_supported", [(True, True), (False, True), (False, False)])
def test_durable_write_orders_file_fsync_before_publication_and_directory_fsync(tmp_path, monkeypatch, existing, chmod_supported):
    path = tmp_path / "state.json" if existing else tmp_path / "state" / "receipts" / "state.json"
    if existing:
        path.write_text("old")
    from threading import get_ident

    owner_thread = get_ident()
    events = []
    real_fsync = durability.os.fsync
    real_replace = durability.os.replace

    def tracked_fsync(descriptor):
        kind = "directory" if stat.S_ISDIR(os.fstat(descriptor).st_mode) else "file"
        if get_ident() == owner_thread:
            events.append(("fsync", kind))
        return real_fsync(descriptor)

    def tracked_replace(source, destination):
        if get_ident() == owner_thread:
            events.append(("replace", Path(destination).name))
        return real_replace(source, destination)

    monkeypatch.setattr(durability.os, "fsync", tracked_fsync)
    monkeypatch.setattr(durability.os, "replace", tracked_replace)
    if not chmod_supported:
        def fail_chmod(*args, **kwargs):
            raise OSError("chmod unsupported")
        monkeypatch.setattr(durability.os, "chmod", fail_chmod)
    previous_umask = os.umask(0)
    try:
        durability.durable_write_json(path, {"state": "running"})
    finally:
        os.umask(previous_umask)
    preparation = [] if existing else [("fsync", "directory")] * 2
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert events == preparation + [("fsync", "file"), ("replace", "state.json"), ("fsync", "directory")]
    assert path.read_text() == '{"state": "running"}'
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("stage, existing", [
    ("file_fsync", True), ("replace", True),
    ("directory_fsync", True), ("directory_fsync", False), ("collision", False),
])
def test_durable_write_propagates_failure_at_publication_boundary(tmp_path, monkeypatch, stage, existing):
    path = tmp_path / "state.json"
    if existing:
        path.write_text("old")
    unlink = Path.unlink

    def remove(self, *args, **kwargs):
        if self.parent == tmp_path:
            assert self.exists(), "publication already consumed this name"
        return unlink(self, *args, **kwargs)

    def fail(*args):
        raise OSError(stage + " failed")

    monkeypatch.setattr(Path, "unlink", remove)
    if stage == "collision":
        from uuid import UUID
        identity = UUID(int=1)
        monkeypatch.setattr("uuid.uuid4", lambda: identity)
        temporary = path.with_name(f".{path.name}.{identity.hex}.tmp")
        temporary.write_text("another writer's data")
        with pytest.raises(FileExistsError):
            durability.durable_write_text(path, "new")
        assert temporary.read_text() == "another writer's data" and not path.exists()
        return
    if stage == "file_fsync":
        monkeypatch.setattr(durability.os, "fsync", fail)
    elif stage == "replace":
        monkeypatch.setattr(durability.os, "replace", fail)
    else:
        real_fsync_directory = durability.fsync_directory

        def fail_after_publication(directory):
            if path.exists():
                fail(directory)
            real_fsync_directory(directory)

        monkeypatch.setattr(durability, "fsync_directory", fail_after_publication)
    with pytest.raises(OSError, match=stage + " failed"):
        durability.durable_write_text(path, "new")
    assert path.read_text() == ("new" if stage == "directory_fsync" else "old")
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("already_exists, nested", [(True, False), (False, True), (False, False)])
def test_durable_mkdir_syncs_parent_directory_entries(tmp_path, monkeypatch, already_exists, nested):
    directory = tmp_path / "one"
    if already_exists:
        directory.mkdir()
        target = directory
        expected = [tmp_path]
    elif nested:
        target = directory / "two"
        expected = [tmp_path, directory]
    else:
        target = directory
        expected = [tmp_path]
    synced = []
    monkeypatch.setattr(durability, "fsync_directory", lambda parent: synced.append(Path(parent)))
    durability.durable_mkdir(target)
    assert target.is_dir()
    assert synced == expected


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


