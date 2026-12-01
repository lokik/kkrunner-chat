from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from ._helpers import input_versions
from tests._helpers import execution_configuration, configured_run

from kkrunner import FilePlan
from kkrunner.files import OutputFiles
import os
import stat
from pathlib import Path

import pytest

from ._helpers import save_snapshot

from kkrunner.execution import ExecutionStatus
import kkrunner.files.availability as run_files_module
import kkrunner.runs.records as records_module
import kkrunner.support.durability as durability
from kkrunner.targets import LocalTarget
from kkrunner.files.manifest import FileEntry, FileManifest
from kkrunner.runs.base import RunState
from kkrunner.runs.manager import RunManager
from kkrunner.runs.records import RunStore

pytestmark = pytest.mark.skipif(os.name != "posix", reason="strong directory fsync semantics are currently POSIX-only")


@pytest.mark.parametrize("existing", [False, True])
def test_durable_write_orders_file_fsync_before_publication_and_directory_fsync(tmp_path, monkeypatch, existing):
    path = tmp_path / "state.json"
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
    durability.durable_write_json(path, {"state": "running"})
    preparation = [] if existing else [("fsync", "directory")]
    assert events == preparation + [("fsync", "file"), ("replace", "state.json"), ("fsync", "directory")]
    assert path.read_text() == '{"state": "running"}'
    assert list(tmp_path.iterdir()) == [path]


def test_durable_write_creates_missing_parent_directories(tmp_path):
    path = tmp_path / "state" / "receipts" / "state.json"
    durability.durable_write_json(path, {"state": "running"})
    assert path.read_text() == '{"state": "running"}'


@pytest.mark.parametrize("stage, existing", [
    ("file_fsync", True), ("replace", True),
    ("directory_fsync", True), ("directory_fsync", False),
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


@pytest.mark.parametrize("nested", (False, True))
@pytest.mark.parametrize("already_exists", (False, True))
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


def test_run_store_uses_durable_json_writer(tmp_path, monkeypatch):
    calls = []
    real_write = records_module.durable_write_json

    def tracked_write(path, data, **options):
        calls.append((Path(path), options))
        return real_write(path, data, **options)

    monkeypatch.setattr(records_module, "durable_write_json", tracked_write)
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = RunRecord.new(store=manager.store, directory=tmp_path, metadata={"test": {"task": "SCF"}}, processing_required=True)
    store.save(record)
    assert len(calls) == 1
    assert calls[0][0].name == f"{record.id}.json"
    assert stat.S_IMODE(calls[0][0].stat().st_mode) == 0o600

    # Status polling that changes nothing must not rewrite durable history.
    assert record.update_native(ExecutionStatus(RunState.NEW)) == record
    assert len(calls) == 1
    synced = []
    real_sync = durability.fsync_directory

    def sync(directory):
        synced.append(directory)
        real_sync(directory)

    monkeypatch.setattr(durability, "fsync_directory", sync)
    running = record.update_native(ExecutionStatus(RunState.RUNNING))
    assert len(calls) == 2
    assert synced == [calls[1][0].parent]
    assert running.update_native(ExecutionStatus(RunState.RUNNING)) == running
    assert len(calls) == 2
    assert store.get(record.id) == running


def test_reservation_does_not_sync_application_inputs(tmp_path, monkeypatch):
    input_file = tmp_path / "input.inp"
    input_file.write_text("input")
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = RunRecord.new(store=manager.store,
        directory=tmp_path,
        target=LocalTarget(),
        files=FileManifest(inputs=(FileEntry(local_path=str(input_file)),)),
        metadata={"test": {"task": "SCF"}},
        processing_required=True,
    )
    events = []
    monkeypatch.setattr(run_files_module, "sync_file_data", lambda path, fingerprint: events.append(("sync", Path(path).name)))
    reserved = reserve_submitting(manager, record)
    # Assert the observable persisted state, not the internal method used
    # to publish it. Reserving a pathname must not flush its contents.
    assert reserved.state == RunState.SUBMITTING
    assert store.get(record.id) == reserved
    assert events == []


@pytest.mark.parametrize("durable", [False, True])
def test_file_publication_syncs_outputs_before_durable_record(tmp_path, monkeypatch, durable):
    from kkrunner import MemoryRunStore
    output_file = tmp_path / "output.out"
    output_file.write_text("result")
    store = RunStore(tmp_path / "runs") if durable else MemoryRunStore()
    manager = RunManager(store)
    record = RunRecord.new(store=manager.store,
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(stdout=FileEntry(local_path=str(output_file)))),
        metadata={"test": {"task": "SCF"}},
        processing_required=True,
    )
    store.save(record)
    record = save_snapshot(record, state=RunState.RUNNING)
    events = []
    monkeypatch.setattr(run_files_module, "sync_file_data", lambda path, fingerprint: events.append(("sync", Path(path).name)))
    real_update = store.update

    def tracked_update(current, updater):
        def observe(latest):
            updated = updater(latest)
            if updated.files.outputs.captured_at is not None:
                events.append(("capture", "committed"))
            return updated
        return real_update(current, observe)

    monkeypatch.setattr(store, "update", tracked_update)
    finalized = manager.collect_files(record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)))
    assert finalized.state == RunState.FINISHED
    assert events[0] == (("sync", "output.out") if durable else ("capture", "committed"))
    if durable:
        assert events[1] == ("capture", "committed")
    else:
        assert not any(event[0] == "sync" for event in events)
    assert len(finalized.files.outputs.versions_by_path()) == 1


def test_durable_replace_syncs_both_parent_directories(tmp_path, monkeypatch):
    source_dir = tmp_path / "source"
    destination_dir = tmp_path / "dest"
    source_dir.mkdir()
    destination_dir.mkdir()
    source = source_dir / "file"
    destination = destination_dir / "file"
    source.write_text("new")
    visited = []

    monkeypatch.setattr(durability, "fsync_directory", lambda directory: visited.append(Path(directory)))
    durability.durable_replace(source, destination)
    assert destination.read_text() == "new"
    assert not source.exists()
    assert visited == [destination_dir, source_dir]


@pytest.mark.parametrize("failed_parent", ["source", "dest"])
def test_durable_replace_propagates_directory_sync_error(tmp_path, monkeypatch, failed_parent):
    source_dir, destination_dir = tmp_path / "source", tmp_path / "dest"
    source_dir.mkdir()
    destination_dir.mkdir()
    source, destination = source_dir / "file", destination_dir / "file"
    source.write_text("new")

    def sync(directory):
        if directory.name == failed_parent:
            raise OSError("directory sync failed")

    monkeypatch.setattr(durability, "fsync_directory", sync)
    with pytest.raises(OSError, match="directory sync failed"):
        durability.durable_replace(source, destination)
    assert destination.read_text() == "new"
    assert not source.exists()


def test_private_mode_remains_enforced_with_permissive_umask(tmp_path):
    path = tmp_path / "private.json"
    previous_umask = os.umask(0)
    try:
        durability.durable_write_json(path, {"private": True})
    finally:
        os.umask(previous_umask)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize("tracked", ["untracked", "memory", "disk"])
def test_run_syncs_file_provenance_only_for_durable_history(tmp_path, monkeypatch, tracked):
    import sys

    from kkrunner import ExecutionSpec, MemoryRunStore

    source = tmp_path / "input.txt"
    output = tmp_path / "output.txt"
    source.write_text("input")
    synced = []
    monkeypatch.setattr(run_files_module, "sync_file_data", lambda path, fingerprint: synced.append(Path(path)))
    manager = {
        "untracked": False,
        "memory": RunManager(MemoryRunStore()),
        "disk": RunManager(RunStore(tmp_path / "runs")),
    }[tracked]
    run = configured_run(execution_configuration(), 
        ExecutionSpec(
            (sys.executable, "-c", "print('output')"),
            file_plan=FilePlan(directory=tmp_path, input_files=(source,), output_file=output),
        ),
        tracked=manager,
    )
    assert run.run().return_code == 0
    assert output.read_text() == "output\n"
    assert synced == ([source, output] if tracked == "disk" else [])
    assert len(input_versions(run.record.files)) == 1
    assert len(run.record.files.outputs.versions_by_path()) == 1


@pytest.mark.parametrize("missing_ok", [False, True])
def test_durable_unlink_removes_name_before_directory_barrier(tmp_path, monkeypatch, missing_ok):
    path = tmp_path / "receipt.json"
    path.write_text("receipt")
    synced = []

    def sync(directory):
        assert not path.exists()
        synced.append(directory)

    monkeypatch.setattr(durability, "fsync_directory", sync)
    assert durability.durable_unlink(path, missing_ok=missing_ok)
    assert synced == [tmp_path]
    if missing_ok:
        assert not durability.durable_unlink(path, missing_ok=True)
    else:
        with pytest.raises(FileNotFoundError):
            durability.durable_unlink(path)
    assert synced == [tmp_path]


def test_durable_unlink_propagates_directory_barrier_failure(tmp_path, monkeypatch):
    path = tmp_path / "receipt.json"
    path.touch()

    def fail(directory):
        raise FileNotFoundError("directory disappeared")

    monkeypatch.setattr(durability, "fsync_directory", fail)
    with pytest.raises(FileNotFoundError, match="directory disappeared"):
        durability.durable_unlink(path, missing_ok=True)
    assert not path.exists()


def test_capture_syncs_file_contents_and_each_parent_once(tmp_path, monkeypatch):
    from kkrunner.files.availability import snapshot_paths

    nested = tmp_path / "nested"
    nested.mkdir()
    paths = (tmp_path / "a", tmp_path / "b", nested / "c")
    for path in paths:
        path.write_text(path.name)
    events = []
    monkeypatch.setattr(run_files_module, "sync_file_data",
                        lambda path, fingerprint: events.append(("file", Path(path))))
    monkeypatch.setattr(run_files_module, "fsync_directory",
                        lambda path: events.append(("directory", Path(path))))
    names = dict.fromkeys((*map(str, paths), str(paths[0])))
    versions = snapshot_paths(names, sync=True)
    assert {version.path for version in versions.values()} == set(paths)
    assert events == ([("file", path) for path in sorted(paths)] +
                      [("directory", nested), ("directory", tmp_path)])

    def fail(directory):
        raise OSError("directory sync failed")

    monkeypatch.setattr(run_files_module, "fsync_directory", fail)
    with pytest.raises(OSError, match="directory sync failed"):
        snapshot_paths(dict.fromkeys(names), sync=True)


@pytest.mark.parametrize("when", ["before", "during", "fifo"])
def test_capture_synchronizes_only_the_verified_file(tmp_path, monkeypatch, when):
    from kkrunner.files import FileVersion
    from kkrunner.files.availability import snapshot_paths

    path = tmp_path / "output"
    path.write_bytes(b"published")
    previous = FileVersion.capture(path, require_digest=True)
    replacement = tmp_path / "replacement"
    if when == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("FIFO unavailable")
        os.mkfifo(replacement)
    else:
        replacement.write_bytes(b"published")
    real_sync = run_files_module.sync_file_data
    real_fsync = os.fsync
    synced = []

    def synchronize(path, fingerprint):
        assert fingerprint == previous.fingerprint
        if when in ("before", "fifo"):
            replacement.replace(path)
        real_sync(path, fingerprint)

    def fsync(fd):
        synced.append(fd)
        real_fsync(fd)
        if when == "during":
            replacement.replace(path)

    monkeypatch.setattr(run_files_module, "sync_file_data", synchronize)
    monkeypatch.setattr(os, "fsync", fsync)
    versions = {str(path): previous}
    with pytest.raises((OSError, ValueError), match="changed|regular file"):
        snapshot_paths(versions, sync=True)
    assert versions[str(path)] is previous
    assert len(synced) == (1 if when == "during" else 0)


def test_durable_write_does_not_remove_unowned_temporary_file(tmp_path, monkeypatch):
    from uuid import UUID

    identity = UUID(int=1)
    monkeypatch.setattr(durability, "uuid4", lambda: identity)
    path = tmp_path / "state.json"
    temporary = path.with_name(f".{path.name}.{identity.hex}.tmp")
    temporary.write_text("another writer's data")
    with pytest.raises(FileExistsError):
        durability.durable_write_text(path, "new")
    assert temporary.read_text() == "another writer's data"
    assert not path.exists()


@pytest.mark.parametrize("kind", ["local", "ssh", "old-target"])
def test_store_save_validates_target_once_before_creating_history(tmp_path, monkeypatch, kind):
    from kkrunner.runs import RunRecord
    import kkrunner.targets as targets

    store = RunStore(tmp_path / "runs")
    settings = {"kind": kind}
    if kind != "local":
        settings["host"] = "cluster"
    target = targets.target_from_dict(settings)
    record = RunRecord.new(directory=tmp_path, target=target)
    validate = targets.require_persistable_target
    calls = []

    def checked(target):
        calls.append(target)
        assert not store.directory.exists()
        return validate(target)

    monkeypatch.setattr(targets, "require_persistable_target", checked)
    saved = store.save(record)
    assert calls == [record.execution.target]
    assert store.get(saved.id) == saved


def test_store_rejects_custom_target_even_with_serialization_override(tmp_path):
    from kkrunner.runs import RunRecord

    class CustomTarget(LocalTarget):
        def to_dict(self):
            pytest.fail("A custom target must not encode persistent settings")

    store = RunStore(tmp_path / "runs")
    record = RunRecord.new(directory=tmp_path, target=CustomTarget())
    with pytest.raises(TypeError, match="Persistent runs require"):
        store.save(record)
    assert not store.directory.exists()


def test_reactivation_does_not_move_history_when_record_encoding_fails(tmp_path, monkeypatch):
    from dataclasses import replace
    from kkrunner import RunFileState
    from kkrunner.runs import RunRecord

    store = RunStore(tmp_path / "runs")
    record = store.save(RunRecord.new(directory=tmp_path))
    finished = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE,
                             return_code=0)
    historical = store._path(finished)
    original = historical.read_bytes()

    def fail_encoding(self):
        raise TypeError("cannot encode record")

    monkeypatch.setattr(RunRecord, "to_dict", fail_encoding)
    with pytest.raises(TypeError, match="cannot encode record"):
        store.update(finished, lambda current: replace(current, file_state=RunFileState.COLLECTING))
    assert historical.read_bytes() == original
    assert not (store._active_directory / historical.name).exists()
    assert store.get(finished.id) == finished


@pytest.mark.parametrize("failure", [None, "file", "directory"])
@pytest.mark.parametrize("sync", [False, True])
def test_restored_file_receipts_cross_barriers_before_availability(tmp_path, monkeypatch, failure, sync):
    from kkrunner.client import file_access
    from kkrunner.files import FileVersion

    parent = tmp_path / "implicit" / "nested"
    parent.mkdir(parents=True)
    first = parent / "first"
    second = parent / "second"
    for path in (first, second):
        path.write_text(path.name)
    versions = {str(path): FileVersion.capture(path, require_digest=True)
                for path in (first, second)}
    transfers = {path: ("/remote/" + Path(path).name, version.digest, [path])
                 for path, version in versions.items()}
    events = []

    def download(*args, results, **kwargs):
        results.update(versions)
        return results

    def sync_file(path, fingerprint):
        assert fingerprint == versions[path].fingerprint
        events.append(("file", path))
        if failure == "file" and path == str(first):
            raise OSError("file barrier failed")

    def sync_parent(path):
        events.append(("directory", path))
        if failure == "directory" and path == str(parent.parent):
            raise OSError("directory barrier failed")

    def mark(path, state, message=None, *, version=None):
        events.append(("mark", path, state))
        if state == "available":
            assert version is versions[path]
        else:
            assert "barrier failed" in message

    monkeypatch.setattr(file_access.transport, "get_files", download)
    monkeypatch.setattr(file_access, "sync_file_data", sync_file)
    monkeypatch.setattr(file_access, "fsync_directory", sync_parent)
    file_access.download_result_files(
        LocalTarget(), transfers, source_directory="/remote", destination_directory=tmp_path,
        overwrite=False, mark=mark, best_effort=True, digest=False, sync=sync,
    )
    expected = ([("file", str(first)), ("file", str(second))] +
                [("directory", str(path)) for path in (parent, parent.parent, tmp_path)]) if sync else []
    expected += [("mark", str(first), "failed" if sync and failure else "available"),
                 ("mark", str(second), "failed" if sync and failure == "directory" else "available")]
    assert events == expected



@pytest.mark.parametrize("fail", [False, True])
def test_restored_directories_share_file_publication_barriers(tmp_path, monkeypatch, fail):
    from kkrunner.client import file_access
    from kkrunner.files import FileVersion

    parent = tmp_path / "parent"
    empty = parent / "empty"
    empty.mkdir(parents=True)
    path = parent / "data"
    path.write_text("data")
    version = FileVersion.capture(path)
    events = []

    def download(*args, results, **kwargs):
        results[str(path)] = version

    def sync_directory(directory):
        events.append(directory)
        if fail and directory == str(empty):
            raise OSError("empty directory barrier failed")

    monkeypatch.setattr(file_access.transport, "get_files", download)
    monkeypatch.setattr(file_access, "fsync_directory", sync_directory)
    monkeypatch.setattr(file_access, "sync_file_data", lambda path, fingerprint: None)

    def restore():
        file_access.download_result_files(
            LocalTarget(), {str(path): ("/remote/data", version.digest, [str(path)])},
            source_directory="/remote", destination_directory=tmp_path,
            overwrite=False, best_effort=True, sync=True, directories=(str(empty),),
            mark=lambda path, state, message=None, *, version=None: events.append(state),
        )

    if fail:
        with pytest.raises(OSError, match="empty directory barrier failed"):
            restore()
    else:
        restore()
    assert events == [str(empty), str(parent), str(tmp_path),
                      "failed" if fail else "available", "available"]
