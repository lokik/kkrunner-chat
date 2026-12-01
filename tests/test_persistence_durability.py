from kkrunner import FilePlan
from kkrunner.files import OutputDeclarations
import os
import stat
from pathlib import Path

import pytest

from ._helpers import save_snapshot

from kkrunner.execution import ExecutionStatus
import kkrunner.files.availability as run_files_module
import kkrunner.runs.records as records_module
import kkrunner.support.durability as durability
from kkrunner.client import LocalTarget
from kkrunner.files.manifest import FileEntry, FileManifest
from kkrunner.runs.base import RunState
from kkrunner.runs.manager import RunManager
from kkrunner.runs.records import RunStore

pytestmark = pytest.mark.skipif(os.name != "posix", reason="strong directory fsync semantics are currently POSIX-only")


@pytest.mark.parametrize("overwrite", [True, False])
def test_durable_write_orders_file_fsync_before_publication_and_directory_fsync(tmp_path, monkeypatch, overwrite):
    path = tmp_path / "state.json"
    from threading import get_ident

    owner_thread = get_ident()
    events = []
    real_fsync = durability.os.fsync
    real_replace = durability.os.replace
    real_link = durability.os.link

    def tracked_fsync(descriptor):
        kind = "directory" if stat.S_ISDIR(os.fstat(descriptor).st_mode) else "file"
        if get_ident() == owner_thread:
            events.append(("fsync", kind))
        return real_fsync(descriptor)

    def tracked_replace(source, destination):
        if get_ident() == owner_thread:
            events.append(("replace", Path(destination).name))
        return real_replace(source, destination)

    def tracked_link(source, destination):
        if get_ident() == owner_thread:
            events.append(("link", Path(destination).name))
        return real_link(source, destination)

    monkeypatch.setattr(durability.os, "fsync", tracked_fsync)
    monkeypatch.setattr(durability.os, "replace", tracked_replace)
    monkeypatch.setattr(durability.os, "link", tracked_link)
    assert durability.durable_write_json(path, {"state": "running"}, overwrite=overwrite)
    action = "replace" if overwrite else "link"
    assert events == [("fsync", "file"), (action, "state.json"), ("fsync", "directory")]
    assert list(tmp_path.iterdir()) == [path]


def test_durable_write_no_overwrite_preserves_first_publication(tmp_path):
    path = tmp_path / "receipt.json"
    assert durability.durable_write_json(path, {"state": "finished"}, overwrite=False)
    assert not durability.durable_write_json(path, {"state": "cancelled"}, overwrite=False)
    assert path.read_text() == '{"state": "finished"}'
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("overwrite", [True, False])
def test_durable_write_propagates_directory_barrier_failure(tmp_path, monkeypatch, overwrite):
    path = tmp_path / "state.json"
    if overwrite:
        path.write_text("old")

    def fail_directory_fsync(_directory):
        raise OSError("directory fsync failed")

    monkeypatch.setattr(durability, "fsync_directory", fail_directory_fsync)
    with pytest.raises(OSError, match="directory fsync failed"):
        durability.durable_write_text(path, "new", overwrite=overwrite)
    assert path.read_text() == "new"
    assert not tuple(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize("parents", (False, True))
@pytest.mark.parametrize("already_exists", (False, True))
def test_durable_mkdir_syncs_parent_directory_entries(tmp_path, monkeypatch, already_exists, parents):
    directory = tmp_path / "one"
    if already_exists:
        directory.mkdir()
        target = directory
        expected = [tmp_path]
    elif parents:
        target = directory / "two"
        expected = [tmp_path, directory]
    else:
        target = directory
        expected = [tmp_path]
    synced = []
    monkeypatch.setattr(durability, "fsync_directory", lambda parent: synced.append(Path(parent)))
    durability.durable_mkdir(target, parents=parents, exist_ok=already_exists)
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
    record = manager.new_record(directory=tmp_path, metadata={"test": {"task": "SCF"}}, processing_required=True)
    store.save(record)
    assert len(calls) == 1
    assert calls[0][0].name == f"{record.id}.json"
    assert calls[0][1]["mode"] == 384

    # Status polling that changes nothing must not rewrite durable history.
    assert record.update_native(ExecutionStatus(RunState.NEW)) == record
    assert len(calls) == 1
    running = record.update_native(ExecutionStatus(RunState.RUNNING))
    assert len(calls) == 2
    assert running.update_native(ExecutionStatus(RunState.RUNNING)) == running
    assert len(calls) == 2
    assert store.get(record.id) == running


def test_reservation_does_not_sync_application_inputs(tmp_path, monkeypatch):
    input_file = tmp_path / "input.inp"
    input_file.write_text("input")
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = manager.new_record(
        directory=tmp_path,
        target=LocalTarget(),
        files=FileManifest(inputs=(FileEntry(local_path=str(input_file)),)),
        metadata={"test": {"task": "SCF"}},
        processing_required=True,
    )
    events = []
    monkeypatch.setattr(run_files_module, "sync_file_data", lambda path: events.append(("sync", Path(path).name)))
    reserved = manager.reserve(record)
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
    record = manager.new_record(
        directory=tmp_path,
        files=FileManifest(outputs=OutputDeclarations(stdout=FileEntry(local_path=str(output_file)))),
        metadata={"test": {"task": "SCF"}},
        processing_required=True,
    )
    store.save(record)
    record = save_snapshot(record, state=RunState.RUNNING)
    events = []
    monkeypatch.setattr(run_files_module, "sync_file_data", lambda path: events.append(("sync", Path(path).name)))
    real_update = store.update

    def tracked_update(current, updater):
        def observe(latest):
            updated = updater(latest)
            if updated.files.captured_at is not None:
                events.append(("capture", "committed"))
            return updated
        return real_update(current, observe)

    monkeypatch.setattr(store, "update", tracked_update)
    finalized = manager.complete(record, ExecutionStatus(RunState.FINISHED, return_code=0))
    assert finalized.state == RunState.FINISHED
    assert events[0] == (("sync", "output.out") if durable else ("capture", "committed"))
    if durable:
        assert events[1] == ("capture", "committed")
    else:
        assert not any(event[0] == "sync" for event in events)
    assert len(finalized.files.output_versions) == 1


def test_best_effort_directory_fsync_still_writes_complete_file(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    path.write_text("old")

    def fail_directory_fsync(_directory):
        raise OSError("directory fsync unsupported")

    monkeypatch.setattr(durability, "fsync_directory", fail_directory_fsync)
    durability.durable_write_json(
        path, {"new": True}, mode=0o600, directory_fsync="best_effort"
    )
    assert path.read_text() == '{"new": true}'
    assert not tuple(tmp_path.glob(".*.tmp"))


def test_best_effort_still_propagates_file_fsync_errors(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    path.write_text("old")

    def fail_file_fsync(_descriptor):
        raise OSError("file fsync failed")

    monkeypatch.setattr(durability.os, "fsync", fail_file_fsync)
    with pytest.raises(OSError, match="file fsync failed"):
        durability.durable_write_text(path, "new", directory_fsync="best_effort")
    assert path.read_text() == "old"
    assert not tuple(tmp_path.glob(".*.tmp"))


def test_best_effort_still_propagates_replace_errors(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    path.write_text("old")

    def fail_replace(_source, _destination):
        raise OSError("replace failed")

    monkeypatch.setattr(durability.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        durability.durable_write_text(path, "new", directory_fsync="best_effort")
    assert path.read_text() == "old"
    assert not tuple(tmp_path.glob(".*.tmp"))


def test_invalid_directory_fsync_rejected_without_touching_destination(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("old")
    with pytest.raises(ValueError, match="directory_fsync"):
        durability.durable_write_text(path, "new", directory_fsync="invalid")
    assert path.read_text() == "old"
    assert not tuple(tmp_path.glob(".*.tmp"))


def test_best_effort_replace_ignores_failures_for_both_parent_directories(tmp_path, monkeypatch):
    source_dir = tmp_path / "source"
    destination_dir = tmp_path / "dest"
    source_dir.mkdir()
    destination_dir.mkdir()
    source = source_dir / "file"
    destination = destination_dir / "file"
    source.write_text("new")
    visited = []

    def fail_directory_fsync(directory):
        visited.append(Path(directory))
        raise OSError("directory sync failed")

    monkeypatch.setattr(durability, "fsync_directory", fail_directory_fsync)
    durability.durable_replace(source, destination, directory_fsync="best_effort")
    assert destination.read_text() == "new"
    assert not source.exists()
    assert visited == [destination_dir, source_dir]


def test_private_mode_remains_enforced_with_permissive_umask(tmp_path):
    path = tmp_path / "private.json"
    previous_umask = os.umask(0)
    try:
        durability.durable_write_json(path, {"private": True}, mode=0o600)
    finally:
        os.umask(previous_umask)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize("tracked", ["untracked", "memory", "disk"])
def test_run_syncs_file_provenance_only_for_durable_history(tmp_path, monkeypatch, tracked):
    import sys

    from kkrunner import ExecutionSpec, MemoryRunStore
    from kkrunner.client import ExecutionClient

    source = tmp_path / "input.txt"
    output = tmp_path / "output.txt"
    source.write_text("input")
    synced = []
    monkeypatch.setattr(run_files_module, "sync_file_data", lambda path: synced.append(Path(path)))
    manager = {
        "untracked": False,
        "memory": RunManager(MemoryRunStore()),
        "disk": RunManager(RunStore(tmp_path / "runs")),
    }[tracked]
    run = ExecutionClient().create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print('output')"),
            file_plan=FilePlan(directory=tmp_path, input_files=(source,), output_file=output),
        ),
        tracked=manager,
    )
    assert run.run().return_code == 0
    assert output.read_text() == "output\n"
    assert synced == ([source, output] if tracked == "disk" else [])
    assert len(run.files.input_versions) == 1
    assert len(run.files.output_versions) == 1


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
                        lambda path: events.append(("file", Path(path))))
    monkeypatch.setattr(run_files_module, "fsync_directory",
                        lambda path: events.append(("directory", Path(path))))
    names = tuple(map(str, paths)) + (str(paths[0]),)
    versions = snapshot_paths(names, sync=True)
    assert {version.path for version in versions.values()} == set(paths)
    assert events == ([("file", path) for path in sorted(paths)] +
                      [("directory", tmp_path), ("directory", nested)])

    def fail(directory):
        raise OSError("directory sync failed")

    monkeypatch.setattr(run_files_module, "fsync_directory", fail)
    with pytest.raises(OSError, match="directory sync failed"):
        snapshot_paths(names, sync=True)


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


@pytest.mark.parametrize("overwrite", [True, False])
def test_durable_write_does_not_clean_consumed_temporary_name_on_barrier_failure(tmp_path, monkeypatch, overwrite):
    path = tmp_path / "state.json"
    unlink = Path.unlink

    def remove(self, *args, **kwargs):
        if self.parent == tmp_path:
            assert self.exists(), "publication already consumed this name"
        return unlink(self, *args, **kwargs)

    def fail_directory(_directory):
        raise OSError("directory barrier failed")

    monkeypatch.setattr(Path, "unlink", remove)
    monkeypatch.setattr(durability, "fsync_directory", fail_directory)
    with pytest.raises(OSError, match="directory barrier failed"):
        durability.durable_write_text(path, "new", overwrite=overwrite)
    assert path.read_text() == "new"
    assert list(tmp_path.iterdir()) == [path]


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
