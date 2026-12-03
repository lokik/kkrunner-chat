"""Live snapshots do not disturb run files or historical state."""

import sys
from kkrunner.runs.records import RunRecord
from kkrunner.execution import ExecutionStatus
from tests._helpers import named_outputs, ordinary_outputs, forbidden as forbidden_operation
from tests._helpers import capture_output_fixture

from dataclasses import replace

from pathlib import Path

import pytest

from kkrunner import RunState, RunStore
from kkrunner.targets import LocalTarget, SshTarget
from kkrunner.client.file_access import snapshot_file
from kkrunner.backends.config import BackendConfig
from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping
from kkrunner.files import transport as file_transport, OutputFiles
from kkrunner.runs import RunManager

from .transfer_helpers import LoopbackSshTransport


@pytest.fixture(autouse=True)
def loopback_remote_snapshots(monkeypatch):
    # Exercise the actual SSH snapshot command without an external daemon.
    monkeypatch.setattr(SshTarget, "_command", LoopbackSshTransport._command)

    monkeypatch.setattr(file_transport, "query_target_files", forbidden_operation("A snapshot must not perform a separate metadata query"))


def running_run(tmp_path, remote, shared, name, source_name):
    local = tmp_path / "local[1]" / "job"
    target = tmp_path / "remote[1]" / "job"
    local.mkdir(parents=True)
    if remote:
        target.mkdir(parents=True)
        transport = SshTarget("loopback")
        mapping = FileMapping(str(local.parent), str(target.parent), shared_filesystem=shared)
    else:
        transport = LocalTarget()
        mapping = None
    manager = RunManager(RunStore(tmp_path / "history"))
    files = FileManifest(
        outputs=OutputFiles(declarations=(FileEntry(local / name, target / source_name if remote else None),), caches=(FileEntry(str(local / "cache.bin"), str(target / "cache.bin") if remote else None),)),
        input_declarations=(FileEntry(str(local / "input.dat"), str(target / "input.dat") if remote else None),),
        mapping=mapping)
    record = RunRecord.new(store=manager.store,
        directory=local, remote_directory=str(target) if remote else None,
        target=transport, backend=BackendConfig("kkrunner"), files=files,
    )
    record = manager.store.save(replace(record, state=RunState.RUNNING, execution=record.execution.submitted("job-123")))
    return manager, record, local, target if remote else local


@pytest.mark.parametrize("remote, shared, tracked, explicit", [
    (False, False, False, True), (False, False, True, True),
    *((True, shared, True, explicit) for shared in (False, True) for explicit in (False, True)),
])
def test_snapshot_growing_output_preserves_canonical_files_and_record(tmp_path, remote, shared, tracked, explicit, monkeypatch):
    literal = remote and not shared and explicit
    name = "result[1].dat" if literal else "result.dat"
    source_name = "renamed.dat" if literal else name
    manager, run, local, source_root = running_run(tmp_path, remote, shared, name, source_name)
    saved = run
    if not tracked:
        run = RunRecord.new(directory=local, files=FileManifest.from_declarations(directory=local, output_file="result.dat"))
        (local / "result.dat").write_bytes(b"stale output")
        with pytest.raises(RuntimeError, match="not been submitted"):
            snapshot_file(run, name)
        run = run.update_native(ExecutionStatus(RunState.RUNNING), backend_id="native")
    if remote:
        run = replace(run, execution=replace(run.execution, backend=BackendConfig("removed-backend")))
        assert not run.execution.available
        if not explicit:
            entry = replace(ordinary_outputs(run.files.outputs)[0], remote_path=None)
            run = replace(run, files=replace(run.files, outputs=OutputFiles(declarations=(entry,))))

    unexpected = forbidden_operation("A snapshot must not resolve or observe the execution again")

    map_local = FileMapping.map_local
    monkeypatch.setattr(FileMapping, "resolve", unexpected)
    if explicit or shared or not remote:
        monkeypatch.setattr(FileMapping, "map_local", unexpected)
    if not remote or shared:
        source_root = local
        target_type = type(run.execution.target)
        monkeypatch.setattr(target_type, "call", unexpected)
        monkeypatch.setattr(target_type, "call_stream", unexpected)

    source = source_root / source_name
    outside = tmp_path / "outside.dat"
    outside.write_bytes(b"outside")
    local_source = local / name
    if remote:
        local_source.symlink_to(outside)
        with pytest.raises(ValueError, match="outside mapped root"):
            snapshot_file(run, name)
        local_source.unlink()
        if not shared:
            local_source.write_bytes(b"local decoy")
    payload = b"partial\x00line\n" * 100000
    source.write_bytes(payload)
    destination = tmp_path / "observed.bin"
    destination.write_bytes(b"old snapshot")
    entry = ordinary_outputs(run.files.outputs)[0] if tracked else run.files.outputs.stdout
    assert snapshot_file(run, entry) == payload
    assert snapshot_file(run, name, destination=destination) == destination
    assert destination.read_bytes() == source.read_bytes() == payload
    if remote and not shared:
        assert local_source.read_bytes() == b"local decoy"
        local_source.unlink()
    source.write_bytes(b"partial\x00more")
    assert snapshot_file(run, name) == b"partial\x00more"
    assert destination.read_bytes() == payload
    if literal:
        from kkrunner.files.snapshots import check_destination

        def mapped(filename, **kwargs):
            return FileEntry(local / filename, source_root / filename, **kwargs)

        stream = mapped("stdout[1].log")
        tree = FileEntry(local / "tree[1]", source_root / "renamed-tree", kind="tree")
        inputs = mapped("TAUDIR", kind="directory")
        (source_root / "renamed-tree").mkdir()
        (source_root / "renamed-tree/child[2].dat").write_bytes(b"tree member")
        actual = local / "actual.bin"
        actual.write_bytes(b"local original")
        local_source.symlink_to(actual)
        (source_root / "nested/deep").mkdir(parents=True)
        for filename, data in {"result[1].dat": b"derived decoy", "result1.dat": b"unrelated",
                "cache.bin": b"cache", "stdout[1].log": b"stream", "stdout1.log": b"unrelated",
                "nested/deep/one.dat": b"nested member"}.items():
            (source_root / filename).write_bytes(data)
        run = replace(run, files=replace(run.files, input_declarations=(mapped("input.inp"), inputs),
            outputs=named_outputs((mapped("*.dat", kind="pattern"), mapped("nested/**/*.dat", kind="pattern"), entry),
                caches=(*run.files.outputs.caches, tree), stdout=stream,
                uncollected=(mapped("ignored*.dat", kind="pattern"),))))
        for filename in ("ignored-one.dat", "unknown.txt"):
            with pytest.raises(ValueError, match="not a declared"):
                snapshot_file(run, filename)
        assert snapshot_file(run, name) == b"partial\x00more"
        for filename, expected in (("stdout[1].log", b"stream"), ("cache.bin", b"cache")):
            assert snapshot_file(run, filename) == expected
        with monkeypatch.context() as patch:
            patch.setattr(FileMapping, "map_local", map_local)
            assert snapshot_file(run, "nested/deep/one.dat") == b"nested member"
        for forbidden in (actual, local_source, Path(stream.local_path), Path(tree.local_path), local / "input.inp",
                          local / "tree[1]/.hidden/data", local / "TAUDIR/file.dat", local / "TAUDIR/.hidden/file.dat"):
            with pytest.raises(ValueError, match="overlaps"):
                snapshot_file(run, entry, destination=forbidden)
        for allowed in (local / "stdout1.log", local / "tree1/data", local / "tree[2]/data", local / "other"):
            assert check_destination(run.files, local_source, allowed) == allowed
        assert snapshot_file(run, "tree[1]/child[2].dat") == b"tree member"
        frozen = replace(run, files=run.files.with_outputs(OutputFiles(declarations=None,
            members=(replace(tree, kind="directory"),))))
        with pytest.raises(ValueError, match="not a wildcard|not a declared"):
            snapshot_file(frozen, "tree[1]/child[2].dat")
        assert actual.read_bytes() == b"local original"
        local_source.unlink()
    if not tracked:
        historical = replace(run.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)),
            files=capture_output_fixture(run.files),
            execution=replace(run.execution, backend=BackendConfig("removed-backend"), backend_id=None))
        assert snapshot_file(historical, "result.dat") == b"partial\x00more"
    for failure in ("missing", "directory"):
        if failure == "missing":
            source.unlink()
        else:
            source.mkdir()
        with pytest.raises(OSError if failure == "missing" or (remote and not shared) else ValueError):
            snapshot_file(run, name, destination=destination)
        assert destination.read_bytes() == payload
        assert not list(tmp_path.glob(".*.tmp"))
    if remote and not shared:
        assert not local_source.exists()
        source.rmdir()
        source.symlink_to(outside)
        with pytest.raises(OSError, match="outside mapped root"):
            snapshot_file(run, name, destination=destination)
        entry = replace(entry, remote_path=str(outside))
        escaped = replace(run, files=replace(run.files, outputs=OutputFiles(declarations=(entry,))))
        with pytest.raises(OSError, match="outside mapped root"):
            snapshot_file(escaped, name, destination=destination)
        assert destination.read_bytes() == payload
        unmapped = replace(run, files=replace(run.files, mapping=None))
        monkeypatch.setattr(file_transport, "snapshot_file", unexpected)
        monkeypatch.setattr(SshTarget, "resolve_path", unexpected)
        with pytest.raises(ValueError, match="requires a committed file mapping"):
            snapshot_file(unmapped, name)
    assert manager.store.get(saved.id) == saved
    if shared:
        source.rmdir()
        source.write_bytes(b"shared result")
        alias = tmp_path / "alias"
        alias.symlink_to(local.parent, target_is_directory=True)
        alias_source = alias / local.name / source.name
        aliased = replace(run, files=replace(run.files, outputs=OutputFiles(declarations=(
            replace(entry, local_path=str(alias_source)),))))
        assert snapshot_file(aliased, alias_source) == b"shared result"
        assert snapshot_file(aliased, alias_source, destination=destination) == destination
        assert destination.read_bytes() == b"shared result"
        root = local.parent
        moved = tmp_path / "moved"
        root.rename(moved)
        root.symlink_to(moved, target_is_directory=True)
        with pytest.raises(ValueError, match="Recorded local root is no longer canonical"):
            snapshot_file(aliased, alias_source)
    if not tracked:
        assert run.store is None and manager.store.runs() == (saved,)

