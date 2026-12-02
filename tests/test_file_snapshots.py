"""Live snapshots do not disturb run files or historical state."""

import sys
from kkrunner.runs.records import RunRecord
from kkrunner.execution import ExecutionStatus
from tests._helpers import named_outputs, ordinary_outputs
from tests._helpers import execution_configuration, configured_run, capture_output_fixture

from dataclasses import replace

from pathlib import Path

import pytest

from kkrunner import RunFileState, RunState, RunStore
from kkrunner.targets import LocalTarget, SshTarget
from kkrunner.client.file_access import snapshot_file
from kkrunner.backends import SupervisedBackend
from kkrunner.backends.config import BackendConfig
from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping
from kkrunner.files import transport as file_transport, OutputFiles
from kkrunner.runs import RunManager

from .transfer_helpers import LoopbackSshTransport as _LoopbackSshTransport


@pytest.fixture(autouse=True)
def loopback_remote_snapshots(monkeypatch):
    # Exercise the actual SSH snapshot command without an external daemon.
    monkeypatch.setattr(SshTarget, "_command", _LoopbackSshTransport._command)

    def unexpected_query(self, *args, **kwargs):
        pytest.fail("A snapshot must not perform a separate metadata query")

    monkeypatch.setattr(file_transport, "query_target_files", unexpected_query)


def running_run(tmp_path, remote=False, output="result.dat", *, output_kind="file",
                shared=False, root_suffix=""):
    local = tmp_path / ("local" + root_suffix) / "job"
    target = tmp_path / ("remote" + root_suffix) / "job"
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
        outputs=OutputFiles(declarations=(FileEntry(str(local / output), str(target / output) if remote else None, kind=output_kind),), caches=(FileEntry(str(local / "cache.bin"), str(target / "cache.bin") if remote else None),)),
        input_declarations=(FileEntry(str(local / "input.dat"), str(target / "input.dat") if remote else None),),
        mapping=mapping)
    record = RunRecord.new(store=manager.store,
        directory=local, remote_directory=str(target) if remote else None,
        target=transport, backend=BackendConfig("kkrunner"), files=files,
    )
    record = replace(record, state=RunState.RUNNING, execution=record.execution.submitted("job-123"))
    manager.store.save(record)
    return manager, record, local, target if remote else local


@pytest.mark.parametrize("remote, shared, tracked", [(False, False, False), (False, False, True), (True, False, True), (True, True, True)])
def test_snapshot_growing_output_preserves_canonical_files_and_record(tmp_path, remote, shared, tracked, monkeypatch):
    manager, run, local, source_root = running_run(tmp_path, remote, shared=shared)
    saved = run
    if not tracked:
        run = RunRecord.new(directory=local, files=FileManifest.from_declarations(directory=local, output_file="result.dat"))
        (local / "result.dat").write_bytes(b"stale output")
        with pytest.raises(RuntimeError, match="not been submitted"):
            snapshot_file(run, "result.dat")
        run = run.update_native(ExecutionStatus(RunState.RUNNING), backend_id="native")
    if remote:
        run = replace(run, execution=replace(run.execution, backend=BackendConfig("removed-backend")))
        assert not run.execution.available

    def unexpected(*args, **kwargs):
        pytest.fail("A snapshot must not resolve or observe the execution again")

    monkeypatch.setattr(FileMapping, "resolve", unexpected)
    monkeypatch.setattr(FileMapping, "map_local", unexpected)
    if not remote or shared:
        source_root = local
        target_type = type(run.execution.target)
        monkeypatch.setattr(target_type, "call", unexpected)
        monkeypatch.setattr(target_type, "call_stream", unexpected)

    source = source_root / "result.dat"
    payload = b"partial\x00line\n" * 100000
    source.write_bytes(payload)
    destination = tmp_path / "observed.bin"
    destination.write_bytes(b"old snapshot")
    entry = ordinary_outputs(run.files.outputs)[0] if tracked else run.files.outputs.stdout
    assert snapshot_file(run, entry) == payload
    assert snapshot_file(run, "result.dat", destination=destination) == destination
    assert destination.read_bytes() == source.read_bytes() == payload
    source.write_bytes(b"partial\x00more")
    assert snapshot_file(run, "result.dat") == b"partial\x00more"
    assert destination.read_bytes() == payload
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
            snapshot_file(run, "result.dat", destination=destination)
        assert destination.read_bytes() == payload
        assert not list(tmp_path.glob(".*.tmp"))
    if remote and not shared:
        assert not (local / "result.dat").exists()
        unmapped = replace(run, files=replace(run.files, mapping=None))
        monkeypatch.setattr(file_transport, "snapshot_file", unexpected)
        monkeypatch.setattr(SshTarget, "resolve_path", unexpected)
        with pytest.raises(ValueError, match="requires a committed file mapping"):
            snapshot_file(unmapped, "result.dat")
    assert manager.store.get(saved.id) == saved
    if not tracked:
        assert run.store is None and manager.store.runs() == (saved,)


@pytest.mark.parametrize("shared, explicit_remote", [(False, False), (False, True), (True, True)])
def test_snapshot_respects_mapped_root(tmp_path, shared, explicit_remote):
    manager, run, local, _ = running_run(tmp_path, remote=True, shared=shared)

    outside = tmp_path / "outside.dat"
    outside.write_bytes(b"outside")
    source = local / "result.dat"
    source.symlink_to(outside)
    entry = ordinary_outputs(run.files.outputs)[0]
    if not explicit_remote:
        entry = replace(entry, remote_path=None)
    files = replace(run.files, outputs=OutputFiles(declarations=(entry,)))
    run = manager.store._update(run, lambda latest: replace(latest, files=files))
    with pytest.raises(ValueError, match="outside mapped root"):
        snapshot_file(run, "result.dat")
    source.unlink()
    source.write_bytes(b"shared result")
    if not shared:
        Path(run.execution.directory.remote, "result.dat").write_bytes(b"remote result")
    assert snapshot_file(run, "result.dat") == (b"shared result" if shared else b"remote result")
    if not shared:
        destination = tmp_path / "snapshot"
        destination.write_bytes(b"previous")
        remote = Path(run.execution.directory.remote) / "result.dat"
        remote.unlink()
        remote.symlink_to(outside)
        with pytest.raises(OSError, match="outside mapped root"):
            snapshot_file(run, "result.dat", destination=destination)
        entry = replace(entry, remote_path=str(outside))
        run = manager.store._update(run, lambda latest: replace(
            latest, files=replace(latest.files, outputs=OutputFiles(declarations=(entry,)))))
        with pytest.raises(OSError, match="outside mapped root"):
            snapshot_file(run, "result.dat", destination=destination)
        assert destination.read_bytes() == b"previous"
    else:
        alias = tmp_path / "alias"
        alias.symlink_to(local.parent, target_is_directory=True)
        alias_source = alias / local.name / source.name
        files = replace(
            run.files, outputs=replace(run.files.outputs, declarations=(
                replace(ordinary_outputs(run.files.outputs)[0], local_path=str(alias_source)),
            )),
        )
        run = manager.store._update(run, lambda latest: replace(latest, files=files))

        assert snapshot_file(run, alias_source) == b"shared result"
        destination = tmp_path / "snapshot"
        assert snapshot_file(run, alias_source, destination=destination) == destination
        assert destination.read_bytes() == b"shared result"

        root = local.parent
        moved = tmp_path / "moved"
        root.rename(moved)
        root.symlink_to(moved, target_is_directory=True)
        with pytest.raises(ValueError, match="Recorded local root is no longer canonical"):
            snapshot_file(run, alias_source)


def test_snapshot_literal_names_patterns_and_roles(tmp_path):
    manager, run, local, source_root = running_run(
        tmp_path, True, "*.dat", output_kind="pattern", root_suffix="[1]",
    )

    def entry(name, **kwargs):
        return FileEntry(local / name, source_root / name, **kwargs)

    member = FileEntry(local / "result[1].dat", source_root / "renamed.dat")
    stream = entry("stdout[1].log")
    tree = FileEntry(local / "tree[1]", source_root / "renamed-tree", kind="tree")
    sources = {"result[1].dat": "renamed.dat", "tree[1]/child[2].dat": "renamed-tree/child[2].dat",
               **{name: name for name in ("stdout[1].log", "cache.bin", "nested/deep/one.dat")}}
    for name in (*sources.values(), "result[1].dat"):
        path = source_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    run = replace(run, files=replace(run.files, outputs=named_outputs(
        (*run.files.outputs.entries, entry("nested/**/*.dat", kind="pattern"), member, tree),
        caches=run.files.outputs.caches, stdout=stream,
        uncollected=(entry("ignored*.dat", kind="pattern"),))))
    for name in ("ignored-one.dat", "unknown.txt"):
        with pytest.raises(ValueError, match="not a declared"):
            snapshot_file(run, name)
    for name, source in sources.items():
        assert snapshot_file(run, name) == source.encode()
    frozen = replace(run, files=run.files.with_outputs(OutputFiles(declarations=None,
        members=(replace(tree, kind="directory"),))))
    with pytest.raises(ValueError, match="not a wildcard|not a declared"):
        snapshot_file(frozen, "tree[1]/child[2].dat")
    (source_root / "renamed.dat").unlink()
    with pytest.raises(OSError):
        snapshot_file(run, member)


def test_snapshot_destination_protects_literal_paths_trees_and_resolved_sources(tmp_path):
    from kkrunner.files.snapshots import check_destination

    actual = tmp_path / "actual.bin"
    actual.write_bytes(b"output")
    source = tmp_path / "result.dat"
    source.symlink_to(actual)
    stream, tree, inputs = (tmp_path / name for name in ("stream[1].log", "tree[1]", "TAUDIR"))
    manifest = FileManifest(
        input_declarations=(FileEntry(inputs, kind="directory"), FileEntry(tmp_path / "input.dat")),
        outputs=named_outputs((FileEntry(tmp_path / "result*.dat", kind="pattern"),),
                              caches=(FileEntry(tree, kind="directory"),), stdout=FileEntry(stream)),
    )
    for forbidden in (actual, source, stream, tree, tmp_path / "input.dat", tree / ".hidden" / "data",
                      inputs / "file.dat", inputs / ".hidden" / "file.dat"):
        with pytest.raises(ValueError, match="overlaps"):
            check_destination(manifest, source, forbidden)
    for allowed in (tmp_path / "stream1.log", tmp_path / "tree1" / "data",
                    tmp_path / "tree[2]" / "data", tmp_path / "other"):
        assert check_destination(manifest, source, allowed) == allowed
    assert actual.read_bytes() == b"output"


