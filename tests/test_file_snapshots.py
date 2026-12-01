from kkrunner import FilePlan
from dataclasses import replace
"""Live snapshots do not disturb run artifacts or historical state."""

import asyncio
from pathlib import Path

import pytest

from kkrunner import RunFileState, RunState, RunStore
from kkrunner.client import ExecutionClient, FileAccess, LocalTarget, SshTarget
from kkrunner.backends import SupervisedBackend
from kkrunner.backends.config import BackendConfig
from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping
from kkrunner.files import transport as file_transport, OutputDeclarations
from kkrunner.runs import RunManager

from .test_transport import _LoopbackSshTransport


@pytest.fixture(autouse=True)
def loopback_remote_snapshots(monkeypatch):
    # Exercise the actual SSH snapshot command without an external daemon.
    monkeypatch.setattr(SshTarget, "_command", _LoopbackSshTransport._command)

    def unexpected_query(self, *args, **kwargs):
        pytest.fail("A snapshot must not perform a separate metadata query")

    monkeypatch.setattr(file_transport, "query_target_files", unexpected_query)


def running_run(tmp_path, remote=False, output="result.dat", *, output_kind="file"):
    local = tmp_path / "local" / "job"
    target = tmp_path / "remote" / "job"
    local.mkdir(parents=True)
    if remote:
        target.mkdir(parents=True)
        transport = SshTarget("loopback")
        mapping = FileMapping(str(local.parent), str(target.parent))
    else:
        transport = LocalTarget()
        mapping = None
    manager = RunManager(RunStore(tmp_path / "history"))
    files = FileManifest(
        outputs=OutputDeclarations((FileEntry(str(local / output), str(target / output) if remote else None, kind=output_kind),), caches=(FileEntry(str(local / "cache.bin"), str(target / "cache.bin") if remote else None),)),
        inputs=(FileEntry(str(local / "input.dat"), str(target / "input.dat") if remote else None),),
        mapping=mapping,
    )
    record = manager.new_record(
        directory=local, remote_directory=str(target) if remote else None,
        target=transport, backend=BackendConfig("kkrunner"), files=files,
    )
    record = replace(record, state=RunState.RUNNING, execution=record.execution.submitted("job-123"))
    manager.store.save(record)
    return manager, record, local, target if remote else local


@pytest.mark.parametrize("remote", [False, True])
def test_snapshot_growing_file_does_not_change_record_or_canonical_file(tmp_path, remote, monkeypatch):
    from kkrunner.files import FileMapping

    def unexpected_resolution(*args, **kwargs):
        pytest.fail("A snapshot must use the recorded mapping without staging resolution")

    manager, run, local, source_root = running_run(tmp_path, remote)
    monkeypatch.setattr(FileMapping, "resolve", unexpected_resolution)
    source = source_root / "result.dat"
    source.write_bytes(b"partial\x00")
    assert FileAccess(run.execution.target).snapshot_file(manager.store.get(run.id), "result.dat") == b"partial\x00"
    assert FileAccess(run.execution.target).snapshot_file(run, run.files.outputs[0]) == b"partial\x00"
    destination = tmp_path / "observed.bin"
    assert FileAccess(run.execution.target).snapshot_file(run, "result.dat", destination=destination) == destination
    source.write_bytes(b"partial\x00more")
    assert FileAccess(run.execution.target).snapshot_file(run, "result.dat") == b"partial\x00more"
    assert destination.read_bytes() == b"partial\x00"
    if remote:
        assert not (local / "result.dat").exists()
    assert manager.store.get(run.id) == run


def test_snapshot_validates_declarations_and_submission(tmp_path):
    manager, run, local, _ = running_run(tmp_path)
    (local / "input.dat").write_bytes(b"input")
    with pytest.raises(ValueError, match="declared output"):
        FileAccess(run.execution.target).snapshot_file(run, "input.dat")
    with pytest.raises(ValueError, match="declared output"):
        FileAccess(run.execution.target).snapshot_file(run, "unknown.dat")
    with pytest.raises(FileNotFoundError):
        FileAccess(run.execution.target).snapshot_file(run, "result.dat")
    with pytest.raises(ValueError, match="concrete file"):
        FileAccess(run.execution.target).snapshot_file(run, "*.dat")
    with pytest.raises(ValueError, match="concrete file"):
        FileAccess(run.execution.target).snapshot_file(run, None)
    new = manager.new_record(
        directory=local, target=run.execution.target, backend=run.execution.backend,
        files=run.files, remote_directory=run.execution.directory.remote,
    )
    manager.store.save(new)
    (local / "result.dat").write_bytes(b"stale output")
    with pytest.raises(RuntimeError, match="not been submitted"):
        FileAccess(new.execution.target).snapshot_file(new, "result.dat")


def test_snapshot_destination_cannot_overwrite_run_files(tmp_path):
    manager, run, local, _ = running_run(tmp_path)
    source = local / "result.dat"
    source.write_bytes(b"output")
    (local / "input.dat").write_bytes(b"input")
    alias = tmp_path / "alias"
    alias.symlink_to(source)
    for forbidden in [source, local / "input.dat", alias]:
        with pytest.raises(ValueError, match="overlaps"):
            FileAccess(run.execution.target).snapshot_file(run, "result.dat", destination=forbidden)
    assert source.read_bytes() == b"output"


def test_snapshot_cache_and_wildcard_concrete_file(tmp_path):
    manager, run, local, target = running_run(tmp_path, True, "nested/**/*.dat", output_kind="pattern")
    cache = target / "cache.bin"
    cache.write_bytes(b"cache")
    assert FileAccess(run.execution.target).snapshot_file(run, "cache.bin") == b"cache"
    path = target / "nested" / "deep" / "one.dat"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"still writing")
    assert FileAccess(run.execution.target).snapshot_file(run, "nested/deep/one.dat") == b"still writing"
    with pytest.raises(ValueError, match="declared output"):
        FileAccess(run.execution.target).snapshot_file(run, "nested/deep/one.txt")
    with pytest.raises(ValueError, match="overlaps"):
        FileAccess(run.execution.target).snapshot_file(run, "cache.bin", destination=local / "nested" / "other.dat")


def test_snapshot_requires_generic_stream_support(tmp_path):
    from kkrunner.targets.base import Target

    assert not hasattr(Target, "snapshot_file")
    destination = tmp_path / "existing"
    destination.write_bytes(b"keep")
    for path in (None, destination):
        with pytest.raises(NotImplementedError):
            file_transport.snapshot_file(Target(), "source", destination=path)
    assert destination.read_bytes() == b"keep"


@pytest.mark.parametrize("factory", [LocalTarget, _LoopbackSshTransport])
def test_transport_snapshot_replaces_destination_without_stable_transfer_checks(tmp_path, factory, monkeypatch):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.write_bytes(b"first")

    transport = factory()
    if transport.is_local:
        def unexpected_call(*args, **kwargs):
            pytest.fail("Local snapshot must not invoke a transport operation")

        monkeypatch.setattr(type(transport), "call", unexpected_call)
        monkeypatch.setattr(type(transport), "call_stream", unexpected_call)
    assert file_transport.snapshot_file(transport, source) == b"first"
    assert file_transport.snapshot_file(transport, source, destination=target) == target
    source.write_bytes(b"second")
    assert file_transport.snapshot_file(transport, source, destination=target) == target
    assert target.read_bytes() == b"second"
    assert not list(tmp_path.glob(".*.tmp"))


def test_failed_snapshot_does_not_replace_previous_copy(tmp_path):
    manager, run, _, _ = running_run(tmp_path)
    target = tmp_path / "target"
    target.write_bytes(b"previous")
    with pytest.raises(FileNotFoundError):
        FileAccess(run.execution.target).snapshot_file(run, "result.dat", destination=target)
    assert target.read_bytes() == b"previous"


@pytest.mark.parametrize("tracked", [False, True])
def test_snapshot_runner_convenience(tmp_path, tracked):
    import sys
    from kkrunner import ExecutionSpec

    manager = RunManager(RunStore(tmp_path / "history"))
    run = ExecutionClient(SupervisedBackend).create_run(
        ExecutionSpec(
            [sys.executable, "-c", "print('done')"],
            file_plan=FilePlan(directory=tmp_path, output_file="stdout.txt"),
        ),
        tracked=manager if tracked else False,
    )
    with pytest.raises(RuntimeError, match="not been submitted"):
        run.snapshot_file("stdout.txt")
    run.run()
    assert run.snapshot_file("stdout.txt") == b"done\n"
    if not tracked:
        assert manager.store.runs() == ()


def test_snapshot_destination_cannot_overwrite_declared_directory_contents(tmp_path):
    from kkrunner.files.snapshots import check_destination
    source = tmp_path / "output.dat"
    tree = tmp_path / "TAUDIR"
    manifest = FileManifest(outputs=OutputDeclarations(stdout=FileEntry(str(source))), inputs=(
        FileEntry(str(tree), kind="directory"),))
    for destination in (tree / "file.dat", tree / ".hidden" / "file.dat"):
        with pytest.raises(ValueError, match="overlaps"):
            check_destination(manifest, source, destination)
    assert check_destination(manifest, source, tmp_path / "other") == tmp_path / "other"


@pytest.mark.parametrize("remote", [False, True])
def test_file_access_snapshot_respects_manifest_and_preserves_run_files(tmp_path, remote):
    _, run, local, source_root = running_run(tmp_path, remote)
    access = FileAccess(run.execution.target)
    (source_root / "result.dat").write_bytes(b"result")
    (source_root / "input.dat").write_bytes(b"input")
    (source_root / "unknown.dat").write_bytes(b"undeclared")
    assert access.snapshot_file(run, "result.dat") == b"result"
    assert access.snapshot_file(run, run.files.outputs[0]) == b"result"

    for forbidden in ("input.dat", "unknown.dat"):
        with pytest.raises(ValueError, match="declared output"):
            access.snapshot_file(run, forbidden)
    with pytest.raises(ValueError, match="concrete file"):
        access.snapshot_file(run, "*.dat")
    (local / "input.dat").write_bytes(b"local input")
    with pytest.raises(ValueError, match="overlaps"):
        access.snapshot_file(run, "result.dat", destination=local / "input.dat")
    assert (local / "input.dat").read_bytes() == b"local input"

    destination = tmp_path / "copy.dat"
    assert access.snapshot_file(run, "result.dat", destination=destination) == destination
    assert destination.read_bytes() == b"result"


@pytest.mark.parametrize("remote", [False, True])
def test_snapshot_rejects_nonregular_source(tmp_path, remote):
    manager, run, _, source_root = running_run(tmp_path, remote)
    access = FileAccess(run.execution.target)
    (source_root / "result.dat").mkdir()
    destination = tmp_path / "copy.dat"
    destination.write_bytes(b"previous")
    with pytest.raises(OSError if remote else ValueError, match="not a regular file"):
        access.snapshot_file(run, "result.dat", destination=destination)
    assert destination.read_bytes() == b"previous"


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("explicit_remote", [False, True])
def test_snapshot_respects_mapped_root(tmp_path, shared, explicit_remote):
    manager, run, local, _ = running_run(tmp_path, remote=True)
    access = FileAccess(run.execution.target)
    outside = tmp_path / "outside.dat"
    outside.write_bytes(b"outside")
    source = local / "result.dat"
    source.symlink_to(outside)
    entry = run.files.outputs[0]
    if not explicit_remote:
        entry = replace(entry, remote_path=None)
    files = replace(run.files, outputs=OutputDeclarations((entry,)), mapping=replace(run.files.mapping, shared_filesystem=shared))
    run = manager.store.update(run, lambda latest: replace(latest, files=files))
    with pytest.raises(ValueError, match="outside mapped root"):
        access.snapshot_file(run, "result.dat")
    source.unlink()
    source.write_bytes(b"shared result")
    if not shared:
        Path(run.execution.directory.remote, "result.dat").write_bytes(b"remote result")
    assert access.snapshot_file(run, "result.dat") == (b"shared result" if shared else b"remote result")


def test_shared_snapshot_accepts_local_alias_into_recorded_root(tmp_path):
    manager, run, local, _ = running_run(tmp_path, remote=True)
    source = local / "result.dat"
    source.write_bytes(b"shared result")
    alias = tmp_path / "alias"
    alias.symlink_to(local.parent, target_is_directory=True)
    alias_source = alias / local.name / source.name
    files = replace(
        run.files, outputs=replace(run.files.outputs, entries=(
            replace(run.files.outputs[0], local_path=str(alias_source)),
        )),
        mapping=replace(run.files.mapping, shared_filesystem=True),
    )
    run = manager.store.update(run, lambda latest: replace(latest, files=files))
    access = FileAccess(run.execution.target)
    assert access.snapshot_file(run, alias_source) == b"shared result"
    destination = tmp_path / "snapshot"
    assert access.snapshot_file(run, alias_source, destination=destination) == destination
    assert destination.read_bytes() == b"shared result"


def test_shared_snapshot_rejects_retargeted_recorded_root(tmp_path):
    manager, run, local, _ = running_run(tmp_path, remote=True)
    files = replace(run.files, mapping=replace(run.files.mapping, shared_filesystem=True))
    run = manager.store.update(run, lambda latest: replace(latest, files=files))
    root = local.parent
    moved = tmp_path / "moved"
    root.rename(moved)
    root.symlink_to(moved, target_is_directory=True)
    (local / "result.dat").write_bytes(b"new root")
    with pytest.raises(ValueError, match="Recorded local root is no longer canonical"):
        FileAccess(run.execution.target).snapshot_file(run, "result.dat")


def test_snapshot_does_not_depend_on_execution_backend(tmp_path, monkeypatch):
    manager, run, _, source_root = running_run(tmp_path, remote=True)
    (source_root / "result.dat").write_bytes(b"partial output")
    # File access uses only the target even when execution cannot be reopened.
    historical = replace(run, execution=replace(run.execution, backend=BackendConfig("removed-backend")))
    assert not historical.execution.available
    other = RunManager(RunStore(tmp_path / "other"))
    historical = other.store.save(historical)
    monkeypatch.setattr(ExecutionClient, "from_config",
                        lambda *args: pytest.fail("Snapshots must not reconstruct a backend"))
    assert FileAccess(historical.execution.target).snapshot_file(historical, "result.dat") == b"partial output"



@pytest.mark.parametrize("remote", [False, True])
def test_snapshot_uses_literal_discovered_member(tmp_path, remote):
    manager, run, local, source_root = running_run(tmp_path, remote, "result*.dat", output_kind="pattern")
    name = "result[1].dat"
    (source_root / name).write_bytes(b"literal")
    (source_root / "result1.dat").write_bytes(b"other")
    declaration = run.files.outputs[0]
    # A glob match alone cannot establish a literal name containing magic.
    with pytest.raises(ValueError, match="concrete file"):
        FileAccess(run.execution.target).snapshot_file(run, name)
    member = FileEntry(local / name, source_root / name if remote else None)
    run = manager.store.update(run, lambda latest: replace(
        latest, files=replace(latest.files, outputs=OutputDeclarations((declaration, member))),
    ))
    access = FileAccess(run.execution.target)
    assert access.snapshot_file(run, name) == b"literal"
    assert access.snapshot_file(run, member) == b"literal"
    with pytest.raises(ValueError, match="concrete file"):
        access.snapshot_file(run, "result*.dat")
    # A missing literal path must not pass validation by matching a
    # different existing file.
    (source_root / name).unlink()
    with pytest.raises(OSError if remote else FileNotFoundError):
        access.snapshot_file(run, name)
    assert (source_root / "result1.dat").read_bytes() == b"other"


def test_discovered_member_is_not_a_snapshot_declaration(tmp_path):
    from kkrunner.files.snapshots import matching_file

    member = FileEntry(tmp_path / "result[1].dat")
    manifest = FileManifest(outputs=OutputDeclarations((member,)))
    assert matching_file(manifest, member.local_path) == member
    assert matching_file(manifest, tmp_path / "result1.dat") is None



@pytest.mark.parametrize("remote", [False, True])
def test_named_stream_snapshot_is_literal(tmp_path, remote):
    manager, run, local, source_root = running_run(tmp_path, remote)
    name = "stdout[1].log"
    stream = FileEntry(local / name, source_root / name if remote else None)
    run = manager.store.update(run, lambda latest: replace(
        latest, files=replace(latest.files, outputs=replace(latest.files.outputs, stdout=stream)),
    ))
    (source_root / name).write_bytes(b"stream")
    (source_root / "stdout1.log").write_bytes(b"unrelated")
    assert FileAccess(run.execution.target).snapshot_file(run, name) == b"stream"
    with pytest.raises(ValueError, match="not a declared"):
        FileAccess(run.execution.target).snapshot_file(run, "stdout1.log")



def test_remote_snapshot_with_literal_mapped_root(tmp_path):
    manager, run, local, source_root = running_run(tmp_path, True)
    new_root = source_root.parent.with_name("remote[1]")
    source_root.parent.rename(new_root)
    new_source = new_root / source_root.name
    stream = FileEntry(local / "stdout[1].log", new_source / "stdout[1].log")
    run = manager.store.update(run, lambda latest: replace(
        latest, files=replace(latest.files, outputs=replace(latest.files.outputs, stdout=stream),
                              mapping=FileMapping(local.parent, new_root)),
    ))
    (new_source / "stdout[1].log").write_bytes(b"literal")
    assert FileAccess(run.execution.target).snapshot_file(run, "stdout[1].log") == b"literal"



def test_snapshot_destination_uses_literal_file_and_directory_identity(tmp_path):
    from kkrunner.files.snapshots import check_destination

    source = tmp_path / "result.dat"
    stream = tmp_path / "stream[1].log"
    tree = tmp_path / "tree[1]"
    manifest = FileManifest(
        outputs=OutputDeclarations((FileEntry(source),), caches=(FileEntry(tree, kind="directory"),), stdout=FileEntry(stream)),
    )
    for forbidden in (stream, tree, tree / ".hidden" / "data"):
        with pytest.raises(ValueError, match="overlaps"):
            check_destination(manifest, source, forbidden)
    for allowed in (tmp_path / "stream1.log", tmp_path / "tree1" / "data",
                    tmp_path / "tree[2]" / "data"):
        assert check_destination(manifest, source, allowed) == allowed


def test_captured_snapshot_without_native_identity(tmp_path):
    from kkrunner.files.availability import capture_result_files

    manager, run, local, _ = running_run(tmp_path)
    (local / "result.dat").write_bytes(b"captured result")
    historical = replace(
        run, state=RunState.FINISHED, file_state=RunFileState.DONE,
        execution=replace(run.execution, backend_id=None, backend=BackendConfig("removed-backend")),
        files=capture_result_files(run.files),
    )
    reader = RunManager(RunStore(tmp_path / "imported"))
    historical = reader.store.save(historical)
    assert FileAccess(historical.execution.target).snapshot_file(historical, "result.dat") == b"captured result"


def test_snapshot_wildcard_excludes_inputs_but_allows_declared_cache(tmp_path):
    from kkrunner.files.snapshots import matching_file

    manifest = FileManifest(
        inputs=(FileEntry(tmp_path / "input.dat"),),
        outputs=OutputDeclarations((FileEntry(tmp_path / "unrelated*.txt", kind="pattern"), FileEntry(tmp_path / "*.dat", kind="pattern"),
                 FileEntry(tmp_path / "*.*", kind="pattern")), caches=(FileEntry(tmp_path / "cache*.dat", kind="pattern"),)),
    )
    assert matching_file(manifest, tmp_path / "input.dat") is None
    assert matching_file(manifest, tmp_path / "cache-1.dat") == manifest.caches[0]
    assert matching_file(manifest, tmp_path / "result.dat") == manifest.outputs[1]
    # A cache still takes precedence over all matching output patterns when
    # its namespace excludes those outputs, including later output patterns.
    assert matching_file(manifest, tmp_path / "cache-2.dat") is manifest.caches[0]
    assert matching_file(manifest, tmp_path / "another.txt") is manifest.outputs[2]


def test_snapshot_destination_rejects_resolved_source_outside_wildcard(tmp_path):
    from kkrunner.files.snapshots import check_destination

    actual = tmp_path / "actual.bin"
    actual.write_bytes(b"output")
    source = tmp_path / "result.dat"
    source.symlink_to(actual)
    manifest = FileManifest(outputs=OutputDeclarations((FileEntry(tmp_path / "result*.dat", kind="pattern"),)))
    with pytest.raises(ValueError, match="overlaps"):
        check_destination(manifest, source, actual)
    assert actual.read_bytes() == b"output"


def test_snapshot_prefers_exact_declarations_over_earlier_patterns(tmp_path):
    from kkrunner.files.snapshots import matching_file

    pattern = FileEntry(tmp_path / "*.dat", kind="pattern")
    exact = FileEntry(tmp_path / "exact.dat", remote_path="/remote/exact.dat")
    skipped = FileEntry(tmp_path / "skipped.dat", collect=False)
    stream = FileEntry(tmp_path / "stdout*.dat")
    cached = FileEntry(tmp_path / "cached.dat")
    cache_pattern = FileEntry(tmp_path / "cache-*.dat", kind="pattern")
    ignored_pattern = FileEntry(tmp_path / "ignored*.txt", kind="pattern", collect=False)
    manifest = FileManifest( outputs=OutputDeclarations((pattern, exact, skipped, ignored_pattern), caches=(cache_pattern, cached,
                FileEntry(remote_path="/remote/only")), stdout=stream),
    )
    assert matching_file(manifest, stream.local_path) is stream
    assert matching_file(manifest, exact.local_path) is exact
    assert matching_file(manifest, skipped.local_path) is None
    assert matching_file(manifest, cached.local_path) is cached
    assert matching_file(manifest, tmp_path / "cache-part.dat") is cache_pattern
    assert matching_file(manifest, tmp_path / "stdout-other.dat") is pattern
    assert matching_file(manifest, tmp_path / "ignored-one.txt") is None
    assert matching_file(manifest, tmp_path / "another.dat") is pattern


def test_remote_snapshot_propagates_source_io_error(tmp_path, monkeypatch):
    import subprocess
    import sys

    _, run, _, source_root = running_run(tmp_path, remote=True)
    source = source_root / "result.dat"
    source.write_bytes(b"partial output")
    destination = tmp_path / "copy.dat"
    destination.write_bytes(b"previous")
    commands = []

    def denied(self, argv, cwd=None):
        commands.append(argv)
        return (sys.executable, "-c",
                "import sys; sys.stdout.buffer.write(b'partial'); "
                "raise PermissionError('Permission denied')")

    monkeypatch.setattr(SshTarget, "_command", denied)
    with pytest.raises(OSError, match="Permission denied") as error:
        FileAccess(run.execution.target).snapshot_file(run, "result.dat", destination=destination)
    assert isinstance(error.value.__cause__, subprocess.CalledProcessError)
    assert len(commands) == 1
    assert destination.read_bytes() == b"previous"


@pytest.mark.parametrize("alias", [False, True])
def test_remote_snapshot_rejects_source_outside_target_root(tmp_path, alias):
    manager, run, _, remote = running_run(tmp_path, remote=True)
    outside = tmp_path / "outside.dat"
    outside.write_bytes(b"outside")
    source = remote / "result.dat"
    if alias:
        source.symlink_to(outside)
    else:
        source = outside
    entry = replace(run.files.outputs[0], remote_path=str(source))
    run = manager.store.update(run, lambda latest: replace(
        latest, files=replace(latest.files, outputs=OutputDeclarations((entry,))),
    ))
    destination = tmp_path / "snapshot"
    destination.write_bytes(b"previous")
    with pytest.raises(OSError, match="outside mapped root"):
        FileAccess(run.execution.target).snapshot_file(run, "result.dat", destination=destination)
    assert destination.read_bytes() == b"previous"


def test_directory_entry_identity_resolves_only_parent_aliases(tmp_path):
    from kkrunner.files.paths import directory_entry_path
    from kkrunner.targets.contracts import Operation

    root = tmp_path.resolve()
    real = root / "real"
    real.mkdir()
    parent = root / "alias"
    parent.symlink_to(real, target_is_directory=True)
    target = real / "target"
    target.write_text("data")
    for name, referent in (("existing", target), ("broken", real / "missing")):
        (real / name).symlink_to(referent)
        path = str(parent / name)
        assert directory_entry_path(path) == str(real / name)
        assert asyncio.run(_LoopbackSshTransport().call_async(
            Operation.standalone(directory_entry_path), path,
        )) == str(real / name)


def test_snapshot_and_restore_preserve_recorded_target_name(tmp_path, monkeypatch):
    manager, run, local, remote = running_run(tmp_path, remote=True)
    (remote / "result.dat").write_bytes(b"derived")
    recorded = remote / "renamed.dat"
    recorded.write_bytes(b"recorded")
    entry = replace(run.files.outputs[0], remote_path=str(recorded))
    run = manager.store.update(run, lambda latest: replace(
        latest, files=replace(latest.files, outputs=OutputDeclarations((entry,))),
    ))
    from threading import get_ident
    caller = get_ident()
    original = FileMapping.map_local

    def map_local(self, path, **kwargs):
        assert get_ident() == caller
        return original(self, path, **kwargs)

    monkeypatch.setattr(FileMapping, "map_local", map_local)
    access = FileAccess(run.execution.target)
    assert access.snapshot_file(run, "result.dat") == b"recorded"
    path = str(local / "result.dat")
    from kkrunner.client.file_access import plan_result_downloads
    transfers, errors = plan_result_downloads(run.files.mapping, {path: entry.remote_path}, {})
    assert not errors
    assert transfers == {path: (FileEntry(path, str(recorded)), None, [path])}


def test_remote_file_access_rejects_missing_committed_mapping(tmp_path, monkeypatch):
    _, record, local, _ = running_run(tmp_path, True)
    record = replace(record, files=replace(record.files, mapping=None))
    access = FileAccess(record.execution.target)

    def unexpected(*args, **kwargs):
        pytest.fail("Missing historical mapping must not trigger target I/O")

    monkeypatch.setattr(SshTarget, "resolve_path", unexpected)
    monkeypatch.setattr(file_transport, "snapshot_file", unexpected)
    with pytest.raises(ValueError, match="requires a committed file mapping"):
        access.snapshot_file(record, "result.dat")
    from kkrunner.client.file_access import plan_result_downloads
    with pytest.raises(ValueError, match="requires a committed file mapping"):
        plan_result_downloads(record.files.mapping, {local / "result.dat": None}, {})


@pytest.mark.parametrize("role", ("output", "cache"))
def test_snapshot_literal_member_wins_over_same_spelling_pattern(tmp_path, role):
    from kkrunner.files.snapshots import matching_file, snapshot_request

    path = tmp_path / "result[1].dat"
    expression = FileEntry(path, kind="pattern")
    member = FileEntry(path, remote_path="/remote/literal")
    outputs = OutputDeclarations(
        (expression, member) if role == "output" else (expression,),
        caches=(member,) if role == "cache" else (),
    )
    files = FileManifest(outputs=outputs)
    assert matching_file(files, path) is member
    assert snapshot_request(files, tmp_path, path, None) == (str(path), member, None)
    with pytest.raises(ValueError, match="concrete file"):
        snapshot_request(FileManifest(outputs=OutputDeclarations((expression,))),
                         tmp_path, path, None)


def test_snapshot_lookup_traverses_result_groups_once(tmp_path, monkeypatch):
    from kkrunner.files.snapshots import matching_file

    pattern = FileEntry(tmp_path / "*.dat", kind="pattern")
    cache = FileEntry(tmp_path / "cache*.dat", kind="pattern")
    files = FileManifest(outputs=OutputDeclarations((pattern,), caches=(cache,)))
    original = OutputDeclarations.result_groups
    calls = []

    def groups(self, **kwargs):
        calls.append(self)
        return original(self, **kwargs)

    monkeypatch.setattr(OutputDeclarations, "result_groups", groups)
    assert matching_file(files, tmp_path / "cache1.dat") is cache
    assert len(calls) == 1
