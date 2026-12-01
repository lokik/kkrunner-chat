from kkrunner.runs.records import RunRecord
from kkrunner.files import OutputFiles
"""File reservations distinguish execution from client-side synchronization."""

from kkrunner import FilePlan
from dataclasses import replace

import pytest

from kkrunner import ExecutionSpec, RunManager, RunStore
from kkrunner.targets import SshTarget
from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping
from kkrunner.runs.conflicts import conflicting_files, submission_conflicts


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("policy", ["never", "changed"])
def test_producer_conflicts_follow_output_role_and_filesystem(tmp_path, shared, policy):
    from kkrunner.runs.conflicts import FileConflict

    collected = ("stdout", "stderr", "output", "cache")
    names = (*collected, "scratch")

    def entry(root, name, **kwargs):
        return FileEntry(root / name, "/work/" + name, **kwargs)

    def producer(host, root):
        return RunRecord.new(
            directory=root, remote_directory="/work", target=SshTarget(host),
            files=FileManifest(
                mapping=FileMapping(root, "/work", shared_filesystem=shared),
                output_sync=policy,
                outputs=OutputFiles((entry(root, "stdout"), entry(root, "stderr"),
                                     entry(root, "output"), entry(root, "scratch", collect=False)),
                                    stdout_index=0, stderr_index=1,
                                    caches=(entry(root, "cache"),)),
            ),
        )

    first = producer("first", tmp_path)
    local_reads = RunRecord.new(directory=tmp_path, files=FileManifest(
        inputs=tuple(FileEntry(tmp_path / name) for name in names),
    ))
    local_writes = RunRecord.new(directory=tmp_path, files=FileManifest(
        outputs=OutputFiles(tuple(FileEntry(tmp_path / name, collect=False) for name in names)),
    ))
    local_produced = set(names if shared else collected if policy != "never" else ())
    local_read = {"cache"} if shared or policy != "never" else set(collected)
    expected_read = {
        FileConflict("local", str(tmp_path / name), "write", str(tmp_path / name), "read")
        for name in local_produced
    }
    expected_write = {
        FileConflict("local", str(tmp_path / name), access, str(tmp_path / name), "write")
        for access, selected in (("read", local_read), ("write", local_produced))
        for name in selected
    }
    for peer, expected in ((local_reads, expected_read), (local_writes, expected_write)):
        assert set(conflicting_files(first, peer)) == expected
        assert submission_conflicts(first, peer) == bool(expected)

    # Same local workspace on a different target: only local accesses overlap.
    other_host = producer("second", tmp_path)
    assert {item.first_path for item in conflicting_files(first, other_host)} == {
        str(tmp_path / name) for name in local_produced
    }
    assert submission_conflicts(first, other_host) == bool(local_produced)

    # Different local workspaces on the same target: all producer writes overlap.
    same_host = producer("first", tmp_path / "other")
    expected_target = {
        FileConflict("target", "/work/" + name, "write", "/work/" + name, "write")
        for name in names
    } | {
        FileConflict("target", "/work/cache", "read", "/work/cache", "write"),
        FileConflict("target", "/work/cache", "write", "/work/cache", "read"),
    }
    assert set(conflicting_files(first, same_host)) == expected_target
    assert submission_conflicts(first, same_host)
    assert {item.first_path for item in conflicting_files(
        local_writes, replace(local_writes, id=local_writes.id[:9] + "other"),
    )} == {str(tmp_path / name) for name in names}


def test_explicit_local_write_is_reserved_even_without_transfer(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    path = tmp_path / "out"
    with path.open("wb") as stream:
        manifest = FileManifest.from_plan(ExecutionSpec(("true",), file_plan=FilePlan(directory=str(tmp_path), output_file=stream)).file_plan)
        manifest = replace(
            manifest, outputs=replace(manifest.outputs, entries=(replace(manifest.outputs.stdout, remote_path="/work/out"),)),
            mapping=FileMapping(str(tmp_path), "/work"), output_sync="never",
        )
        remote = RunRecord.new(store=manager.store,
            directory=tmp_path, remote_directory="/work", target=SshTarget("first"), files=manifest,
        )
        local = RunRecord.new(store=manager.store,
            directory=tmp_path, files=FileManifest(inputs=(FileEntry(str(path)),)),
        )
        assert submission_conflicts(remote, local)
        assert any(item.first_access == "write" and item.namespace == "local"
                   for item in conflicting_files(remote, local))


@pytest.mark.parametrize("policy", ["never", "changed"])
@pytest.mark.parametrize("phase", ["DISCOVERING", "COLLECTING"])
def test_collection_reserves_remote_reads_and_local_transfers(tmp_path, policy, phase):
    from kkrunner import RunFileState, RunState

    manager = RunManager(RunStore(tmp_path / "runs"))
    target = SshTarget("cluster")
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    record = RunRecord.new(store=manager.store,
        directory=source, remote_directory="/work", target=target,
        files=FileManifest(
            inputs=(FileEntry(source / "inp", "/work/inp", write=True),),
            outputs=OutputFiles((FileEntry(source / "out", "/work/out", write=True),
                     FileEntry(source / "scratch", "/work/scratch", collect=False, write=True),
                     FileEntry(remote_path="/work/remote-output")),
                     caches=(FileEntry(source / "cache", "/work/cache", write=True),
                             FileEntry(remote_path="/work/remote-cache"))),
            mapping=FileMapping(source, "/work"), output_sync=policy,
        ),
    )
    collecting = replace(record, state=RunState.FINISHED, file_state=RunFileState[phase])

    def remote(path, *, write):
        entry = FileEntry(destination / path, "/work/" + path)
        return RunRecord.new(store=manager.store,
            directory=destination, remote_directory="/work", target=target,
            files=FileManifest(
                mapping=FileMapping(destination, "/work"), input_sync="never",
                **({"outputs": OutputFiles((entry,))} if write else {"inputs": (entry,)}),
            ),
        )

    # The producer no longer uses target inputs, scratch or remote-only results.
    for path in ("inp", "scratch", "remote-output", "remote-cache"):
        assert submission_conflicts(record, remote(path, write=True))
        assert not submission_conflicts(collecting, remote(path, write=True))
        assert not conflicting_files(collecting, remote(path, write=True))

    for name in ("out", "cache"):
        assert not submission_conflicts(collecting, remote(name, write=False))
        assert submission_conflicts(collecting, remote(name, write=True))
        assert any(item.first_access == "read" and item.namespace == "target"
                   for item in conflicting_files(collecting, remote(name, write=True)))

    def local(path, *, write):
        entry = FileEntry(source / path)
        return RunRecord.new(store=manager.store,
            directory=source,
            files=FileManifest(outputs=OutputFiles((entry,))) if write else FileManifest(inputs=(entry,)),
        )

    for name in ("out", "cache"):
        assert submission_conflicts(collecting, local(name, write=False)) == (policy != "never")
        assert submission_conflicts(collecting, local(name, write=True))
    assert not submission_conflicts(collecting, local("inp", write=False))
    assert submission_conflicts(collecting, local("inp", write=True))
    assert not submission_conflicts(collecting, local("scratch", write=True))


@pytest.mark.parametrize("shared", [False, True])
def test_local_collection_reads_published_files(tmp_path, shared):
    from kkrunner import RunFileState, RunState

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = FileEntry(tmp_path / "out", "/work/out" if shared else None)
    if shared:
        record = RunRecord.new(store=manager.store,
            directory=tmp_path, remote_directory="/work", target=SshTarget("cluster"),
            files=FileManifest(
                outputs=OutputFiles((output, FileEntry(remote_path="/work/remote-output")),
                                    caches=(FileEntry(remote_path="/work/remote-cache"),)),
                mapping=FileMapping(tmp_path, "/work", shared_filesystem=True),
            ),
        )
    else:
        record = RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest(outputs=OutputFiles((output,))))
    collecting = replace(record, state=RunState.FINISHED, file_state=RunFileState.COLLECTING)
    reader = RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest(inputs=(FileEntry(tmp_path / "out"),)))
    writer = RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest(outputs=OutputFiles((FileEntry(tmp_path / "out"),))))
    assert not submission_conflicts(collecting, reader)
    assert submission_conflicts(collecting, writer)
    if shared:
        other = RunRecord.new(store=manager.store,
            directory=tmp_path / "other", remote_directory="/work", target=SshTarget("cluster"),
            files=FileManifest(outputs=OutputFiles((FileEntry(tmp_path / "other/out", "/work/out"),)),
                               mapping=FileMapping(tmp_path / "other", "/work", shared_filesystem=True)),
        )
        assert submission_conflicts(collecting, other)
        for name in ("remote-output", "remote-cache"):
            writer = replace(other, files=replace(other.files, outputs=OutputFiles(
                (FileEntry(remote_path="/work/" + name),),
            )))
            assert submission_conflicts(record, writer)
            assert not submission_conflicts(collecting, writer)
            assert not submission_conflicts(writer, collecting)


@pytest.mark.parametrize("policy", ["never", "changed"])
def test_explicit_writes_reserve_reads_and_writes(tmp_path, policy):

    manager = RunManager(RunStore(tmp_path / "runs"))

    def entry(name, **kwargs):
        return FileEntry(tmp_path / name, "/work/" + name, write=True, **kwargs)

    remote = RunRecord.new(store=manager.store,
        directory=tmp_path, remote_directory="/work", target=SshTarget("cluster"),
        files=FileManifest(
            inputs=(entry("input"),),
            outputs=OutputFiles((entry("out"), entry("scratch", collect=False)), caches=(entry("cache"),)),
            mapping=FileMapping(tmp_path, "/work"), output_sync=policy,
        ),
    )
    local = RunRecord.new(store=manager.store,
        directory=tmp_path, files=FileManifest(
            outputs=OutputFiles(tuple(FileEntry(tmp_path / name) for name in ("input", "out", "scratch", "cache"))),
        ),
    )
    observed = {(item.first_path, item.first_access) for item in conflicting_files(remote, local)}
    expected = {(str(tmp_path / name), "write") for name in ("input", "out", "scratch", "cache")}
    expected |= {(str(tmp_path / name), "read") for name in ("input", "cache")}
    if policy == "never":
        expected.add((str(tmp_path / "out"), "read"))
    assert observed == expected
