import asyncio

import pytest

from kkrunner import RunFileState
from kkrunner.client import StagingSpec, ExecutionClient, SshTarget
from kkrunner.client.file_context import FileContext
from kkrunner.client.file_session import FileSession
from kkrunner.files.manifest import FileMapping




class _Transport:
    host = "cluster"


def test_run_context_is_staging_policy_not_executor(tmp_path):
    endpoint = ExecutionClient(target=SshTarget("cluster"))
    context = FileContext(endpoint.target, StagingSpec(local_root=tmp_path, remote_root="/scratch/a", input_sync="always", output_sync="missing")
    )
    assert not hasattr(context, 'create_job')
    assert context.target is endpoint.target
    assert context.local_root == tmp_path.resolve()
    assert context.remote_root == "/scratch/a"


def test_different_run_staging_policies_share_one_endpoint(tmp_path):
    endpoint = ExecutionClient(target=SshTarget("cluster"))
    first = FileContext(endpoint.target, StagingSpec(local_root=tmp_path, remote_root="/scratch/one"))
    second = FileContext(endpoint.target, StagingSpec(local_root=tmp_path, remote_root="/scratch/two"))
    assert first is not second
    assert first.target is endpoint.target
    assert second.target is endpoint.target
    assert first.remote_root == "/scratch/one"
    assert second.remote_root == "/scratch/two"


def test_attach_restores_typed_manifest_without_sync_dictionary(tmp_path, monkeypatch):
    from kkrunner import RunState
    from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
    from kkrunner.runs.records import RunRecord

    local = tmp_path / "local"
    remote = tmp_path / "remote"
    local.mkdir()
    remote.mkdir()

    def entry(name, **kwargs):
        return FileEntry(str(local / name), str(remote / name), **kwargs)

    files = FileManifest(
        stdout=entry("stdout.txt"),
        outputs=(
            entry("exact.out"),
            entry("data-*.out", kind="pattern"),
            entry("data-a.out"),
            FileEntry(str(local / "local-only.out")),
        ),
        mapping=FileMapping(str(local), str(remote)),
        caches=(
            entry("cache.dat"),
            entry("restart-*.pot", kind="pattern"),
            entry("restart-a.pot"),
            FileEntry(str(local / "local-only-cache.dat")),
        ),
        initial_caches=(
            FileEntry(remote_path=remote / "cache.dat", remote_baseline=(2, 3)),
            FileEntry(remote_path=remote / "remote-only.dat", remote_baseline=(5, 7)),
        ),
    )
    endpoint = ExecutionClient(target=SshTarget("cluster"))
    context = FileContext(endpoint.target, StagingSpec(local_root=local, remote_root=remote))
    run = RunRecord(
        id="test-manifest",
        state=RunState.RUNNING, file_state=RunFileState.WAITING,
        created_at="2026-10-13T08:00:00+00:00",
        updated_at="2026-10-13T08:00:00+00:00",
        execution=ExecutionMetadata(endpoint.target, WorkingDirectory(str(local), str(remote)), "opaque-id"),
        files=files,
        metadata={"test": {"task": "SCF"}},
        processing_required=True,
    )

    async def status(*args, **kwargs):
        return {"state": "running"}

    runner = FileSession.from_attachment(endpoint.target, run.files)
    assert runner.working_directory is None
    assert runner.files is files
    assert runner.files.caches[0].remote_baseline is None
    assert runner.files.initial_caches[0].remote_baseline == (2, 3)
    assert runner.files.initial_caches[1].remote_baseline == (5, 7)


def test_absolute_remote_root_needs_no_remote_home_query(tmp_path, monkeypatch):
    endpoint = ExecutionClient(target=SshTarget("cluster"))
    context = FileContext(endpoint.target, StagingSpec(local_root=tmp_path, remote_root="/scratch/../work"))
    calls = []

    async def remote_home(self):
        calls.append("home")
        raise AssertionError("Absolute remote roots must not query remote HOME")

    monkeypatch.setattr(SshTarget, "home_directory", remote_home)
    directory = tmp_path / "calculation"
    directory.mkdir()
    root = asyncio.run(context._resolved_remote_root())
    assert root == "/work"
    mapping = FileMapping(context.local_root, root)
    assert mapping.map_local(directory) == "/work/calculation"
    assert mapping.map_remote("/work/calculation") == directory
    assert calls == []


@pytest.mark.parametrize(
    "root, expected",
    [
        (None, "/home/user"),
        ("~", "/home/user"),
        ("~/projects", "/home/user/projects"),
        ("projects", "/home/user/projects"),
        ("", "/home/user"),
        ("~/projects/../work", "/home/user/work"),
        ("../work", "/home/work"),
        ("~other/projects", "/home/user/~other/projects"),
    ],
)
def test_home_relative_remote_root_still_resolves_home_once(tmp_path, monkeypatch, root, expected):
    endpoint = ExecutionClient(target=SshTarget("cluster"))
    context = FileContext(endpoint.target, StagingSpec(local_root=tmp_path, remote_root=root))
    calls = []

    from types import SimpleNamespace

    async def run(self, argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(stdout=b"/home/user")

    monkeypatch.setattr(SshTarget, "run", run)
    assert asyncio.run(context._resolved_remote_root()) == expected
    second = FileContext(endpoint.target, StagingSpec(local_root=tmp_path, remote_root=root))
    assert asyncio.run(second._resolved_remote_root()) == expected
    assert calls == [("sh", "-c", 'printf "%s" "$HOME"')]


def test_attach_does_not_open_or_create_output_paths(tmp_path):
    """Observation does not need writable client output paths."""

    from kkrunner import RunState
    from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
    from kkrunner.runs.records import RunRecord

    local, remote = (tmp_path / "local", tmp_path / "remote")
    local.mkdir()
    remote.mkdir()
    stdout = local / "stdout.txt"
    stderr = local / "stderr.txt"
    endpoint = ExecutionClient(target=SshTarget("cluster"))
    context = FileContext(endpoint.target, StagingSpec(local_root=local, remote_root=remote))
    run = RunRecord(
        id="stream-open-failure",
        state=RunState.RUNNING, file_state=RunFileState.WAITING,
        created_at="2026-10-13T08:00:00+00:00",
        updated_at="2026-10-13T08:00:00+00:00",
        execution=ExecutionMetadata(endpoint.target, WorkingDirectory(str(local), str(remote)), "remote-id"),
        files=FileManifest(
            mapping=FileMapping(str(local), str(remote)),
            stdout=FileEntry(str(stdout), str(remote / "stdout.txt")),
            stderr=FileEntry(str(stderr), str(remote / "stderr.txt")),
        ),
        metadata={"test": {"task": "SCF"}},
        processing_required=True,
    )

    session = FileSession.from_attachment(endpoint.target, run.files)
    assert not stdout.exists()
    assert not stderr.exists()


def test_unmap_rejects_symlink_parent_outside_local_root(tmp_path):
    root = tmp_path / "local"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "redirect").symlink_to(outside, target_is_directory=True)
    mapping = FileMapping(root, "/remote")
    with pytest.raises(ValueError, match="outside mapped root"):
        mapping.map_remote("/remote/redirect/output.dat")


def test_unmap_preserves_internal_symlink_spelling(tmp_path):
    root = tmp_path / "local"
    actual = root / "actual"
    actual.mkdir(parents=True)
    (root / "alias").symlink_to(actual, target_is_directory=True)
    mapping = FileMapping(root, "/remote")
    assert mapping.map_remote("/remote/alias/output.dat") == root / "alias" / "output.dat"



def test_submission_footprint_maps_working_directory_and_declared_path_once(tmp_path, monkeypatch):
    from kkrunner.files.manifest import FileEntry, FileManifest
    from kkrunner.runs.model import WorkingDirectory

    directory = tmp_path / "work"
    directory.mkdir()
    context = FileContext(SshTarget("cluster"), StagingSpec(
        local_root=tmp_path, remote_root="/remote",
    ))
    files = FileManifest(inputs=(FileEntry(directory, kind="directory"),))
    session = FileSession(context, files, WorkingDirectory(directory))
    original = FileMapping.map_local
    calls = []

    def map_path(self, path):
        calls.append(path)
        return original(self, path)

    monkeypatch.setattr(FileMapping, "map_local", map_path)
    footprint, mapped = asyncio.run(session.submission_footprint_async())
    assert footprint.target == "/remote/work"
    assert mapped.inputs[0].remote_path == footprint.target
    again, again_files = asyncio.run(session.submission_footprint_async())
    assert again is footprint is session.working_directory
    assert again_files is mapped
    assert calls == [str(directory)]


def test_local_submission_ignores_remote_mapping(tmp_path):
    from kkrunner import ExecutionSpec
    from kkrunner.targets import LocalTarget

    directory = tmp_path / "work"
    directory.mkdir()
    spec = ExecutionSpec(
        ("unused",), directory=directory, output_file="stdout.txt",
        output_files=("result-*.dat",),
        staging=StagingSpec(local_root=tmp_path / "unrelated", remote_root="/remote"),
    )
    session = ExecutionClient(target=LocalTarget()).file_session(spec)
    request = asyncio.run(session.prepare_submission_async(spec=spec))
    assert request["directory"] == str(directory)
    assert request["output_file"] == str(directory / "stdout.txt")
    assert request["output_declarations"] == [[str(directory / "result-*.dat"), "pattern"]]
    assert session.files.mapping is None
    assert session.working_directory.remote is None
    assert session.working_directory.target == str(directory)
    footprint, _ = asyncio.run(session.submission_footprint_async())
    assert footprint is session.working_directory


def test_file_mapping_does_not_reresolve_mapping_root_per_path(tmp_path, monkeypatch):
    from pathlib import Path

    root = tmp_path / "workspace"
    root.mkdir()
    mapping = FileMapping(root, "/remote").validated()
    resolved = []
    original = Path.resolve

    def observe(path, *args, **kwargs):
        resolved.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", observe)
    for name in ("one", "two"):
        assert mapping.map_local(root / name) == "/remote/" + name
        assert mapping.map_remote("/remote/" + name) == root / name
    assert resolved == [root / "one", root / "one", root / "two", root / "two"]


def test_file_mapping_rejects_retargeted_canonical_root(tmp_path):
    root, outside = tmp_path / "workspace", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    mapping = FileMapping(root, "/remote").validated()
    root.rmdir()
    root.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="outside mapped root"):
        mapping.map_local(root / "file")
    for remote in ("/remote/file", "/remote"):
        with pytest.raises(ValueError, match="outside mapped root"):
            mapping.map_remote(remote)


def test_recorded_mapping_does_not_resolve_target_root_again(tmp_path, monkeypatch):
    from kkrunner.files.manifest import FileMapping

    async def unexpected(*args, **kwargs):
        pytest.fail("A recorded absolute root needs no target path resolution")

    monkeypatch.setattr(SshTarget, "resolve_path", unexpected)
    local = tmp_path.resolve()
    context = FileContext(SshTarget("cluster"), FileMapping(local, "/remote"))
    assert context.local_root == local
    assert asyncio.run(context._resolved_remote_root()) == "/remote"


def test_attachment_rejects_retargeted_recorded_mapping(tmp_path):
    from kkrunner.files.manifest import FileMapping

    root, outside = tmp_path / "workspace", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    target = SshTarget("cluster")
    context = FileContext(target, StagingSpec(local_root=root, remote_root="/remote"))
    mapping = FileMapping(context.local_root, "/remote")
    root.rmdir()
    root.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="Recorded local root is no longer canonical"):
        FileContext(target, mapping)
    # A new staging request may intentionally choose the same alias.
    assert FileContext(target, StagingSpec(local_root=root)).local_root == outside.resolve()


def test_remote_collection_requires_committed_mapping_not_working_directory(tmp_path):
    from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping
    from kkrunner.execution import ExecutionStatus, RunState

    target = SshTarget("cluster")
    files = FileManifest(stdout=FileEntry(tmp_path / "out", "/remote/out"))
    with pytest.raises(ValueError, match="requires a committed file mapping"):
        FileSession.from_attachment(target, files)
    from dataclasses import replace

    files = replace(files, mapping=FileMapping(tmp_path, "/remote"))
    session = FileSession.from_attachment(target, files)
    assert session.working_directory is None
    # An exact declaration needs no pattern discovery or working directory.
    assert asyncio.run(session.discover_async(ExecutionStatus(RunState.FINISHED, return_code=0))) is files


def test_recorded_mapping_validation_does_not_change_namespace(tmp_path):
    mapping = FileMapping(tmp_path, "/scratch/../remote")
    resolved = mapping.validated()
    assert resolved.remote_root == "/remote"
    assert mapping.remote_root == "/scratch/../remote"
    assert resolved.validated() is resolved
    with pytest.raises(ValueError, match="Recorded remote root must be absolute"):
        FileMapping(tmp_path, "~/remote").validated()
