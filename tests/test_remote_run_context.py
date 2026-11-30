from kkrunner import FilePlan

import pytest

from kkrunner import RunFileState
from kkrunner.client import ExecutionClient, SshTarget
from kkrunner.files import FileMapping
from kkrunner.client.file_session import FileSession
from kkrunner.files.manifest import FileManifest, FileMapping




class _Transport:
    host = "cluster"


def test_independent_staging_declarations_share_target(tmp_path):
    target = SshTarget("cluster")
    from kkrunner import FilePlan
    first = FilePlan(mapping=FileMapping(tmp_path, "/scratch/one"), input_sync="always")
    second = FilePlan(mapping=FileMapping(tmp_path, "/scratch/two"), input_sync="missing")
    a = first.mapping.canonicalized(target).resolve(target)
    b = second.mapping.canonicalized(target).resolve(target)
    assert a.local_root == b.local_root == str(tmp_path.resolve())
    assert a.remote_root == "/scratch/one"
    assert b.remote_root == "/scratch/two"
    assert first.input_sync == "always"
    assert second.input_sync == "missing"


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
    run = RunRecord(
        id="20261013-test-manifest",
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
    mapping = FileMapping(local_root=tmp_path, remote_root="/scratch/../work").canonicalized(endpoint.target)
    calls = []

    async def remote_home(self):
        calls.append("home")
        raise AssertionError("Absolute remote roots must not query remote HOME")

    monkeypatch.setattr(SshTarget, "home_directory", remote_home)
    directory = tmp_path / "calculation"
    directory.mkdir()
    mapping = mapping.resolve(endpoint.target)
    assert mapping.remote_root == "/work"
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
    mapping = FileMapping(local_root=tmp_path, remote_root=root).canonicalized(endpoint.target)
    calls = []

    from types import SimpleNamespace

    async def run(self, argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(stdout=b"/home/user")

    monkeypatch.setattr(SshTarget, "run", run)
    assert mapping.resolve(endpoint.target).remote_root == expected
    assert mapping.resolve(endpoint.target).remote_root == expected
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
    run = RunRecord(
        id="20261013-stream-open-failure",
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
    target = SshTarget("cluster")
    mapping = FileMapping(local_root=tmp_path, remote_root="/remote").canonicalized(target)
    files = FileManifest(inputs=(FileEntry(directory, kind="directory"),))
    session = FileSession(target, files, WorkingDirectory(directory), mapping=mapping)
    original = FileMapping.map_local
    calls = []

    def map_path(self, path):
        calls.append(path)
        return original(self, path)

    monkeypatch.setattr(FileMapping, "map_local", map_path)
    monkeypatch.setattr("kkrunner.support.client_loop.run_on_client_loop_sync",
                        lambda *a, **k: pytest.fail("Absolute mapping must not enter the event loop"))
    footprint, mapped = session.submission_footprint()
    assert footprint.target == "/remote/work"
    assert mapped.inputs[0].remote_path == footprint.target
    again, again_files = session.submission_footprint()
    assert again is footprint is session.working_directory
    assert again_files is mapped
    assert calls == [str(directory)]


def test_local_submission_ignores_remote_mapping(tmp_path, monkeypatch):
    from kkrunner import ExecutionSpec
    from kkrunner.targets import LocalTarget

    directory = tmp_path / "work"
    directory.mkdir()
    spec = ExecutionSpec(
        ("unused",),
        file_plan=FilePlan(
        directory=directory,
        output_file="stdout.txt",
        output_files=("result-*.dat",),
        mapping=FileMapping(local_root=tmp_path / "unrelated", remote_root="/remote"),
    ),
    )
    from kkrunner.client import file_session
    monkeypatch.setattr(file_session, "run_on_client_loop_sync",
                        lambda *a, **k: pytest.fail("Local staging must not enter the event loop"))
    session = ExecutionClient(target=LocalTarget()).file_session(spec.file_plan)
    request = session.prepare_submission(spec=spec)
    assert request["directory"] == str(directory)
    assert request["output_file"] == str(directory / "stdout.txt")
    assert request["output_declarations"] == [[str(directory / "result-*.dat"), "pattern"]]
    assert session.files.mapping is None
    assert session._mapping is None
    assert session.working_directory.remote is None
    assert session.working_directory.target == str(directory)
    footprint, _ = session.submission_footprint()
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
    mapping = FileMapping(local, "/remote")
    session = FileSession.from_attachment(SshTarget("cluster"), FileManifest(mapping=mapping))
    assert session.files.mapping is mapping
    assert session.local_root == local


def test_attachment_rejects_retargeted_recorded_mapping(tmp_path):
    from kkrunner.files.manifest import FileMapping

    root, outside = tmp_path / "workspace", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    target = SshTarget("cluster")
    mapping = FileMapping(local_root=root, remote_root="/remote").canonicalized(target)
    mapping = mapping.resolve(target)
    root.rmdir()
    root.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="Recorded local root is no longer canonical"):
        FileSession.from_attachment(target, FileManifest(mapping=mapping))
    # A new staging request may intentionally choose the same alias.
    assert FileMapping(local_root=root).canonicalized(target).local_root == str(outside.resolve())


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
    assert session.discover(ExecutionStatus(RunState.FINISHED, return_code=0)) is files


def test_recorded_mapping_validation_does_not_change_namespace(tmp_path):
    mapping = FileMapping(tmp_path, "/scratch/../remote")
    resolved = mapping.validated()
    assert resolved.remote_root == "/remote"
    assert mapping.remote_root == "/scratch/../remote"
    assert resolved.validated() is resolved
    with pytest.raises(ValueError, match="Recorded remote root must be absolute"):
        FileMapping(tmp_path, "~/remote").validated()


def test_collector_uses_committed_mapping_without_staging(tmp_path):
    target = SshTarget("cluster")
    mapping = FileMapping(tmp_path, "/remote")
    files = FileManifest(mapping=mapping, input_sync="missing", output_sync="always")
    session = FileSession.from_attachment(target, files)
    assert session.files is files
    assert session.target is target
    assert session._mapping is None
    assert session.input_policy.value == "missing"
    assert session.output_policy.value == "always"
    assert not hasattr(session, "context")


def test_one_mapping_has_independent_run_policies(tmp_path):
    from dataclasses import asdict

    mapping = FileMapping(tmp_path, "/remote", filesystem_id="cluster-disk")
    first = FileManifest(mapping=mapping, input_sync="missing", output_sync="never")
    second = FileManifest(mapping=mapping, input_sync="always", output_sync="changed")
    assert first.mapping is second.mapping is mapping
    assert (first.input_sync, first.output_sync) == ("missing", "never")
    assert (second.input_sync, second.output_sync) == ("always", "changed")
    for files in (first, second):
        serialized = asdict(files)
        assert set(serialized["mapping"]) == {
            "local_root", "remote_root", "filesystem_id", "shared_filesystem",
        }
        assert FileManifest(**serialized) == files
    with pytest.raises(TypeError):
        FileMapping(tmp_path, "/remote", input_sync="never")


def test_submission_commits_mapping_and_policies_together(tmp_path):
    client = ExecutionClient(target=SshTarget("cluster"))
    mapping = FileMapping(tmp_path, "/remote")
    first, second = (
        client.file_session(FilePlan(
            directory=tmp_path, mapping=mapping,
            input_sync=policy, output_sync=policy,
        )) for policy in ("missing", "never")
    )
    _, a = first.submission_footprint()
    _, b = second.submission_footprint()
    assert a.mapping == b.mapping
    assert a.input_sync == a.output_sync == "missing"
    assert b.input_sync == b.output_sync == "never"


def test_file_plan_can_prepare_a_footprint_without_an_execution_spec(tmp_path):
    from kkrunner import FilePlan, FileSpec

    mapping = FileMapping(tmp_path, "/remote")
    plan = FilePlan(
        mapping=mapping, directory=tmp_path, input_file="main.inp", stdin="stdin",
        input_files="extra.inp", output_file="stdout", error_file="stderr",
        output_files=(FileSpec("result*.dat", kind="pattern"),),
        cache_files="cache", input_sync="missing", output_sync="always",
    )
    client = ExecutionClient(target=SshTarget("cluster"))
    session = client.file_session(plan)
    directory, files = session.submission_footprint()
    assert directory.target == "/remote"
    assert files.mapping == mapping
    assert (files.input_sync, files.output_sync) == ("missing", "always")
    assert {entry.remote_path for entry in files.entries} == {
        "/remote/main.inp", "/remote/stdin", "/remote/extra.inp", "/remote/stdout",
        "/remote/stderr", "/remote/result*.dat", "/remote/cache",
    }
    assert session._mapping is None
    assert not hasattr(plan, "argv")
