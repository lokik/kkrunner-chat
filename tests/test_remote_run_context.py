"""Submission mapping is prepared once; historical operations use the recorded namespace."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from kkrunner import ExecutionSpec, Run, RunManager, RunState, RunFileState, RunStore
from kkrunner.client.file_session import map_submission, prepare_submission, validate_collection
from kkrunner.files import FileEntry, FileManifest, FileMapping, FileSpec, OutputFiles
from kkrunner.files.fingerprints import FileFingerprint
from kkrunner.runs import RunRecord, WorkingDirectory
from kkrunner.targets import LocalTarget, SshTarget
from tests._helpers import named_outputs


@pytest.mark.parametrize("root, expected, queries", [
    ("/scratch/../work", "/work", 0), (None, "/home/user", 1),
    ("~", "/home/user", 1), ("~/projects", "/home/user/projects", 1),
    ("projects", "/home/user/projects", 1), ("", "/home/user", 1),
    ("~/projects/../work", "/home/user/work", 1), ("../work", "/home/work", 1),
    ("~other/projects", "/home/user/~other/projects", 1),
])
def test_mapping_resolves_target_root_once_and_preserves_lexical_namespace(tmp_path, monkeypatch, root, expected, queries):
    target = SshTarget("cluster")
    calls = []

    def home(self, argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(stdout=b"/home/user")

    monkeypatch.setattr(SshTarget, "run", home)
    declared = FileMapping(tmp_path, root).canonicalized(target)
    mapping = declared.resolve(target)
    assert declared.resolve(target) == mapping
    assert mapping.remote_root == expected
    assert mapping.validate() is None
    work = tmp_path / "calculation"
    work.mkdir()
    assert mapping.map_local(work) == expected + "/calculation"
    assert mapping.map_remote(expected + "/calculation") == work
    assert calls == [("sh", "-c", 'printf "%s" "$HOME"')] * queries


def test_mapping_protects_root_and_preserves_internal_aliases(tmp_path):
    root, outside = tmp_path / "local", tmp_path / "outside"
    actual = root / "actual"
    actual.mkdir(parents=True)
    outside.mkdir()
    (root / "inside").symlink_to(actual, target_is_directory=True)
    (root / "outside").symlink_to(outside, target_is_directory=True)
    mapping = FileMapping(root, "/remote")
    assert mapping.map_remote("/remote") == root
    assert mapping.map_remote("/remote/nested/../file") == root / "file"
    for path in ("/remote-other/file", "/remote/../file"):
        with pytest.raises(ValueError, match="outside mapped root"):
            mapping.map_remote(path)
    with pytest.raises(ValueError, match="must be absolute"):
        mapping.map_remote("relative")
    with pytest.raises(ValueError, match="outside mapped root"):
        FileMapping(root, "remote").map_remote("/remote/file")
    assert mapping.map_remote("/remote/inside/output.dat") == root / "inside/output.dat"
    with pytest.raises(ValueError, match="outside mapped root"):
        mapping.map_remote("/remote/outside/output.dat")

    root.rename(tmp_path / "moved")
    root.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="Recorded local root is no longer canonical"):
        validate_collection(SshTarget("cluster"), FileManifest(mapping=mapping))
    with pytest.raises(ValueError, match="outside mapped root"):
        mapping.map_local(root / "file")
    for remote in ("/remote/file", "/remote"):
        with pytest.raises(ValueError, match="outside mapped root"):
            mapping.map_remote(remote)
    assert FileMapping(root).canonicalized(SshTarget("cluster")).local_root == str(outside.resolve())


@pytest.mark.parametrize("root, expected", [
    ("/scratch/../remote", "/remote"), ("/remote//job", "/remote/job"), ("/remote/job/", "/remote/job"),
])
def test_recorded_mapping_validation_does_not_change_namespace(tmp_path, root, expected):
    target = SshTarget("cluster")
    mapping = FileMapping(tmp_path.resolve(), root)
    resolved = mapping.canonicalized(target).resolve(target)
    assert resolved.remote_root == expected and mapping.remote_root == root
    resolved.validate()
    with pytest.raises(ValueError, match="Recorded remote root must be canonical"):
        validate_collection(target, FileManifest(mapping=mapping))
    with pytest.raises(ValueError, match="Recorded remote root must be absolute"):
        FileMapping(tmp_path.resolve(), "~/remote").validate()


def test_submission_maps_all_roles_once_without_execution_spec(tmp_path, monkeypatch):
    target = SshTarget("cluster")
    work = tmp_path / "work"
    work.mkdir()
    mapping = FileMapping(tmp_path.resolve(), "/remote")
    declared = FileManifest.from_declarations(
        directory=work, input_file="main.inp", stdin="stdin",
        input_files=("main.inp", FileSpec(work, kind="directory"), "extra.inp", "extra.inp"),
        output_file="stdout", error_file="stderr",
        output_files=("stdout", "stderr", FileSpec("result*.dat", kind="pattern"),
                      FileSpec("scratch", collect=False)),
        cache_files="cache", input_sync="missing", output_sync="always",
    )
    original = FileMapping.map_local
    calls = []

    def map_path(self, path):
        calls.append(path)
        return original(self, path)

    monkeypatch.setattr(FileMapping, "map_local", map_path)
    monkeypatch.setattr("kkrunner.support.client_loop.run_on_client_loop_sync",
                        lambda *a, **k: pytest.fail("Absolute mapping must not enter the event loop"))
    directory, files = map_submission(target, declared, WorkingDirectory(work), mapping)
    assert directory.target == "/remote/work"
    assert files.mapping == mapping
    assert (files.input_sync, files.output_sync) == ("missing", "always")
    assert {entry.remote_path for entry in files.namespace_entries()} == {
        directory.target, *("/remote/work/" + name for name in
                            ("main.inp", "stdin", "extra.inp", "stdout", "stderr", "result*.dat", "scratch", "cache")),
    }
    assert [entry.kind for entry in files.inputs] == ["file", "file", "tree", "file"]
    assert [(entry.local_path, entry.kind) for entry in files.outputs.uncollected] == [(str(work / "scratch"), "file")]
    assert files.input.remote_path == "/remote/work/main.inp"
    assert files.stdin.remote_path == "/remote/work/stdin"
    assert files.outputs.stdout.remote_path == "/remote/work/stdout"
    assert files.outputs.stderr.remote_path == "/remote/work/stderr"
    assert declared.mapping is None
    assert all(entry.remote_path is None for entry in declared.namespace_entries())
    assert len(calls) == len(set(calls))
    assert calls.count(str(work)) == 1
    with pytest.raises(ValueError, match="already committed"):
        map_submission(target, files, directory, mapping)


def test_local_submission_ignores_remote_mapping(tmp_path):
    spec = ExecutionSpec.from_declarations(
        ("unused",), directory=tmp_path, output_file="stdout.txt",
        output_files=("result-*.dat",),
        mapping=FileMapping(tmp_path / "unrelated", "/remote"),
    )
    run = Run.create(spec, target=LocalTarget())
    directory, files = map_submission(run.record.execution.target, run.record.files,
                                      run.record.execution.directory, spec.mapping)
    assert directory.remote is None and directory.target == str(tmp_path)
    assert files is spec.files
    request, staged = prepare_submission(run.record, spec=spec)
    assert request["directory"] == str(tmp_path)
    assert request["output_file"] == str(tmp_path / "stdout.txt")
    assert request["output_declarations"] == [[str(tmp_path / "result-*.dat"), "pattern"]]
    assert staged.mapping is None


def test_mapping_observes_each_path_without_resolving_root_again(tmp_path, monkeypatch):
    mapping = FileMapping(tmp_path.resolve(), "/remote")
    mapping.validate()
    resolved = []
    original = Path.resolve

    def observe(path, *args, **kwargs):
        resolved.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", observe)
    for name in ("one", "two"):
        assert mapping.map_local(tmp_path / name) == "/remote/" + name
        assert mapping.map_remote("/remote/" + name) == tmp_path / name
    assert resolved == [tmp_path / "one", tmp_path / "one", tmp_path / "two", tmp_path / "two"]


def test_history_reconstructs_mapping_membership_without_opening_streams(tmp_path, monkeypatch):
    target = SshTarget("cluster")
    mapping = FileMapping(tmp_path.resolve(), "/remote")
    files = FileManifest(
        mapping=mapping, input_sync="missing", output_sync="always",
        outputs=named_outputs(
            (FileEntry(tmp_path / "data*.out", "/remote/data*.out", kind="pattern"),
             FileEntry(tmp_path / "local-only.out")),
            caches=(FileEntry(tmp_path / "cache.dat", "/remote/cache.dat"),
                    FileEntry(remote_path="/remote/remote-only.dat")),
            stdout=FileEntry(tmp_path / "stdout.txt", "/remote/stdout.txt"),
            stderr=FileEntry(tmp_path / "stderr.txt", "/remote/stderr.txt"),
            cache_baselines=(("/remote/cache.dat", FileFingerprint(1, 2, 3, 4, 5, 6)),
                             ("/remote/remote-only.dat", FileFingerprint(1, 3, 3, 4, 5, 6))),
        ),
    )
    store = RunStore(tmp_path / "history")
    record = RunRecord.new(directory=tmp_path, remote_directory="/remote", target=target,
                           files=files, detached=True)
    record = store.save(replace(
        record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
        execution=record.execution.submitted("opaque-id"),
    ))

    def unexpected(*args, **kwargs):
        pytest.fail("History attachment must not contact the target")

    monkeypatch.setattr(SshTarget, "resolve_path", unexpected)
    monkeypatch.setattr(SshTarget, "call", unexpected)
    monkeypatch.setattr(SshTarget, "run", unexpected)
    restored = RunRecord.from_dict(json.loads(json.dumps(record.to_dict())))
    assert restored.files == files
    run = RunManager(store).attach(record.id)
    try:
        assert run.record.files == files
        assert run.record.files.outputs.cache_baselines == files.outputs.cache_baselines
        assert run.record.files.outputs.caches[-1].local_path is None
        validate_collection(run.record.execution.target, run.record.files)
        assert not (tmp_path / "stdout.txt").exists()
        assert not (tmp_path / "stderr.txt").exists()
    finally:
        run.close()


def test_collection_requires_committed_mapping(tmp_path):
    target = SshTarget("cluster")
    files = FileManifest(outputs=OutputFiles(
        declarations=(FileEntry(tmp_path / "out", "/remote/out"),), stdout_index=0,
    ))
    with pytest.raises(ValueError, match="requires a committed file mapping"):
        validate_collection(target, files)
    mapping = FileMapping(tmp_path, "/remote", filesystem_id="project-fs")
    committed = replace(files, mapping=mapping, output_sync="always")
    validate_collection(target, committed)
    assert committed.mapping == mapping and committed.output_sync == "always"
    assert mapping.map_local(tmp_path / "out") == "/remote/out"
    from kkrunner.runs.base import SubmissionNotStarted
    with pytest.raises(SubmissionNotStarted, match="committed file mapping"):
        prepare_submission(RunRecord.new(directory=tmp_path, target=target, files=files),
                           spec=ExecutionSpec.from_declarations(("unused",), directory=tmp_path))


def test_shared_mapping_does_not_own_run_transfer_policies(tmp_path):
    target = SshTarget("cluster")
    mapping = FileMapping(tmp_path, "/remote", filesystem_id="cluster-disk")
    for input_sync, output_sync in (("missing", "never"), ("always", "changed")):
        spec = ExecutionSpec.from_declarations(("true",), directory=tmp_path,
                    mapping=mapping, input_sync=input_sync, output_sync=output_sync)
        directory, files = map_submission(target, spec.files, WorkingDirectory(tmp_path), mapping)
        assert files.mapping == mapping
        assert (files.input_sync, files.output_sync) == (input_sync, output_sync)
        assert set(asdict(files.mapping)) == {"local_root", "remote_root", "filesystem_id", "shared_filesystem"}
        assert FileManifest.from_dict(asdict(files)) == files
    with pytest.raises(TypeError):
        FileMapping(tmp_path, "/remote", input_sync="never")
