"""Submission mapping is prepared once; historical operations use the recorded namespace."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from kkrunner import ExecutionSpec
from kkrunner.client.file_session import map_submission, prepare_submission, validate_collection
from kkrunner.files import FileEntry, FileManifest, FileMapping, OutputFiles
from kkrunner.files.fingerprints import FileFingerprint
from kkrunner.runs import RunRecord, WorkingDirectory
from kkrunner.targets import SshTarget


@pytest.mark.parametrize("root, expected, queries", [
    ("/scratch/../work", "/work", 0), (None, "/home/user", 1),
    ("/remote//job", "/remote/job", 0), ("/remote/job/", "/remote/job", 0),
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
    declared = FileMapping(tmp_path, root)
    mapping = declared.resolve(target, tmp_path.resolve())
    assert declared.remote_root == root
    assert mapping.remote_root == expected
    work = tmp_path / "calculation"
    work.mkdir()
    assert mapping.map_local(work) == expected + "/calculation"
    assert mapping.map_remote(expected + "/calculation") == work
    assert calls == [("sh", "-c", 'printf "%s" "$HOME"')] * queries


def test_mapping_protects_root_and_preserves_internal_aliases(tmp_path, monkeypatch):
    from tests._helpers import configured_run, execution_configuration
    root, outside = tmp_path / "local", tmp_path / "outside"
    actual = root / "actual"
    actual.mkdir(parents=True)
    outside.mkdir()
    (root / "inside").symlink_to(actual, target_is_directory=True)
    (root / "outside").symlink_to(outside, target_is_directory=True)
    from kkrunner.files import FileVersion

    # Lexical normalization precedes physical resolution, even through a symlink.
    (actual / "child").mkdir()
    (root / "nested").symlink_to(actual / "child", target_is_directory=True)
    (root / "value").write_text("lexical")
    (actual / "value").write_text("different")
    monkeypatch.chdir(root)
    spelling = "nested/../value"
    assert FileVersion.capture(spelling, strict=True).digest == FileVersion.capture(root / "value", strict=True).digest
    declared = FileManifest.from_declarations(directory=root, input_file=spelling, input_files=("nested",))
    assert declared.input.local_path == str(root / "value")
    assert declared.inputs[1].local_path == str(root / "nested")
    monkeypatch.chdir(tmp_path)
    mapping = FileMapping(root, "/remote")
    for field, value, error in (("shared_filesystem", 1, TypeError), ("filesystem_id", "", ValueError)):
        with pytest.raises(error):
            replace(mapping, **{field: value})
    assert mapping.map_remote("/remote") == root
    for path in ("/remote-other/file", "/remote/../file", "/remote/nested/../file"):
        with pytest.raises(ValueError, match="outside mapped root"):
            mapping.map_remote(path)
    with pytest.raises(ValueError, match="outside mapped root"):
        mapping.map_remote("relative")
    with pytest.raises(ValueError, match="outside mapped root"):
        FileMapping(root, "remote").map_remote("/remote/file")
    assert mapping.map_remote("/remote/inside/output.dat") == root / "inside/output.dat"
    assert mapping.map_local(root / "inside") == "/remote/actual"
    with pytest.raises(ValueError, match="outside mapped root"):
        mapping.map_local(root / "outside")
    with pytest.raises(ValueError, match="outside mapped root"):
        mapping.map_remote("/remote/outside/output.dat")

    record = RunRecord.new(directory=root, remote_directory="/remote", target=SshTarget("cluster"),
                           files=FileManifest(mapping=mapping))
    from kkrunner.client.file_access import plan_result_downloads
    from kkrunner.runs.files import retrieve_result_files
    from kkrunner.files import transport
    from kkrunner import RunState, RunFileState

    protected = outside / "result.dat"
    protected.write_text("preserved")
    final = root / "final.dat"
    final.symlink_to(protected)
    (outside / "back").symlink_to(root / "value")
    for remote_path in (None, "/remote/result.dat"):
        for path in (root / "outside/result.dat", root / "outside/*.dat", root / "outside/back", final):
            with pytest.raises(ValueError, match="outside mapped root"):
                plan_result_downloads(mapping, [(FileEntry(path, remote_path), False)])
    transfers, errors = plan_result_downloads(mapping, [(FileEntry(final, "/remote/result.dat"), False)], overwrite=True)
    assert not errors and transfers[str(final)][0] == "/remote/result.dat"
    assert protected.read_text() == "preserved" and set(outside.iterdir()) == {protected, outside / "back"}

    historical = replace(record, state=RunState.FINISHED, file_state=RunFileState.DONE,
        execution=record.execution.submitted("historical"), files=FileManifest(mapping=mapping,
            outputs=OutputFiles(declarations=(FileEntry(root / "first", "/remote/first"),
                                               FileEntry(root / "second", "/outside/second")))))
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid mapping must not reach reservation, transfer, or execution")
    with monkeypatch.context() as patch:
        patch.setattr(transport, "get_files", unexpected)
        with pytest.raises(ValueError, match="outside source root"):
            retrieve_result_files(historical, reserve=unexpected)
    assert not (root / "first").exists() and not (root / "second").exists()

    alias = tmp_path / "submission-root"
    alias.symlink_to(root, target_is_directory=True)
    spec = ExecutionSpec.from_declarations(("ignored",), directory=alias,
        output_file="out", mapping=FileMapping(alias, "/remote"))
    run = configured_run(execution_configuration("kkrunner", target=record.execution.target), spec)
    root.rename(tmp_path / "moved")
    root.symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(SshTarget, "run", unexpected)
    monkeypatch.setattr(run, "_submit_native", unexpected)
    with pytest.raises(ValueError, match="outside mapped root"):
        run.submit()
    assert run.spec is None
    assert RunRecord.from_dict(record.to_dict()).files.mapping == mapping
    for field, value in (("local_root", str(root / ".." / root.name)), ("remote_root", "~/remote"),
                         ("remote_root", "/remote//job"), ("remote_root", "/scratch/../remote")):
        invalid = replace(record, files=replace(record.files, mapping=replace(mapping, **{field: value})))
        with pytest.raises(ValueError, match="committed file mapping"):
            RunRecord.from_dict(invalid.to_dict())
    with pytest.raises(ValueError, match="Recorded local root is no longer canonical"):
        validate_collection(SshTarget("cluster"), FileManifest(mapping=mapping))
    with pytest.raises(ValueError, match="outside mapped root"):
        mapping.map_local(root / "file")
    for remote in ("/remote/file", "/remote"):
        with pytest.raises(ValueError, match="outside mapped root"):
            mapping.map_remote(remote)


def test_submission_preserves_remote_only_cache_and_rejects_remapping(tmp_path, monkeypatch):
    target = SshTarget("cluster")
    mapping = FileMapping(tmp_path.resolve(), "/remote")
    cache = FileEntry(remote_path="/remote/remote-only")
    baselines = ((cache.remote_path, FileFingerprint(1, 2, 3, 4, 5, 6)),)
    first, second, alias = (tmp_path / name for name in ("first", "second", "alias"))
    first.touch()
    second.touch()
    alias.symlink_to(first)
    primary = FileEntry(local_path=str(alias))
    declared = FileManifest(input_path=primary.local_path, input_declarations=(primary,), stdin_path=primary.local_path,
                            outputs=OutputFiles(caches=(cache,), cache_baselines=baselines))
    with pytest.raises(ValueError, match="committed file mapping"):
        prepare_submission(RunRecord.new(directory=tmp_path, target=target, files=declared),
                           spec=ExecutionSpec.from_declarations(("unused",), directory=tmp_path))
    directory, files = map_submission(target, declared, WorkingDirectory(str(tmp_path)), mapping, tmp_path.resolve())
    assert files.mapping == mapping and declared.mapping is None
    assert files.outputs.caches == (cache,)
    assert files.outputs.cache_baselines == baselines
    assert files.input is files.stdin is files.inputs[0]
    assert files.input.remote_path == "/remote/first"
    alias.unlink()
    alias.symlink_to(second)
    _, remapped = map_submission(target, declared, WorkingDirectory(str(tmp_path)), mapping, tmp_path.resolve())
    assert remapped.input.remote_path == remapped.stdin.remote_path == "/remote/second"
    with pytest.raises(ValueError, match="already committed"):
        map_submission(target, files, directory, mapping, tmp_path.resolve())
    monkeypatch.setattr(FileMapping, "resolve", lambda *a: pytest.fail("A materialized collection must not resolve a new namespace"))
    for materialized in (FileManifest(input_declarations=None), FileManifest(outputs=OutputFiles(declarations=None))):
        with pytest.raises(ValueError, match="unmaterialized declarations"):
            map_submission(target, materialized, directory, mapping, tmp_path.resolve())
