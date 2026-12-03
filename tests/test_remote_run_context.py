"""Submission mapping is prepared once; historical operations use the recorded namespace."""

from tests._helpers import forbidden

from dataclasses import replace
from types import SimpleNamespace

import pytest

from kkrunner import ExecutionSpec
from kkrunner.client.file_session import map_submission, prepare_submission, validate_collection
from kkrunner.files import FileEntry, FileManifest, FileMapping, OutputFiles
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
    mapping = declared.resolve(target)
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
    for path in ("/remote-other/file", "/remote/../file", "/remote/nested/../file", "relative"):
        with pytest.raises(ValueError, match="outside mapped root"):
            mapping.map_remote(path)
    with pytest.raises(ValueError, match="outside mapped root"):
        FileMapping(root, "remote").map_remote("/remote/file")
    assert mapping.map_remote("/remote/inside/output.dat") == root / "inside/output.dat"
    assert mapping.map_local(root / "inside") == "/remote/actual"
    for mapper, path in ((mapping.map_local, root / "outside"), (mapping.map_remote, "/remote/outside/output.dat")):
        with pytest.raises(ValueError, match="outside mapped root"):
            mapper(path)

    record = RunRecord.new(directory=root, remote_directory="/remote", target=SshTarget("cluster"),
                           files=FileManifest(mapping=mapping))
    from kkrunner.client.file_access import mapped_local_destination
    from kkrunner.runs.files import retrieve_result_files
    from kkrunner.files import transport
    from kkrunner import RunState, RunFileState

    protected = outside / "result.dat"
    protected.write_text("preserved")
    final = root / "final.dat"
    final.symlink_to(protected)
    (outside / "back").symlink_to(root / "value")
    for path in (root / "outside/result.dat", root / "outside/*.dat", root / "outside/back"):
        with pytest.raises(ValueError, match="outside mapped root"):
            mapped_local_destination(mapping, str(path), "file")
    assert mapped_local_destination(mapping, str(final), "file") == str(final)
    # A missing destination which is a dangling symlink outside the root
    # cannot be restored by following that symlink.
    dangling = root / "dangling"
    dangling.symlink_to(outside / "missing")
    invalid = replace(record, state=RunState.FINISHED, file_state=RunFileState.DONE,
        execution=record.execution.submitted("historical"), files=FileManifest(mapping=mapping,
            outputs=OutputFiles(declarations=(FileEntry(dangling, "/remote/result.dat"),))))
    with pytest.raises(ValueError, match="outside mapped root"):
        retrieve_result_files(invalid, reserve=forbidden("Invalid destination cannot reserve"))
    assert protected.read_text() == "preserved" and set(outside.iterdir()) == {protected, outside / "back"}

    historical = replace(record, state=RunState.FINISHED, file_state=RunFileState.DONE,
        execution=record.execution.submitted("historical"), files=FileManifest(mapping=mapping,
            outputs=OutputFiles(declarations=(FileEntry(root / "first", "/remote/first"),
                                               FileEntry(root / "second", "/outside/second")))))
    unexpected = forbidden("Invalid mapping must not reach reservation, transfer, or execution")
    with monkeypatch.context() as patch:
        patch.setattr(transport, "get_files", unexpected)
        with pytest.raises(ValueError, match="outside source root"):
            retrieve_result_files(historical, reserve=unexpected)
    assert not (root / "first").exists() and not (root / "second").exists()

    target = record.execution.target
    entry = FileEntry(root / "result")
    for outputs in (OutputFiles(), OutputFiles(uncollected=(entry,),
                        caches=(FileEntry(remote_path="/remote/cache"),))):
        validate_collection(target, FileManifest(outputs=outputs))
    for outputs in (OutputFiles(declarations=(entry,)), OutputFiles(caches=(entry,)),
                    OutputFiles(failed_declarations=(("output", FileEntry(root / "*.dat", kind="pattern", availability_state="failed")),))):
        with pytest.raises(ValueError, match="requires a committed file mapping"):
            validate_collection(target, FileManifest(outputs=outputs))
    cache = FileEntry(remote_path="/remote/remote-only")
    first, second, alias = root / "value", actual / "value", root / "input-alias"
    alias.symlink_to(first)
    primary = FileEntry(local_path=str(alias))
    declared = FileManifest(input_path=primary.local_path, input_declarations=(primary,), stdin_path=primary.local_path,
                            outputs=OutputFiles(caches=(cache,)))
    with pytest.raises(ValueError, match="committed file mapping"):
        prepare_submission(RunRecord.new(directory=root, target=target, files=declared),
                           spec=ExecutionSpec.from_declarations(("unused",), directory=root))
    directory, files = map_submission(target, declared, WorkingDirectory(str(root)), mapping)
    assert files.mapping == mapping and declared.mapping is None
    assert files.outputs.caches == (cache,)
    assert files.input is files.stdin is files.inputs[0]
    assert files.input.remote_path == "/remote/value"
    alias.unlink()
    alias.symlink_to(second)
    _, remapped = map_submission(target, declared, WorkingDirectory(str(root)), mapping)
    assert remapped.input.remote_path == remapped.stdin.remote_path == "/remote/actual/value"
    with pytest.raises(ValueError, match="already committed"):
        map_submission(target, files, directory, mapping)
    with monkeypatch.context() as patch:
        patch.setattr(FileMapping, "resolve", forbidden("A materialized collection must not resolve a new namespace"))
        for materialized in (FileManifest(input_declarations=None), FileManifest(outputs=OutputFiles(declarations=None))):
            with pytest.raises(ValueError, match="unmaterialized declarations"):
                map_submission(target, materialized, WorkingDirectory(str(root)), mapping)

    alias = tmp_path / "submission-root"
    alias.symlink_to(root, target_is_directory=True)
    spec = ExecutionSpec.from_declarations(("ignored",), directory=alias,
        output_file="out", mapping=FileMapping(alias, "/remote"))
    run = configured_run(execution_configuration("kkrunner", target=record.execution.target), spec)
    root.rename(tmp_path / "moved")
    root.symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(SshTarget, "run", unexpected)
    monkeypatch.setattr(run, "_send_submission", unexpected)
    with pytest.raises(ValueError, match="outside mapped root"):
        run.submit()
    assert run.spec is None
    assert RunRecord.from_dict(record.to_dict()).files.mapping == mapping
    with pytest.raises(ValueError, match="Recorded local root is no longer canonical"):
        validate_collection(SshTarget("cluster"), FileManifest(mapping=mapping))
    for mapper, path in ((mapping.map_local, root / "file"),
                         (mapping.map_remote, "/remote/file"), (mapping.map_remote, "/remote")):
        with pytest.raises(ValueError, match="outside mapped root"):
            mapper(path)
