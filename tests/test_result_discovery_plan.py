"""The same result declaration policy applies before local or remote capture."""
from pathlib import Path

import pytest

from tests._helpers import named_outputs, ordinary_outputs
from ._helpers import collect_fixture, file_fixture
from kkrunner.files import OutputFiles

from kkrunner.files.availability import materialize_results
from kkrunner.files.manifest import FileEntry, FileManifest


@pytest.mark.parametrize("remote, kind, require_outputs, optional", [
    *((remote, kind, required, False) for remote in (False, True)
      for kind in ("pattern", "tree") for required in (False, True)),
    (False, "pattern", True, True),
])
def test_result_plan_classifies_missing_declarations(tmp_path, monkeypatch, remote, kind, require_outputs, optional):
    from kkrunner.files import FileMapping, availability
    from .transfer_helpers import LoopbackFileTransfer

    local, target = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    target.mkdir()
    root = target if remote else local
    (root / "first-one.dat").write_text("result")
    first = FileEntry(local / "first*.dat", target / "first*.dat" if remote else None, kind="pattern")
    name = "missing*.dat" if kind == "pattern" else "missing"
    missing = FileEntry(local / name, target / name if remote else None, kind=kind, optional=optional)
    files = FileManifest(outputs=OutputFiles(declarations=(first, missing)),
                         mapping=FileMapping(local, target) if remote else None)
    transport = LoopbackFileTransfer() if remote else None
    if remote and require_outputs:
        with pytest.raises(FileNotFoundError):
            availability.discover_result_files(files, remote_target=transport)
        assert files.outputs.declarations == (first, missing)
        return
    found, _ = availability.discover_result_files(files, remote_target=transport, require_outputs=require_outputs)
    result = found.outputs
    assert result.declarations is None
    member = next(entry for entry in ordinary_outputs(result) if entry.local_path == str(local / "first-one.dat"))
    assert member.availability_state == ("pending" if remote else "available")
    assert [entry.kind for entry in ordinary_outputs(result) if entry is not member] == (
        ["directory"] if kind == "tree" and not require_outputs else [])
    if require_outputs and not optional:
        failed, = result.failed_declarations
        assert result.first_failed_file is failed
        assert failed.kind == kind and failed.local_path == missing.local_path
        assert failed.availability_state == "failed" and failed.availability_message is not None
        assert not any(entry.kind == kind for entry in found.namespace_entries())
        assert found.with_outputs(result.publish_results(retry_failed=True)) is found
        monkeypatch.setattr(availability, "discover_members",
                            lambda *a, **k: pytest.fail("A failed expansion is not a new discovery request"))
        assert availability.discover_result_files(found)[0] is found
    else:
        assert result.first_failed_file is None


@pytest.mark.parametrize("remote, conflict", [(False, "kind"), (True, "kind"), (True, "source")])
def test_result_discovery_rejects_conflicting_member_identity(tmp_path, remote, conflict):
    local, target = tmp_path / "local", tmp_path / "remote"
    root = target if remote else local
    if conflict == "source":
        declaration = FileEntry(local / "part*", target / "part*", kind="pattern")
        literal = FileEntry(local / "part-one", target / "other", optional=True)
        matches = [(str(target / "part-one"), "file")]
    else:
        declaration = FileEntry(local / "tree", target / "tree" if remote else None, kind="tree")
        literal = FileEntry(local / "tree/member", target / "tree/member" if remote else None, kind="directory")
        matches = [(str(root / "tree"), "directory"), (str(root / "tree/member"), "file")]
    files = FileManifest(outputs=OutputFiles(declarations=(literal, declaration)))
    mapping = (lambda path: local / Path(path).relative_to(target)) if remote else None
    with pytest.raises(ValueError, match="Conflicting concrete member identity"):
        materialize_results(files, [("output", declaration, matches)], inputs=files.inputs, remote_to_local=mapping)
    assert ordinary_outputs(files.outputs) == (literal, declaration)


@pytest.mark.parametrize("kind", ["empty", "uncollected", "remote_only", "output", "cache", "failed"])
def test_collection_mapping_validation_uses_result_membership(tmp_path, kind):
    from kkrunner.client.file_session import validate_collection
    from kkrunner.targets import SshTarget

    entry = FileEntry(tmp_path / "result")
    files = FileManifest(
        outputs=OutputFiles(
            declarations=(entry,) if kind == "output" else (),
            uncollected=(entry,) if kind == "uncollected" else (),
            caches=(entry,) if kind == "cache" else (FileEntry(remote_path="/remote/cache"),) if kind == "remote_only" else (),
            failed_declarations=(FileEntry(tmp_path / "*.dat", kind="pattern", availability_state="failed"),) if kind == "failed" else ()))

    if kind in ("output", "cache", "failed"):
        with pytest.raises(ValueError, match="requires a committed file mapping"):
            validate_collection(SshTarget("cluster"), files)
    else:
        validate_collection(SshTarget("cluster"), files)


@pytest.mark.parametrize("reply", ["incomplete", "outside", "wrong-kind"])
def test_discovery_rejects_invalid_target_reply(tmp_path, reply):
    from kkrunner.files.availability import discover_result_files
    from kkrunner.files.manifest import FileMapping

    local, remote = tmp_path / "local", tmp_path / "remote"
    files = FileManifest(
        mapping=FileMapping(local, remote),
        outputs=OutputFiles(declarations=(
            FileEntry(local / "part-*.dat", remote / "part-*.dat", kind="pattern"),
            FileEntry(local / "other-*.dat", remote / "other-*.dat", kind="pattern"),
        )))

    class Target:
        def call(self, operation, requests, **kwargs):
            first = (str(remote / ("unrelated.dat" if reply == "outside" else "part-a.dat")),
                     "directory" if reply == "wrong-kind" else "file")
            return [[first]] if reply == "incomplete" else [[first], []]

    with pytest.raises(ValueError):
        discover_result_files(files, remote_target=Target())
    assert all(entry.kind == "pattern" for entry in ordinary_outputs(files.outputs))


@pytest.mark.parametrize("return_code, optionalities, required", [
    (1, (False,), False), (None, (False,), False),
    (0, (True,), False), (0, (False, True), True), (0, (True, False), True),
])
def test_missing_remote_literal_uses_frozen_output_requirement(tmp_path, return_code, optionalities, required):
    from kkrunner.execution import ExecutionStatus, RunState
    from kkrunner.files.manifest import FileMapping
    from ._helpers import discover_fixture
    from .transfer_helpers import LoopbackFileTransfer as _OperationLoopbackTransport

    local, remote = tmp_path / "local.out", tmp_path / "remote.out"
    local.write_text("previous result")
    files = FileManifest(
        mapping=FileMapping(tmp_path, tmp_path),
        outputs=OutputFiles(declarations=tuple(
            FileEntry(local, remote, optional=optional, availability_state="pending")
            for optional in optionalities)))
    session = file_fixture(_OperationLoopbackTransport(), files)
    status = ExecutionStatus(RunState.FAILED if return_code == 1 else RunState.FINISHED, return_code=return_code)
    discover_fixture(session, status)
    assert (session.files.outputs.declarations is None)
    assert ordinary_outputs(session.files.outputs)[0].optional is not required
    if required:
        with pytest.raises(FileNotFoundError, match="was not created"):
            collect_fixture(session)
    else:
        collect_fixture(session)
    assert ordinary_outputs(session.files.outputs)[0].availability_state == ("failed" if required else "skipped")
    assert local.read_text() == "previous result"


@pytest.mark.parametrize("shared", [False, True])
def test_literal_mapping_root_agrees_between_cleanup_and_discovery(tmp_path, shared):
    from kkrunner import ExecutionSpec
    from tests._helpers import project_request
    from kkrunner.files.availability import discover_result_files, prepare_target_outputs
    from kkrunner.files import FileMapping
    from kkrunner.runs import WorkingDirectory
    from .transfer_helpers import LoopbackFileTransfer as _OperationLoopbackTransport

    local = tmp_path / "local[1]"
    target = tmp_path / "remote[1]"
    local.mkdir()
    if shared:
        target.symlink_to(local, target_is_directory=True)
    else:
        target.mkdir()
    decoy = tmp_path / "remote1"
    decoy.mkdir()
    for root in (target, decoy):
        (root / "old.dat").write_text("old")
        (root / "cache.dat").write_text("cache")
    mapping = FileMapping(local, target, shared_filesystem=shared)
    files = FileManifest(
        mapping=mapping,
        outputs=OutputFiles(
            declarations=(FileEntry(local / "*.dat", target / "*.dat", kind="pattern"),),
            caches=(FileEntry(local / "cache*.dat", target / "cache*.dat", kind="pattern"),)))
    directory = WorkingDirectory(str(local), str(target))
    request = project_request(ExecutionSpec.from_declarations(("true",),directory=local),
                              directory, files, selected={})
    prepare_target_outputs(request)
    assert not (target / "old.dat").exists()
    assert (target / "cache.dat").read_text() == "cache"
    assert (decoy / "old.dat").read_text() == "old"
    (target / "new.dat").write_text("new")
    result, _ = discover_result_files(files, remote_target=None if shared else _OperationLoopbackTransport())
    assert [(entry.local_path, entry.remote_path) for entry in result.outputs.entries] == [
        (str(local / "new.dat"), str(target / "new.dat")),
    ]
    assert [(entry.local_path, entry.remote_path) for entry in result.outputs.caches] == [
        (str(local / "cache.dat"), str(target / "cache.dat")),
    ]
    from kkrunner.runs.conflicts import submission_conflicts
    from kkrunner.runs.records import RunRecord
    from kkrunner.targets import SshTarget
    from dataclasses import replace
    owner = RunRecord.new(directory=local, remote_directory=target, target=SshTarget("cluster"),
        files=replace(files, mapping=replace(mapping, filesystem_id="fs")))
    for root, expected in ((target, True), (decoy, False)):
        writer = RunRecord.new(directory=local, remote_directory=target, target=SshTarget("peer"),
            files=FileManifest(mapping=replace(mapping, filesystem_id="fs"),
                outputs=OutputFiles(declarations=(FileEntry(remote_path=root / "new.dat"),))))
        assert submission_conflicts(owner, writer) is expected
        assert submission_conflicts(writer, owner) is expected


@pytest.mark.parametrize("case", ["fresh", "frozen", "changed"])
def test_local_import_freezes_members_before_capturing_content(tmp_path, monkeypatch, case):
    from kkrunner.files.availability import capture_local_manifest, materialize_local_manifest

    primary = tmp_path / "input.inp"
    stdout = tmp_path / "run.out"
    result = tmp_path / "part-a.dat"
    protected = tmp_path / "part-input.dat"
    for path in (primary, stdout, result, protected):
        path.write_text(path.name)
    from kkrunner.files import FileSpec
    from kkrunner.files import versions
    from kkrunner.files.versions import FileVersion, FileVersionCaptureError

    directory = tmp_path / "data"
    directory.mkdir()
    (directory / "member").write_text("input")
    files = FileManifest.from_declarations(directory=tmp_path, input_file=primary,
        input_files=(FileSpec(directory, kind="directory"), "part-input*.dat"),
        output_file=stdout, output_files=("part-*.dat",))
    observed = FileVersion.capture(stdout, digest=False)
    selected = files if case == "fresh" else materialize_local_manifest(files)
    if case != "fresh":
        assert selected.input.version is selected.outputs.stdout.version is None
        (tmp_path / "part-b.dat").write_text("not part of the selected result")
    if case == "changed":
        stdout.write_text("changed after parsing")
        with pytest.raises(FileVersionCaptureError, match="File identity changed before capture"):
            capture_local_manifest(selected, versions={str(stdout): observed})
        return
    with monkeypatch.context() as patch:
        if case == "fresh":
            patch.setattr(versions, "file_fingerprint", lambda path: pytest.fail(f"Repeated stat: {path}"))
        captured = capture_local_manifest(selected, versions={str(stdout): observed})
    assert captured.outputs.stdout.version.fingerprint == observed.fingerprint
    assert captured.input_declarations is captured.outputs.declarations is None
    assert {entry.local_path for entry in captured.inputs} == {str(primary), str(directory), str(directory / "member"), str(protected)}
    assert captured.outputs.captured_at is not None
    assert captured.input.version.is_current(primary)
    assert captured.outputs.stdout.version.is_current(stdout)
    member, = ordinary_outputs(captured.outputs)
    assert member.local_path == str(result)
    assert member.version.is_current(result)
    assert capture_local_manifest(captured) is captured
    from dataclasses import replace
    for changes in ({"input_members": (captured.input,)},
                    {"outputs": OutputFiles(declarations=None, members=(captured.outputs.stdout,))}):
        partial = replace(FileManifest(input_declarations=None), **changes)
        with pytest.raises(FileVersionCaptureError, match="new manifest without recorded identities"):
            capture_local_manifest(partial)


@pytest.mark.parametrize("remote, kind", [(False, "pattern"), (True, "tree")])
def test_cache_expansion_cannot_reclassify_explicit_output(tmp_path, remote, kind):
    from kkrunner.files.availability import discover_result_files
    from kkrunner.files.manifest import FileMapping
    from .transfer_helpers import LoopbackFileTransfer as _OperationLoopbackTransport

    local, target = tmp_path / "local", tmp_path / "target"
    root = target if remote else local
    (root / "cache").mkdir(parents=True)
    (root / "cache" / "result.dat").write_text("result")
    declaration = "cache/*.dat" if kind == "pattern" else "cache"
    mapping = FileMapping(local, target) if remote else None
    def entry(name, **kwargs):
        return FileEntry(local / name, target / name if remote else None, **kwargs)
    files = FileManifest(mapping=mapping, outputs=OutputFiles(
        declarations=(entry("cache/result.dat"),),
        caches=(entry(declaration, kind=kind),),
    ))
    with pytest.raises(ValueError, match="Conflicting result roles"):
        discover_result_files(files, remote_target=_OperationLoopbackTransport() if remote else None)
    assert files.outputs.declarations is not None
    assert files.outputs.members == ()


