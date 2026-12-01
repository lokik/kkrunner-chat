"""The same result declaration policy applies before local or remote capture."""
from pathlib import Path

import pytest

from tests._helpers import named_outputs, ordinary_outputs
from ._helpers import collect_fixture, file_fixture
from kkrunner.files import OutputFiles

from kkrunner.files.availability import materialize_results, result_discovery_plan
from kkrunner.files.manifest import FileEntry, FileManifest


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("kind", ["pattern", "tree"])
@pytest.mark.parametrize("role, optional, require_outputs", [
    ("output", False, True),
    ("output", True, True),
    ("output", False, False),
    ("cache", False, True),
])
def test_result_plan_classifies_missing_declarations(tmp_path, remote, kind, role, optional, require_outputs):
    local, target = tmp_path / "local", tmp_path / "remote"
    first = FileEntry(local / "first*.dat", target / "first*.dat", kind="pattern", availability_state="pending")
    name = "missing*" if kind == "pattern" else "missing-dir"
    missing = FileEntry(local / name, target / name, kind=kind,
                        optional=optional, availability_state="pending")
    files = FileManifest(outputs=OutputFiles(declarations=(first, missing) if role == "output" else (first,), caches=(missing,) if role == "cache" else ()))
    observations = [
        ("output", first, [(str((target if remote else local) / "first-one.dat"), "file")]),
        (role, missing, []),
    ]
    mapping = (lambda path: local / Path(path).name) if remote else None
    required = role == "output" and not optional and require_outputs

    if remote and required:
        reason = "directory did not exist" if kind == "tree" else "pattern did not match any files"
        with pytest.raises(FileNotFoundError, match=reason):
            materialize_results(files, observations, remote_to_local=mapping,
                                   require_outputs=require_outputs)
        # No successful prefix of a failed remote discovery becomes a plan.
        assert ordinary_outputs(files.outputs)[0] == first
        assert all(entry.kind in ("pattern", "tree") for _, entries in files.outputs.result_groups() for entry in entries)
        return

    result = materialize_results(files, observations, remote_to_local=mapping,
                                    require_outputs=require_outputs)
    assert (result.outputs.declarations is None)
    assert materialize_results(result, observations, remote_to_local=mapping,
                                  require_outputs=require_outputs) is result
    member, = [entry for entry in ordinary_outputs(result.outputs) if entry.local_path == str(local / "first-one.dat")]
    assert member.kind == "file"
    assert member.availability_state == ("pending" if remote else "available")
    assert (result.outputs.first_failed_file is not None) == required
    remaining = [entry for entry in (*ordinary_outputs(result.outputs), *result.outputs.caches, *result.outputs.failed_declarations)
                 if entry.local_path == missing.local_path]
    if required:
        assert remaining[0].availability_state == "failed"
    elif kind == "tree":
        assert remaining[0].availability_state == "skipped"
        assert remaining[0].kind == "directory"
    else:
        assert not remaining


@pytest.mark.parametrize("remote", [False, True])
def test_result_discovery_requests_keep_roles_and_literal_kinds(tmp_path, remote):
    local, target = tmp_path / "local", tmp_path / "remote"
    stream = FileEntry(local / "out", target / "out", availability_state="available")
    pattern = FileEntry(local / "part*", target / "part*", kind="pattern")
    alias = FileEntry(local / "alias" / "part*", target / "part*", kind="pattern", optional=True)
    literal = FileEntry(local / "part*", target / "part*", kind="file")
    tree = FileEntry(local / "tree", target / "tree", kind="tree")
    excluded = FileEntry(local / "scratch", target / "scratch", kind="tree", collect=False)
    done = FileEntry(local / "done", target / "done", availability_state="available")
    remote_only = FileEntry(remote_path=target / "cache")
    files = FileManifest(outputs=named_outputs((pattern, alias, literal, tree, done),
                                              caches=(remote_only, pattern), stdout=stream,
                                              uncollected=(excluded,)))

    declarations, requests = result_discovery_plan(files.outputs, remote=remote)
    assert [(role, entry) for role, entry, _ in declarations] == (
        ([] if remote else [("output", literal)]) + [
            ("output", pattern), ("output", alias), ("output", tree), ("cache", pattern),
        ]
    )
    expected = [(str(target / "part*"), "pattern"), (str(target / "tree"), "tree")] if remote else [
        (str(local / "part*"), "file"), (str(local / "part*"), "pattern"),
        (str(local / "alias" / "part*"), "pattern"), (str(local / "tree"), "tree"),
    ]
    assert requests == dict.fromkeys(expected)
    assert list(requests) == expected
    assert all(request in requests for _, _, request in declarations)


@pytest.mark.parametrize("remote", [False, True])
def test_result_discovery_rejects_kind_conflict_with_known_literal(tmp_path, remote):
    local, target = tmp_path / "local", tmp_path / "remote"
    tree = FileEntry(local / "tree", target / "tree" if remote else None, kind="tree")
    literal = FileEntry(local / "tree" / "member", target / "tree" / "member" if remote else None,
                        kind="directory")
    files = FileManifest(outputs=OutputFiles(declarations=(tree, literal)))
    root = target if remote else local
    matches = [(str(root / "tree"), "directory"), (str(root / "tree" / "member"), "file")]
    mapping = (lambda path: local / Path(path).relative_to(target)) if remote else None
    with pytest.raises(ValueError, match="Conflicting concrete member identity"):
        materialize_results(files, [("output", tree, matches)], remote_to_local=mapping)
    assert ordinary_outputs(files.outputs) == (tree, literal)


@pytest.mark.parametrize("remote", [False, True])
def test_result_discovery_promotes_known_member_without_replacing_identity(tmp_path, remote):
    local, target = tmp_path / "local", tmp_path / "remote"
    declaration = FileEntry(local / "part*", target / "part*" if remote else None, kind="pattern")
    known = FileEntry(local / "part-one", target / "part-one" if remote else None, optional=True,
                      availability_state="available", write=True)
    files = FileManifest(outputs=OutputFiles(declarations=(known, declaration)))
    match = str((target if remote else local) / "part-one")
    mapping = (lambda path: local / Path(path).name) if remote else None
    result = materialize_results(files, [("output", declaration, [(match, "file")])],
                                    remote_to_local=mapping)
    member, = ordinary_outputs(result.outputs)
    assert member.local_path == known.local_path
    assert member.remote_path == known.remote_path
    assert member.write
    assert member.availability_state == "available"
    assert not member.optional


@pytest.mark.parametrize("kind", ["file", "pattern"])
def test_collection_and_capture_require_materialized_outputs(tmp_path, kind):
    from kkrunner.files.availability import snapshot_result_files
    from kkrunner.targets import LocalTarget

    entry = FileEntry(tmp_path / "result", kind=kind)
    files = FileManifest(outputs=OutputFiles(declarations=(entry,)))
    session = file_fixture(LocalTarget(), files)
    with pytest.raises(ValueError, match="materialized output membership"):
        collect_fixture(session)
    with pytest.raises(ValueError, match="materialized output membership"):
        snapshot_result_files(files, sync=False)
    assert session.files is files


@pytest.mark.parametrize("kind", ["empty", "uncollected", "remote_only", "output", "cache", "failed"])
def test_collection_mapping_validation_uses_result_membership(tmp_path, kind):
    from kkrunner.client.file_session import validate_collection
    from kkrunner.targets import SshTarget

    entry = FileEntry(tmp_path / "result", collect=kind != "uncollected")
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


@pytest.mark.parametrize("remote", [False, True])
def test_discovery_freezes_members_without_observing_remote_literals(tmp_path, remote):
    from kkrunner.files.availability import discover_result_files
    from kkrunner.files.manifest import FileMapping
    from .test_remote import _OperationLoopbackTransport

    local, target = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    target.mkdir()
    source = target if remote else local
    (source / "part-a.dat").write_text("result")
    (source / "literal.dat").write_text("literal")
    files = FileManifest(
        mapping=FileMapping(local, target) if remote else None,
        outputs=OutputFiles(declarations=(
            FileEntry(local / "part-*.dat", target / "part-*.dat" if remote else None, kind="pattern"),
            FileEntry(local / "literal.dat", target / "literal.dat" if remote else None),
        )))
    endpoint = _OperationLoopbackTransport() if remote else None
    frozen = discover_result_files(files, remote_target=endpoint)
    assert (frozen.outputs.declarations is None)
    literal, member = ordinary_outputs(frozen.outputs)
    assert literal.local_path == str(local / "literal.dat")
    assert literal.availability_state == (None if remote else "available")
    assert member.local_path == str(local / "part-a.dat")
    assert member.availability_state == ("pending" if remote else "available")
    (source / "part-b.dat").write_text("later")
    assert discover_result_files(frozen, remote_target=endpoint) is frozen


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


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("required_first", [False, True])
def test_overlapping_expansions_keep_member_order_roles_and_requirements(tmp_path, remote, required_first):
    local, target = tmp_path / "local", tmp_path / "remote"
    root = target if remote else local
    explicit = FileEntry(local / "explicit", target / "explicit",
                         availability_state="available")
    optional = FileEntry(local / "part-*", target / "part-*", kind="pattern", optional=True)
    required = FileEntry(local / "part-[ab]", target / "part-[ab]", kind="pattern")
    cache = FileEntry(local / "cache-*", target / "cache-*", kind="pattern")
    declarations = (required, optional) if required_first else (optional, required)
    files = FileManifest(outputs=OutputFiles(declarations=(explicit, *declarations), caches=(cache,)))
    matches = {
        optional: [(str(root / name), "file") for name in ("part-b", "part-a", "part-c")],
        required: [(str(root / name), "file") for name in ("part-a", "part-b")],
        cache: [(str(root / "cache-one"), "file")],
    }
    observations = [("output", declarations[0], matches[declarations[0]]),
                    ("cache", cache, matches[cache]),
                    ("output", declarations[1], matches[declarations[1]])]
    mapping = (lambda path: local / Path(path).name) if remote else None
    result = materialize_results(files, observations, remote_to_local=mapping)
    members = ordinary_outputs(result.outputs)
    order = ("part-a", "part-b", "part-c") if required_first else ("part-b", "part-a", "part-c")
    assert [entry.local_path for entry in members] == [explicit.local_path, *(str(local / name) for name in order)]
    assert members[0] is explicit
    assert [entry.optional for entry in members[1:]] == [False, False, True]
    cache_member, = result.outputs.caches
    assert cache_member.local_path == str(local / "cache-one")
    assert cache_member.optional


@pytest.mark.parametrize("return_code, optional, required", [
    (1, False, False), (None, False, False),
    (0, True, False), (0, False, True),
])
def test_missing_remote_literal_uses_frozen_output_requirement(tmp_path, return_code, optional, required):
    from kkrunner.execution import ExecutionStatus, RunState
    from kkrunner.files.manifest import FileMapping
    from ._helpers import discover_fixture
    from .test_remote import _OperationLoopbackTransport

    local, remote = tmp_path / "local.out", tmp_path / "remote.out"
    files = FileManifest(
        mapping=FileMapping(tmp_path, tmp_path),
        outputs=OutputFiles(declarations=(FileEntry(local, remote, optional=optional, availability_state="pending"),)))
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
    assert not local.exists()


@pytest.mark.parametrize("shared", [False, True])
def test_literal_mapping_root_agrees_between_cleanup_and_discovery(tmp_path, shared):
    from kkrunner import ExecutionSpec
    from kkrunner.client.execution_request import target_request
    from kkrunner.files.availability import discover_result_files, prepare_target_outputs
    from kkrunner.files import FileMapping
    from kkrunner.runs import WorkingDirectory
    from .test_remote import _OperationLoopbackTransport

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
    request = target_request(ExecutionSpec.from_declarations(("true",),directory=local),
                             directory, files, selected_entries=())
    prepare_target_outputs(request)
    assert not (target / "old.dat").exists()
    assert (target / "cache.dat").read_text() == "cache"
    assert (decoy / "old.dat").read_text() == "old"
    (target / "new.dat").write_text("new")
    result = discover_result_files(files, remote_target=None if shared else _OperationLoopbackTransport())
    assert [(entry.local_path, entry.remote_path) for entry in result.outputs.entries] == [
        (str(local / "new.dat"), str(target / "new.dat")),
    ]
    assert [(entry.local_path, entry.remote_path) for entry in result.outputs.caches] == [
        (str(local / "cache.dat"), str(target / "cache.dat")),
    ]



def test_frozen_local_membership_is_not_observed_again(tmp_path):
    from kkrunner.files.availability import discover_result_files

    path = tmp_path / "later.dat"
    files = FileManifest(outputs=OutputFiles(declarations=None,members=(FileEntry(path, availability_state="pending"),)))
    path.write_text("later bytes")
    assert discover_result_files(files) is files
    assert files.outputs.entries[0].availability_state == "pending"


@pytest.mark.parametrize("failed", [False, True])
def test_cache_baseline_is_not_pending_or_selected_membership(tmp_path, failed):
    local, remote = tmp_path / "local", tmp_path / "remote"
    declaration = FileEntry(local / "cache-*", remote / "cache-*", kind="pattern",
                            availability_state="pending")
    old = str(remote / "cache-old")
    baseline = ((old, (1, 2, 3)),)
    files = FileManifest(outputs=OutputFiles(caches=(declaration,), cache_baselines=baseline))
    assert files.outputs.caches == (declaration,)
    assert {entry.remote_path for entry in files.namespace_entries() if not entry.is_pattern()} == {old}
    if failed:
        result = files.with_outputs(files.outputs.publish_results(pending=("failed", "discovery failed")))
        assert not result.outputs.caches
        assert result.outputs.declarations is None
        assert {entry.remote_path for entry in result.namespace_entries()} == {old}
    else:
        new = str(remote / "cache-new")
        result = materialize_results(files, [("cache", declaration, [(new, "file")])],
                                        remote_to_local=lambda path: local / Path(path).name)
        assert (result.outputs.declarations is None)
        assert {entry.remote_path for entry in result.outputs.caches} == {new}
        assert {entry.remote_path for entry in result.namespace_entries()} == {old, new}
        captured = result.with_outputs(result.outputs.publish_results(captured_at="now"))
        assert not captured.outputs.cache_baselines
        assert {entry.remote_path for entry in captured.outputs.caches} == {old, new}


def test_overlapping_result_sources_cannot_select_same_local_destination(tmp_path):
    local, remote = tmp_path / "local", tmp_path / "remote"
    declaration = FileEntry(local / "part*", remote / "part*", kind="pattern")
    literal = FileEntry(local / "part-one", remote / "other", optional=True)
    files = FileManifest(outputs=OutputFiles(declarations=(literal, declaration)))
    with pytest.raises(ValueError, match="Conflicting concrete member identity"):
        materialize_results(files, [
            ("output", declaration, [(str(remote / "part-one"), "file")]),
        ], remote_to_local=lambda path: local / Path(path).name)


def test_local_import_freezes_members_before_capturing_content(tmp_path):
    from kkrunner.files.availability import capture_local_manifest, materialize_local_manifest

    primary = tmp_path / "input.inp"
    stdout = tmp_path / "run.out"
    result = tmp_path / "part-a.dat"
    for path in (primary, stdout, result):
        path.write_text(path.name)
    files = FileManifest.from_declarations(directory=tmp_path, input_file=primary,
                                           output_file=stdout, output_files=("part-*.dat",))
    selected = materialize_local_manifest(files)
    assert selected.input_declarations is None
    assert selected.outputs.declarations is None
    assert selected.input.version is None
    assert selected.outputs.stdout.version is None

    (tmp_path / "part-b.dat").write_text("not part of the selected result")
    captured = capture_local_manifest(selected)
    assert captured.outputs.captured_at is not None
    assert captured.input.version.is_current(primary)
    assert captured.outputs.stdout.version.is_current(stdout)
    member, = ordinary_outputs(captured.outputs)
    assert member.local_path == str(result)
    assert member.version.is_current(result)
    assert capture_local_manifest(captured) is captured



def test_import_rejects_conflicting_captured_identity(tmp_path):
    from dataclasses import replace
    from kkrunner.files.availability import capture_local_manifest, materialize_local_manifest
    from kkrunner.files.versions import FileVersion, FileVersionCaptureError

    path = tmp_path / "run.out"
    path.write_text("first identity")
    files = materialize_local_manifest(FileManifest.from_declarations(output_file=path))
    previous = FileVersion.capture(path, require_digest=True)
    files = files.with_outputs(files.outputs.publish_results({str(path): {"version": previous}}))
    path.write_text("second identity")
    supplied = FileVersion.capture(path, require_digest=True)
    with pytest.raises(FileVersionCaptureError, match="Conflicting captured identity"):
        capture_local_manifest(files, versions={str(path): supplied})
    assert files.outputs.stdout.version is previous


def test_import_keeps_current_captured_identity(tmp_path):
    from kkrunner.files.availability import capture_local_manifest, materialize_local_manifest
    from kkrunner.files.versions import FileVersion

    path = tmp_path / "run.out"
    path.write_text("same contents")
    files = materialize_local_manifest(FileManifest.from_declarations(output_file=path))
    previous = FileVersion.capture(path, require_digest=True)
    files = files.with_outputs(files.outputs.publish_results({str(path): {"version": previous}}))
    captured = capture_local_manifest(files)
    assert captured.outputs.stdout.version is previous



def test_import_observation_is_not_a_published_receipt(tmp_path):
    from kkrunner.files.availability import capture_local_manifest, materialize_local_manifest
    from kkrunner.files.versions import FileVersion, FileVersionCaptureError

    path = tmp_path / "run.out"
    path.write_text("original")
    selection = materialize_local_manifest(FileManifest.from_declarations(output_file=path))
    observed = FileVersion.capture(path, digest=False)
    captured = capture_local_manifest(selection, versions={str(path): observed})
    assert captured.outputs.stdout.version.digest is not None
    assert captured.outputs.stdout.version.fingerprint == observed.fingerprint

    published = selection.with_outputs(selection.outputs.publish_results({str(path): {"version": observed}}))
    with pytest.raises(FileVersionCaptureError):
        capture_local_manifest(published)
    assert published.outputs.stdout.version is observed


def test_local_staging_and_import_share_concrete_capture(tmp_path):
    from kkrunner.files.availability import materialize_local_manifest, capture_local_manifest
    from kkrunner.files import FileSpec
    from kkrunner.client.file_session import _stage_inputs
    from kkrunner.files.availability import materialize_inputs
    from kkrunner.targets import LocalTarget

    directory = tmp_path / "data"
    directory.mkdir()
    (directory / "member").write_text("input")
    declaration = FileManifest.from_declarations(input_files=(FileSpec(directory, kind="directory"),))
    plan, inputs = materialize_inputs(declaration)
    imported = capture_local_manifest(materialize_local_manifest(declaration))
    staged = _stage_inputs(LocalTarget(), declaration, plan, inputs, sync=False)
    assert staged.input_members == imported.input_members
    assert staged.input_declarations is imported.input_declarations is None


@pytest.mark.parametrize("required", [False, True])
def test_overlapping_trees_and_patterns_publish_each_member_once(tmp_path, required):
    from kkrunner.files.availability import discover_result_files

    root = tmp_path / "outer"
    inner = root / "inner"
    inner.mkdir(parents=True)
    (inner / "a.dat").write_text("result")
    (root / "out").write_text("stream")
    files = FileManifest(outputs=OutputFiles(
        declarations=(FileEntry(root / "out"), FileEntry(inner, kind="tree", optional=True),
                      FileEntry(root, kind="tree"), FileEntry(root / "**" / "*.dat", kind="pattern")),
        stdout_index=0,
    ))
    frozen = discover_result_files(files, require_outputs=required)
    members = frozen.outputs.members
    assert [entry.local_path for entry in members] == [
        str(root / "out"), str(inner), str(root), str(inner / "a.dat"),
    ]
    assert frozen.outputs.stdout is members[0]
    assert all(entry.optional is not required for entry in members)
    assert all(entry.kind in ("file", "directory") and entry.availability_state == "available"
               for entry in members)
    assert discover_result_files(frozen, require_outputs=not required) is frozen


def test_import_observes_each_declaration_once(tmp_path, monkeypatch):
    from kkrunner.files import availability

    source = tmp_path / "input"
    result = tmp_path / "result.dat"
    source.write_text("input")
    result.write_text("result")
    files = FileManifest.from_declarations(directory=tmp_path, input_file=source,
                                           output_files=("*.dat",))
    requests = []
    discover = availability.discover_members

    def observe(declarations, **kwargs):
        requests.append(tuple(declarations))
        return discover(declarations, **kwargs)

    monkeypatch.setattr(availability, "discover_members", observe)
    selected = availability.materialize_local_manifest(files)
    assert selected.input_declarations is selected.outputs.declarations is None
    assert {entry.local_path for entry in selected.input_members} == {str(source)}
    assert {entry.local_path for entry in selected.outputs.members} == {str(result)}
    assert len(requests) == 1
    assert set(requests[0]) == {(str(source), "file"), (str(tmp_path / "*.dat"), "pattern")}
    assert availability.materialize_local_manifest(selected) is selected
    assert len(requests) == 1


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("kind", ["pattern", "tree"])
def test_cache_expansion_cannot_reclassify_explicit_output(tmp_path, remote, kind):
    from kkrunner.files.availability import discover_result_files
    from kkrunner.files.manifest import FileMapping
    from .test_remote import _OperationLoopbackTransport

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


@pytest.mark.parametrize("required_first", [False, True])
def test_literal_result_requirement_does_not_depend_on_declaration_order(tmp_path, required_first):
    from kkrunner.files.availability import discover_result_files

    path = tmp_path / "missing.dat"
    required, optional = FileEntry(path), FileEntry(path, optional=True)
    declarations = (required, optional) if required_first else (optional, required)
    files = FileManifest(outputs=OutputFiles(declarations=declarations))
    resolved = discover_result_files(files)
    entry, = resolved.outputs.members
    assert not entry.optional
    assert entry.availability_state == "failed"
    assert resolved.outputs.first_failed_file is entry
