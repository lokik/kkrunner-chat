from tests._helpers import named_outputs, ordinary_outputs
from ._helpers import collect_fixture, file_fixture
from kkrunner.files import OutputFiles
"""The same result declaration policy applies before local or remote capture."""
from pathlib import Path

import pytest

from kkrunner.files.availability import record_result_patterns, result_discovery_plan
from kkrunner.files.plan import FileEntry, FilePlan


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
    files = FilePlan(outputs=OutputFiles((first, missing) if role == "output" else (first,), caches=(missing,) if role == "cache" else ()),)
    observations = [
        ("output", first, [(str((target if remote else local) / "first-one.dat"), "file")]),
        (role, missing, []),
    ]
    mapping = (lambda path: local / Path(path).name) if remote else None
    required = role == "output" and not optional and require_outputs

    if remote and required:
        reason = "directory did not exist" if kind == "tree" else "pattern did not match any files"
        with pytest.raises(FileNotFoundError, match=reason):
            record_result_patterns(files, observations, remote_to_local=mapping,
                                   require_outputs=require_outputs)
        # No successful prefix of a failed remote discovery becomes a plan.
        assert ordinary_outputs(files.outputs)[0] == first
        assert all(entry.kind in ("pattern", "tree") for _, entries in files.outputs.result_groups() for entry in entries)
        return

    result = record_result_patterns(files, observations, remote_to_local=mapping,
                                    require_outputs=require_outputs)
    assert result.outputs.materialized
    assert result.with_outputs(result.outputs.freeze()) is result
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
    files = FilePlan( outputs=named_outputs((pattern, alias, literal, tree, excluded, done), caches=(remote_only, pattern), stdout=stream),)

    exact, expansions, requests = result_discovery_plan(files.outputs, remote=remote)
    assert [(role, entry) for role, entry, _ in exact] == ([] if remote else [("output", literal)])
    assert [(role, entry) for role, entry, _ in expansions] == [
        ("output", pattern), ("output", alias), ("output", tree), ("cache", pattern),
    ]
    expected = [(str(target / "part*"), "pattern"), (str(target / "tree"), "tree")] if remote else [
        (str(local / "part*"), "file"), (str(local / "part*"), "pattern"),
        (str(local / "alias" / "part*"), "pattern"), (str(local / "tree"), "tree"),
    ]
    assert requests == dict.fromkeys(expected)
    assert list(requests) == expected
    assert all(request in requests for _, _, request in exact + expansions)


@pytest.mark.parametrize("remote", [False, True])
def test_result_discovery_rejects_kind_conflict_with_known_literal(tmp_path, remote):
    local, target = tmp_path / "local", tmp_path / "remote"
    tree = FileEntry(local / "tree", target / "tree", kind="tree")
    literal = FileEntry(local / "tree" / "member", target / "tree" / "member", kind="directory")
    files = FilePlan(outputs=OutputFiles((tree, literal)))
    root = target if remote else local
    matches = [(str(root / "tree"), "directory"), (str(root / "tree" / "member"), "file")]
    mapping = (lambda path: local / Path(path).relative_to(target)) if remote else None
    with pytest.raises(ValueError, match="Conflicting result member kinds"):
        record_result_patterns(files, [("output", tree, matches)], remote_to_local=mapping)
    assert ordinary_outputs(files.outputs) == (tree, literal)


@pytest.mark.parametrize("remote", [False, True])
def test_result_discovery_promotes_known_member_without_replacing_identity(tmp_path, remote):
    local, target = tmp_path / "local", tmp_path / "remote"
    declaration = FileEntry(local / "part*", target / "part*", kind="pattern")
    known = FileEntry(local / "part-one", target / "part-one", optional=True,
                      availability_state="available", write=True)
    files = FilePlan(outputs=OutputFiles((known, declaration)))
    match = str((target if remote else local) / "part-one")
    mapping = (lambda path: local / Path(path).name) if remote else None
    result = record_result_patterns(files, [("output", declaration, [(match, "file")])],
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
    files = FilePlan(outputs=OutputFiles((entry,)))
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
    files = FilePlan(
        outputs=OutputFiles(
            (entry,) if kind in ("output", "uncollected") else (),
            caches=(entry,) if kind == "cache" else (FileEntry(remote_path="/remote/cache"),) if kind == "remote_only" else (),
            failed_declarations=(FileEntry(tmp_path / "*.dat", kind="pattern", availability_state="failed"),) if kind == "failed" else (),
        ),
    )

    if kind in ("output", "cache", "failed"):
        with pytest.raises(ValueError, match="requires a committed file mapping"):
            validate_collection(SshTarget("cluster"), files)
    else:
        validate_collection(SshTarget("cluster"), files)


@pytest.mark.parametrize("remote", [False, True])
def test_discovery_freezes_members_without_observing_remote_literals(tmp_path, remote):
    from kkrunner.files.availability import discover_result_files
    from kkrunner.files.plan import FileMapping
    from .test_remote import _OperationLoopbackTransport

    local, target = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    target.mkdir()
    source = target if remote else local
    (source / "part-a.dat").write_text("result")
    (source / "literal.dat").write_text("literal")
    files = FilePlan(
        mapping=FileMapping(local, target) if remote else None,
        outputs=OutputFiles((
            FileEntry(local / "part-*.dat", target / "part-*.dat" if remote else None, kind="pattern"),
            FileEntry(local / "literal.dat", target / "literal.dat" if remote else None),
        )),
    )
    endpoint = _OperationLoopbackTransport() if remote else None
    frozen = discover_result_files(files, remote_target=endpoint)
    assert frozen.outputs.materialized
    literal, member = ordinary_outputs(frozen.outputs)
    assert literal.local_path == str(local / "literal.dat")
    assert literal.availability_state == (None if remote else "available")
    assert member.local_path == str(local / "part-a.dat")
    assert member.availability_state == ("pending" if remote else "available")
    (source / "part-b.dat").write_text("later")
    assert discover_result_files(frozen, remote_target=endpoint) is frozen


def test_discovery_rejects_incomplete_target_reply(tmp_path):
    from kkrunner.files.availability import discover_result_files
    from kkrunner.files.plan import FileMapping

    local, remote = tmp_path / "local", tmp_path / "remote"
    files = FilePlan(
        mapping=FileMapping(local, remote),
        outputs=OutputFiles((
            FileEntry(local / "part-*.dat", remote / "part-*.dat", kind="pattern"),
            FileEntry(local / "other-*.dat", remote / "other-*.dat", kind="pattern"),
        )),
    )

    class Target:
        def call(self, operation, requests, **kwargs):
            return [[(str(remote / "part-a.dat"), "file")]]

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
    files = FilePlan(outputs=OutputFiles((explicit, *declarations), caches=(cache,)))
    matches = {
        optional: [(str(root / name), "file") for name in ("part-b", "part-a", "part-c")],
        required: [(str(root / name), "file") for name in ("part-a", "part-b")],
        cache: [(str(root / "cache-one"), "file")],
    }
    observations = [("output", declarations[0], matches[declarations[0]]),
                    ("cache", cache, matches[cache]),
                    ("output", declarations[1], matches[declarations[1]])]
    mapping = (lambda path: local / Path(path).name) if remote else None
    result = record_result_patterns(files, observations, remote_to_local=mapping)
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
    from kkrunner.files.plan import FileMapping
    from ._helpers import discover_fixture
    from .test_remote import _OperationLoopbackTransport

    local, remote = tmp_path / "local.out", tmp_path / "remote.out"
    files = FilePlan(
        mapping=FileMapping(tmp_path, tmp_path),
        outputs=OutputFiles((FileEntry(local, remote, optional=optional, availability_state="pending"),)),
    )
    session = file_fixture(_OperationLoopbackTransport(), files)
    status = ExecutionStatus(RunState.FAILED if return_code == 1 else RunState.FINISHED, return_code=return_code)
    discover_fixture(session, status)
    assert session.files.outputs.materialized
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
    from kkrunner import ExecutionSpec, FilePlan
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
    files = FilePlan(
        mapping=mapping,
        outputs=OutputFiles(
            (FileEntry(local / "*.dat", target / "*.dat", kind="pattern"),),
            caches=(FileEntry(local / "cache*.dat", target / "cache*.dat", kind="pattern"),),
        ),
    )
    directory = WorkingDirectory(str(local), str(target))
    request = target_request(ExecutionSpec.from_declarations(("true",), directory=local),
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
    files = FilePlan(outputs=OutputFiles((FileEntry(path, availability_state="pending"),),
                                            materialized=True))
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
    files = FilePlan(outputs=OutputFiles(caches=(declaration,), cache_baselines=baseline))
    assert files.outputs.caches == (declaration,)
    assert {entry.remote_path for entry in files.namespace_entries() if not entry.is_pattern()} == {old}
    if failed:
        result = files.with_outputs(files.outputs.publish_results(pending=("failed", "discovery failed")))
        assert not result.outputs.caches
        assert {entry.remote_path for entry in result.namespace_entries()} == {old}
    else:
        new = str(remote / "cache-new")
        result = record_result_patterns(files, [("cache", declaration, [(new, "file")])],
                                        remote_to_local=lambda path: local / Path(path).name)
        assert result.outputs.materialized
        assert {entry.remote_path for entry in result.outputs.caches} == {new}
        assert {entry.remote_path for entry in result.namespace_entries()} == {old, new}
        captured = result.with_outputs(result.outputs.publish_results(captured_at="now"))
        assert not captured.outputs.cache_baselines
        assert {entry.remote_path for entry in captured.outputs.caches} == {old, new}


def test_overlapping_result_sources_cannot_select_same_local_destination(tmp_path):
    local, remote = tmp_path / "local", tmp_path / "remote"
    declaration = FileEntry(local / "part*", remote / "part*", kind="pattern")
    literal = FileEntry(local / "part-one", remote / "other", optional=True)
    files = FilePlan(outputs=OutputFiles((literal, declaration)))
    with pytest.raises(ValueError, match="Conflicting concrete member identity"):
        record_result_patterns(files, [
            ("output", declaration, [(str(remote / "part-one"), "file")]),
        ], remote_to_local=lambda path: local / Path(path).name)
