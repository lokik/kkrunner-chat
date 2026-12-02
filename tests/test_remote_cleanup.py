from tests._helpers import named_outputs, ordinary_outputs
from kkrunner.files import OutputFiles
"""Guarded remote deletion operates on exact persisted files, without a remote install."""
import asyncio
import sys
from types import SimpleNamespace

import pytest

from kkrunner.backends.config import BackendConfig
from kkrunner.client.file_access import deletion_candidates, inspect_remote_files, delete_remote_files
from kkrunner.targets.contracts import Operation
from kkrunner.files.manifest import FileEntry, FileManifest
from kkrunner.files.queries import remote_file_cleanup
from kkrunner.runs import WorkingDirectory

from .transfer_helpers import LoopbackSshTransport


def test_remote_cleanup_guards_changed_and_missing_files(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    keep = root / "keep.out"
    remove = root / "remove.out"
    keep.write_text("keep")
    remove.write_text("remove")
    preview = remote_file_cleanup(dict.fromkeys(map(str, (keep, remove)), "file"))
    assert [item["status"] for item in preview] == ["ok", "ok"]
    keep.write_text("changed")
    result = remote_file_cleanup(
        dict.fromkeys(map(str, (keep, remove)), "file"),
        expected={entry["path"]: entry for entry in preview},
    )
    assert [item["status"] for item in result] == ["changed", "deleted"]
    assert keep.exists() and not remove.exists()
    assert remote_file_cleanup({str(remove): "file"})[0]["status"] == "missing"


@pytest.mark.parametrize("legacy_type", [list, tuple])
def test_remote_cleanup_rejects_legacy_confirmation_without_deleting(tmp_path, legacy_type):
    path = tmp_path / "result.out"
    path.write_text("keep")
    preview = remote_file_cleanup({str(path): "file"})[0]
    legacy = legacy_type(preview["fingerprint"])
    reply = remote_file_cleanup({str(path): "file"}, expected={str(path): legacy})[0]
    assert reply["status"] == "changed"
    assert path.read_text() == "keep"
    assert remote_file_cleanup(
        {str(path): "file"}, expected={str(path): preview},
    )[0]["status"] == "deleted"


def test_remote_cleanup_rejects_symlink_paths_and_mismatched_kinds(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("untouched")
    (root / "nested").mkdir()
    (root / "alias").symlink_to(outside)
    (root / "linked").symlink_to(tmp_path, target_is_directory=True)
    paths = [
        str(root), str(root / "alias"),
        str(root / "linked" / "outside"), str(root / "nested"),
    ]
    outcomes = remote_file_cleanup(
        {path: ("directory" if path == str(root / "nested") else "file") for path in paths},
    )
    assert [item["status"] for item in outcomes] == [
        "skipped", "skipped", "skipped", "ok",
    ]
    assert outcomes[-1]["kind"] == "directory"
    assert outside.exists()
    assert (root / "nested").is_dir()


def test_remote_cleanup_uses_ssh_standalone_protocol_without_agent(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    path = root / "a file 'with spaces'.out"
    path.write_text("data")
    ssh = LoopbackSshTransport()

    async def verify():
        operation = Operation.standalone(remote_file_cleanup)
        preview = await ssh.call_async(operation, {str(path): "file"})
        assert preview[0]["status"] == "ok"
        deleted = await ssh.call_async(
            operation, {str(path): "file"},
            expected={str(path): preview[0]},
        )
        assert deleted[0]["status"] == "deleted"

    asyncio.run(verify())
    assert not path.exists()


# Cleanup tests attach an in-memory loopback transport; a persisted record
# intentionally allows only exact reconstructible transport implementations.
@pytest.mark.parametrize("backend_name", ["direct", "removed-backend"])
def test_remote_cleanup_respects_selected_manifest_paths_and_kinds(tmp_path, backend_name):
    work = tmp_path / "calculation"
    shared = tmp_path / "shared-storage"
    nested, external, member = work / "output/partial.dat", shared / "tau-files/Fe.tau", work / "result[1].dat"
    tree = shared / "whole-tree"
    rogue, unlisted, pattern = work / "not-declared.out", external.parent / "other-run.tau", work / "result*.dat"
    neighbor = shared / "other-project.tau"
    wrong_file, wrong_directory = work / "listed-file", work / "listed-directory"
    unrelated = str(work / "unrelated")
    kept = (rogue, unlisted, neighbor, pattern, wrong_directory)
    for path in (nested, external, member, tree / "nested/one.tau", *kept):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("data")
    wrong_file.mkdir()
    record = SimpleNamespace(
        execution=SimpleNamespace(
            target=LoopbackSshTransport(),
            directory=WorkingDirectory(str(tmp_path), str(work)),
            backend=BackendConfig(backend_name),
        ),
        files=FileManifest(outputs=OutputFiles(declarations=(
            *(FileEntry(remote_path=str(path)) for path in (nested, external, member, wrong_file)),
            *(FileEntry(remote_path=str(path), kind="directory") for path in (tree, wrong_directory)),
            FileEntry(remote_path=str(pattern), kind="pattern"),
        ))),
    )
    for path in (rogue, unlisted, pattern):
        with pytest.raises(ValueError, match="declared remote manifest"):
            delete_remote_files(record, {str(path): {}})
    contradictory = FileManifest(outputs=OutputFiles(declarations=(
        FileEntry(remote_path=unrelated), FileEntry(remote_path=unrelated, kind="directory"),
    )))
    with pytest.raises(ValueError, match="Contradictory declared kinds"):
        deletion_candidates(contradictory, remote=True)
    observed = inspect_remote_files(record)
    assert {item["path"] for item in observed if item["status"] == "skipped"} == {
        str(wrong_file), str(wrong_directory)}
    selected = tuple(map(str, (nested, external, member, tree)))
    preview = tuple(item for item in observed if item["status"] == "ok")
    assert {item["path"] for item in preview} == set(selected)
    directory = next(item for item in preview if item["path"] == str(tree))
    assert directory["kind"] == "directory" and directory["contents"]
    deleted = delete_remote_files(record, {item["path"]: item for item in preview})
    assert {item["path"] for item in deleted} == set(selected)
    assert all(item["status"] == "deleted" for item in deleted)
    assert not any(path.exists() for path in (nested, external, member, tree))
    assert all(path.read_text() == "data" for path in kept)
    assert wrong_file.is_dir() and external.parent.is_dir()


def test_rootless_operation_rejects_symlinked_tau_paths(tmp_path):
    """A declared file whose parent is a symlink is not automatically safe."""
    actual = tmp_path / "scratch"
    actual.mkdir()
    tau = actual / "Fe.tau"
    tau.write_text("tau")
    alias = tmp_path / "TAUDIR"
    alias.symlink_to(actual, target_is_directory=True)
    replies = remote_file_cleanup({str(alias / "Fe.tau"): "file"})
    assert replies[0]["status"] == "skipped"
    assert tau.exists()



def test_explicit_directory_removes_complete_tree_but_not_adjacent_files(tmp_path):
    import os
    root = tmp_path / "work"
    taudir = root / "tau"
    (taudir / "deep").mkdir(parents=True)
    (taudir / "deep" / "Fe.tau").write_text("tau")
    (taudir / "other.dat").write_text("data")
    outside = root / "neighbor.txt"
    outside.write_text("keep")
    linked_target = tmp_path / "outside.txt"
    linked_target.write_text("also keep")
    (taudir / "alias").symlink_to(linked_target)
    preview = remote_file_cleanup(
        {str(taudir): "directory"},
    )
    assert preview[0]["kind"] == "directory"
    assert {os.path.relpath(entry["path"], str(taudir)) for entry in preview[0]["contents"]} == {
        "deep", os.path.join("deep", "Fe.tau"), "other.dat", "alias",
    }
    expected = {str(taudir): preview[0]}
    deleted = remote_file_cleanup(
        {str(taudir): "directory"}, expected=expected,
    )
    assert deleted[0]["status"] == "deleted"
    assert not taudir.exists()
    assert outside.exists() and linked_target.exists()


def test_cleanup_never_reinterprets_declared_file_or_directory(tmp_path):
    root = tmp_path / "scratch"
    root.mkdir()
    real_file = root / "metadata.dir"
    real_file.write_text("regular despite suffix")
    real_directory = root / "tau"
    (real_directory / "nested").mkdir(parents=True)
    (real_directory / "nested" / "result.tau").write_text("keep")
    paths = (str(real_file), str(real_directory))
    mismatches = remote_file_cleanup(
        {str(real_file): "directory", str(real_directory): "file"},
    )
    assert all(item["status"] == "skipped" for item in mismatches)
    assert all("Declared" in item["message"] for item in mismatches)
    assert real_file.read_text() == "regular despite suffix"
    assert (real_directory / "nested" / "result.tau").exists()

    preview = remote_file_cleanup({
        str(real_file): "file", str(real_directory): "directory",
    })
    assert [item["kind"] for item in preview] == ["file", "directory"]
    expected = {
        item["path"]: item for item in preview
    }
    deleted = remote_file_cleanup(
        {str(real_file): "directory", str(real_directory): "file"}, expected=expected,
    )
    assert all(item["status"] == "skipped" for item in deleted)
    assert real_file.is_file() and real_directory.is_dir()


def test_manifest_retains_directory_type_from_task_declaration(tmp_path):
    from kkrunner import FileSpec
    from kkrunner.files.manifest import FileManifest
    from kkrunner import ExecutionSpec

    spec = ExecutionSpec.from_declarations(
        ["true"],
        directory=str(tmp_path),
        output_files=(
            FileSpec("tau", kind="directory"),
            FileSpec("filename.dir"),
        ),
    )
    manifest = spec.files
    kinds = {entry.local_path: entry.kind for entry in ordinary_outputs(manifest.outputs)}
    assert kinds[str(tmp_path / "tau")] == "tree"
    assert kinds[str(tmp_path / "filename.dir")] == "file"
    from dataclasses import asdict
    assert FileManifest.from_dict(asdict(manifest)) == manifest
    with pytest.raises(ValueError, match="kind"):
        FileSpec("invalid", kind="other")


def test_endpoint_cleanup_keeps_symbolic_confirmation_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / "result.out"
    path.write_text("result")
    symbolic = "~/result.out"
    absolute = str(path)
    transport = LoopbackSshTransport()

    async def no_home_query(self):
        raise AssertionError("Cleanup must resolve its path inside the target operation")

    monkeypatch.setattr(LoopbackSshTransport, "home_directory", no_home_query)
    record = SimpleNamespace(
        execution=SimpleNamespace(target=transport),
        files=FileManifest(outputs=OutputFiles(declarations=(
            FileEntry(remote_path=symbolic),
            FileEntry(remote_path=absolute, kind="directory"),
        ))),
    )
    assert deletion_candidates(record.files, remote=True) == {symbolic: "file", absolute: "directory"}
    preview = {item["path"]: item for item in inspect_remote_files(record)}
    assert preview[symbolic]["status"] == "ok" and preview[absolute]["status"] == "skipped"
    deleted = delete_remote_files(record, {symbolic: preview[symbolic]})
    assert deleted[0]["path"] == symbolic
    assert deleted[0]["status"] == "deleted"
    assert not path.exists()


def test_endpoint_cleanup_does_not_normalize_away_parent_traversal(tmp_path):
    path = tmp_path / "result.out"
    path.write_text("keep")
    (tmp_path / "nested").mkdir()
    declared = str(tmp_path / "nested" / ".." / "result.out")
    transport = LoopbackSshTransport()
    record = SimpleNamespace(
        execution=SimpleNamespace(target=transport),
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(remote_path=declared),))),
    )
    assert deletion_candidates(record.files, remote=True) == {declared: "file"}
    preview = inspect_remote_files(record)
    assert preview[0]["status"] == "skipped"
    assert "Parent traversal" in preview[0]["message"]
    assert path.read_text() == "keep"


def test_cleanup_refuses_filesystem_root_before_walking(monkeypatch):
    import os

    def unexpected_walk(path):
        pytest.fail("Cleanup must not enumerate the filesystem root")

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", unexpected_walk)
        reply = remote_file_cleanup({"/": "directory"})[0]
    assert reply["status"] == "skipped"
    assert "filesystem root" in reply["message"]


def test_empty_or_invalid_remote_cleanup_does_not_contact_target(tmp_path, monkeypatch):
    from kkrunner.targets import SshTarget

    class Offline(SshTarget):
        def call(self, *args, **kwargs):
            pytest.fail("Cleanup must not contact the target")

    monkeypatch.setattr("kkrunner.support.client_loop._client_loop",
                        lambda *a, **k: pytest.fail("Cleanup needs no event loop"))
    record = SimpleNamespace(
        execution=SimpleNamespace(target=Offline("unreachable")),
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(local_path=str(tmp_path / "local-only")),))),
    )
    assert inspect_remote_files(record) == ()
    assert delete_remote_files(record, {}) == ()
    with pytest.raises(ValueError, match="declared remote manifest"):
        delete_remote_files(record, {None: {}})


@pytest.mark.parametrize("changed", [None, "root", "nested"])
def test_directory_cleanup_confirms_nested_contents_once(tmp_path, monkeypatch, changed):
    import os
    import shutil

    root = tmp_path / "tree"
    nested = root / "nested"
    nested.mkdir(parents=True)
    (nested / "original").write_text("data")
    other = tmp_path / "other"
    other.mkdir()
    (other / "data").touch()
    paths = (str(nested / "original"), str(other), "/" + str(root), str(nested), str(root))
    kinds = dict(zip(paths, ("file", "directory", "directory", "directory", "directory")))
    preview = remote_file_cleanup(kinds)
    assert preview[0]["fingerprint"] == next(
        item["fingerprint"] for item in preview[-1]["contents"] if item["path"] == paths[0])
    changed_path = (root if changed == "root" else nested) / "new"
    if changed:
        changed_path.write_text("unreviewed data")
    scandir = os.scandir
    visits = []
    removed = []

    def observe(path):
        if isinstance(path, (str, bytes, os.PathLike)):
            visits.append(os.fsdecode(path))
        return scandir(path)

    # Separate the confirmation scan from shutil.rmtree's own traversal.
    monkeypatch.setattr(shutil, "rmtree", lambda path: removed.append(path))
    monkeypatch.setattr(os, "scandir", observe)
    replies = remote_file_cleanup(kinds, expected=dict(zip(paths, preview)),
                                  require_all=True)
    reply = replies[-1]
    if changed:
        assert reply["status"] == "changed"
        assert not removed
        assert changed_path.read_text() == "unreviewed data"
    else:
        assert [item["status"] for item in replies] == ["deleted"] * 5
        assert visits == [str(other), str(root), str(nested)]
        assert removed == [str(other), str(root)]


@pytest.mark.parametrize("failure", [PermissionError, FileNotFoundError])
def test_directory_cleanup_rejects_incomplete_tree_and_preserves_link_identity(tmp_path, monkeypatch, failure):
    import os

    root = tmp_path / "tree"
    nested = root / "nested"
    nested.mkdir(parents=True)
    (nested / "data").write_text("data")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_text("keep")
    (root / "alias").symlink_to(outside, target_is_directory=True)
    (root / "z").touch()
    kinds = {str(root): "directory"}

    preview, = remote_file_cleanup(kinds)
    assert [(os.path.relpath(item["path"], root), item["kind"]) for item in preview["contents"]] == [
        ("alias", "symlink"), ("nested", "directory"),
        (os.path.join("nested", "data"), "file"), ("z", "file"),
    ]

    scandir = os.scandir
    def unreadable(path):
        if path == str(nested):
            raise failure("cannot read nested directory")
        return scandir(path)

    monkeypatch.setattr(os, "scandir", unreadable)
    reply, = remote_file_cleanup(kinds, expected={str(root): preview})
    assert reply["status"] == "skipped"
    assert (nested / "data").read_text() == "data"
    assert (outside / "keep").read_text() == "keep"


def test_cleanup_uses_concrete_manifest_roles_not_collection_policy(tmp_path):
    transport = LoopbackSshTransport()
    stream = tmp_path / "stdout[1].log"
    scratch = tmp_path / "scratch.dat"
    cache = tmp_path / "remote-cache.dat"
    for path in (stream, scratch, cache):
        path.write_text("result")
    files = FileManifest(
        outputs=named_outputs((FileEntry(tmp_path / "*.dat", tmp_path / "*.dat", kind="pattern"),
                             FileEntry(tmp_path / "tree", tmp_path / "tree", kind="tree")),
                            caches=(FileEntry(remote_path=cache),), uncollected=(FileEntry(scratch, scratch),), stdout=FileEntry(stream, stream)),
        input_declarations=(FileEntry(tmp_path / "input"),))
    record = SimpleNamespace(execution=SimpleNamespace(target=transport), files=files)
    paths = tuple(map(str, (stream, scratch, cache)))
    assert deletion_candidates(files) == {
        str(stream): "file", str(scratch): "file", str(tmp_path / "tree"): "directory",
        str(tmp_path / "input"): "file",
    }
    assert deletion_candidates(files, remote=True) == {
        str(stream): "file", str(scratch): "file", str(cache): "file",
        str(tmp_path / "tree"): "directory",
    }
    review = inspect_remote_files(record)
    assert {item["path"] for item in review} == set(paths) | {str(tmp_path / "tree")}
    assert {item["path"] for item in review if item["status"] == "ok"} == set(paths)
    assert all(item["status"] == "deleted" for item in delete_remote_files(
        record, {item["path"]: item for item in review if item["status"] == "ok"},
    ))
    assert not any(path.exists() for path in (stream, scratch, cache))


@pytest.mark.parametrize("lost_reply", [False, True])
def test_remote_cleanup_timeout_does_not_retry_or_invent_result(tmp_path, monkeypatch, lost_reply):
    transport = LoopbackSshTransport()
    path = tmp_path / "result.out"
    path.write_text("result")
    record = SimpleNamespace(
        execution=SimpleNamespace(target=transport),
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(remote_path=str(path)),))),
    )
    original = transport.call
    timeouts = []

    def call(self, operation, *args, rpc_timeout=None, **kwargs):
        timeouts.append(rpc_timeout)
        result = original(operation, *args, rpc_timeout=rpc_timeout, **kwargs)
        if lost_reply and rpc_timeout == 45:
            raise TimeoutError("Reply lost after remote deletion")
        return result

    monkeypatch.setattr(LoopbackSshTransport, "call", call)
    monkeypatch.setattr("kkrunner.support.client_loop._client_loop",
                        lambda: pytest.fail("Cleanup must not start the client loop"))
    preview, = inspect_remote_files(record)
    if lost_reply:
        with pytest.raises(TimeoutError, match="Reply lost"):
            delete_remote_files(record, {str(path): preview})
    else:
        deleted, = delete_remote_files(record, {str(path): preview})
        assert deleted["status"] == "deleted"
    assert timeouts == [15, 45]
    assert not path.exists()



@pytest.mark.parametrize("change", ["contents", "mode", "unchanged"])
def test_local_cleanup_checks_complete_fingerprints_before_any_removal(tmp_path, change):
    import os
    from kkrunner.files.fingerprints import file_fingerprint

    first, second = tmp_path / "first", tmp_path / "second"
    first.write_text("first")
    second.write_text("before")
    paths = tuple(map(str, (first, second)))
    preview = remote_file_cleanup(dict.fromkeys(paths, "file"))
    assert preview[1]["fingerprint"] == list(file_fingerprint(second))
    if change == "contents":
        info = second.stat()
        second.write_text("after!")
        os.utime(second, ns=(info.st_atime_ns, info.st_mtime_ns))
    elif change == "mode":
        second.chmod(second.stat().st_mode ^ 0o100)
    result = remote_file_cleanup(dict.fromkeys(paths, "file"), expected=dict(zip(paths, preview)), require_all=True)
    if change == "unchanged":
        assert [item["status"] for item in result] == ["deleted", "deleted"]
        assert not first.exists() and not second.exists()
    else:
        assert [item["status"] for item in result] == ["skipped", "changed"]
        assert first.exists() and second.exists()

