from kkrunner.files import OutputDeclarations
"""Guarded remote deletion operates on exact persisted files, without a remote install."""
from kkrunner import FilePlan
import asyncio
import sys
from types import SimpleNamespace

import pytest

from kkrunner.backends.config import BackendConfig
from kkrunner.client import FileAccess
from kkrunner.targets.contracts import Operation
from kkrunner.files.manifest import FileEntry, FileManifest
from kkrunner.files.queries import remote_file_cleanup
from kkrunner.runs import WorkingDirectory

from .test_ssh_direct import LoopbackSshTransport


def _identity(reply):
    return {reply_key: reply[reply_key] for reply_key in (
        "kind", "mtime_ns", "size", "device", "inode", "contents",
    )}


def test_remote_cleanup_guards_changed_and_missing_files(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    keep = root / "keep.out"
    remove = root / "remove.out"
    keep.write_text("keep")
    remove.write_text("remove")
    preview = remote_file_cleanup([str(keep), str(remove)], str(root))
    assert [item["status"] for item in preview] == ["ok", "ok"]
    keep.write_text("changed")
    result = remote_file_cleanup(
        [str(keep), str(remove)], str(root),
        expected={entry["path"]: _identity(entry) for entry in preview},
    )
    assert [item["status"] for item in result] == ["changed", "deleted"]
    assert keep.exists() and not remove.exists()
    assert remote_file_cleanup([str(remove)], str(root))[0]["status"] == "missing"


@pytest.mark.parametrize("legacy_type", [list, tuple])
def test_remote_cleanup_rejects_legacy_confirmation_without_deleting(tmp_path, legacy_type):
    path = tmp_path / "result.out"
    path.write_text("keep")
    preview = remote_file_cleanup((str(path),))[0]
    legacy = legacy_type(preview[key] for key in ("mtime_ns", "size", "device", "inode"))
    reply = remote_file_cleanup((str(path),), expected={str(path): legacy})[0]
    assert reply["status"] == "changed"
    assert path.read_text() == "keep"
    assert remote_file_cleanup(
        (str(path),), expected={str(path): _identity(preview)},
    )[0]["status"] == "deleted"


def test_remote_cleanup_rejects_unrelated_paths_symlinks_and_directories(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("untouched")
    (root / "nested").mkdir()
    (root / "alias").symlink_to(outside)
    (root / "linked").symlink_to(tmp_path, target_is_directory=True)
    paths = [
        str(outside), str(root), str(root / "alias"),
        str(root / "linked" / "outside"), str(root / "nested"),
    ]
    outcomes = remote_file_cleanup(
        paths, str(root), kinds={path: ("directory" if path == str(root / "nested") else "file") for path in paths},
    )
    assert [item["status"] for item in outcomes] == [
        "skipped", "skipped", "skipped", "skipped", "ok",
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
        preview = await ssh.call_async(operation, (str(path),), str(root))
        assert preview[0]["status"] == "ok"
        deleted = await ssh.call_async(
            operation, (str(path),), str(root),
            expected={str(path): _identity(preview[0])},
        )
        assert deleted[0]["status"] == "deleted"

    asyncio.run(verify())
    assert not path.exists()


# Cleanup tests attach an in-memory loopback transport; a persisted record
# intentionally allows only exact reconstructible transport implementations.
@pytest.mark.parametrize("backend_name", ["direct", "removed-backend"])
def test_file_access_cleanup_rejects_paths_not_in_manifest(tmp_path, backend_name):
    root = tmp_path / "run"
    root.mkdir()
    path = root / "result.out"
    rogue = root / "not-declared.out"
    path.write_text("result")
    rogue.write_text("important")
    transport = LoopbackSshTransport()
    access = FileAccess(transport)
    record = SimpleNamespace(
        execution=SimpleNamespace(
            target=transport,
            directory=WorkingDirectory(str(tmp_path), str(root)),
            backend=BackendConfig(backend_name),
        ),
        files=FileManifest(outputs=OutputDeclarations((FileEntry(remote_path=str(path)),))),
    )
    with pytest.raises(ValueError, match="declared remote manifest"):
        access.inspect_remote_files(record, (str(rogue),))
    preview = access.inspect_remote_files(record, (str(path),))
    assert preview[0]["status"] == "ok"
    results = access.delete_remote_files(record, {str(path): _identity(preview[0])})
    assert results[0]["status"] == "deleted"
    assert not path.exists()
    assert rogue.exists()



def test_manifest_file_in_nested_or_external_tau_directory_is_deletable(tmp_path):
    """TAUDIR may live under TAUPATH instead of the execution directory."""
    workdir = tmp_path / "calculation"
    workdir.mkdir()
    nested = workdir / "output" / "partial.dat"
    nested.parent.mkdir()
    nested.write_text("subdirectory")
    taupath = tmp_path / "shared-storage"
    taudir = taupath / "tau-files"
    taudir.mkdir(parents=True)
    taufile = taudir / "Fe.tau"
    taufile.write_text("tau")
    unlisted = taudir / "other-run.tau"
    unlisted.write_text("do not delete")

    access = FileAccess(LoopbackSshTransport())
    record = SimpleNamespace(
        execution=SimpleNamespace(
            target=access.target,
            directory=WorkingDirectory(str(tmp_path), str(workdir)),
            backend=BackendConfig(),
        ),
        files=FileManifest(outputs=OutputDeclarations((
            FileEntry(remote_path=str(nested)),
            FileEntry(remote_path=str(taufile)),
        ))),
    )
    selected = (str(nested), str(taufile))
    preview = access.inspect_remote_files(record, selected)
    assert {item["path"] for item in preview} == set(selected)
    assert all(item["status"] == "ok" for item in preview)
    with pytest.raises(ValueError, match="declared remote manifest"):
        access.inspect_remote_files(record, (str(unlisted),))

    deleted = access.delete_remote_files(
        record, {item["path"]: _identity(item) for item in preview},
    )
    assert all(item["status"] == "deleted" for item in deleted)
    assert not nested.exists() and not taufile.exists()
    assert unlisted.read_text() == "do not delete"
    assert taudir.is_dir()  # Cleanup never removes whole directories.


def test_rootless_operation_rejects_symlinked_tau_paths(tmp_path):
    """A declared file whose parent is a symlink is not automatically safe."""
    actual = tmp_path / "scratch"
    actual.mkdir()
    tau = actual / "Fe.tau"
    tau.write_text("tau")
    alias = tmp_path / "TAUDIR"
    alias.symlink_to(actual, target_is_directory=True)
    replies = remote_file_cleanup((str(alias / "Fe.tau"),))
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
        [str(taudir)], root=str(root), kinds={str(taudir): "directory"},
    )
    assert preview[0]["kind"] == "directory"
    assert {os.path.relpath(entry["path"], str(taudir)) for entry in preview[0]["contents"]} == {
        "deep", os.path.join("deep", "Fe.tau"), "other.dat", "alias",
    }
    expected = {str(taudir): {key: preview[0][key] for key in (
        "kind", "mtime_ns", "size", "device", "inode", "contents",
    )}}
    deleted = remote_file_cleanup(
        (str(taudir),), str(root), expected=expected,
        kinds={str(taudir): "directory"},
    )
    assert deleted[0]["status"] == "deleted"
    assert not taudir.exists()
    assert outside.exists() and linked_target.exists()


def test_directory_cleanup_rejects_unreviewed_new_content(tmp_path):
    root = tmp_path / "work"
    taudir = root / "tau"
    taudir.mkdir(parents=True)
    (taudir / "first").write_text("data")
    review = remote_file_cleanup(
        (str(taudir),), kinds={str(taudir): "directory"},
    )[0]
    (taudir / "later").write_text("new data")
    expected = {str(taudir): {key: review[key] for key in (
        "kind", "mtime_ns", "size", "device", "inode", "contents",
    )}}
    outcome = remote_file_cleanup(
        (str(taudir),), expected=expected,
        kinds={str(taudir): "directory"},
    )
    assert outcome[0]["status"] == "changed"
    assert (taudir / "later").exists()


def test_ssh_endpoint_deletes_recorded_directory_recursively(tmp_path):
    local = tmp_path / "local"
    work = tmp_path / "work"
    taupath = tmp_path / "shared"
    taudir = taupath / "tau"
    local.mkdir()
    work.mkdir()
    (taudir / "nested").mkdir(parents=True)
    (taudir / "nested" / "one.tau").write_text("tau")
    other = taupath / "other-project.tau"
    other.write_text("keep")
    access = FileAccess(LoopbackSshTransport())
    record = SimpleNamespace(
        execution=SimpleNamespace(
            target=access.target,
            directory=WorkingDirectory(str(local), str(work)),
            backend=BackendConfig(),
        ),
        files=FileManifest(outputs=OutputDeclarations((FileEntry(remote_path=str(taudir), kind="directory"),))),
    )
    preview = access.inspect_remote_files(record, (str(taudir),))
    assert preview[0]["kind"] == "directory"
    assert preview[0]["contents"]
    expected = {str(taudir): {key: preview[0][key] for key in (
        "kind", "mtime_ns", "size", "device", "inode", "contents",
    )}}
    results = access.delete_remote_files(record, expected)
    assert results[0]["status"] == "deleted"
    assert not taudir.exists() and other.exists()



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
        paths, kinds={str(real_file): "directory", str(real_directory): "file"},
    )
    assert all(item["status"] == "skipped" for item in mismatches)
    assert all("Declared" in item["message"] for item in mismatches)
    assert real_file.read_text() == "regular despite suffix"
    assert (real_directory / "nested" / "result.tau").exists()

    preview = remote_file_cleanup(paths, kinds={
        str(real_file): "file", str(real_directory): "directory",
    })
    assert [item["kind"] for item in preview] == ["file", "directory"]
    expected = {
        item["path"]: {k: item[k] for k in (
            "kind", "mtime_ns", "size", "device", "inode", "contents",
        )} for item in preview
    }
    deleted = remote_file_cleanup(
        paths, expected=expected,
        kinds={str(real_file): "directory", str(real_directory): "file"},
    )
    assert all(item["status"] == "skipped" for item in deleted)
    assert real_file.is_file() and real_directory.is_dir()


def test_endpoint_requires_declared_kind_not_actual_filesystem_type(tmp_path):
    root = tmp_path / "scratch"
    root.mkdir()
    declared_file = root / "listed-file"
    declared_file.mkdir()
    declared_directory = root / "listed-directory"
    declared_directory.write_text("file instead of expected directory")
    transport = LoopbackSshTransport()
    access = FileAccess(transport)
    record = SimpleNamespace(
        execution=SimpleNamespace(
            target=transport,
            directory=WorkingDirectory(str(tmp_path), str(root)),
            backend=BackendConfig(),
        ),
        files=FileManifest(outputs=OutputDeclarations((
            FileEntry(remote_path=str(declared_file), kind="file"),
            FileEntry(remote_path=str(declared_directory), kind="directory"),
        ))),
    )
    replies = access.inspect_remote_files(
        record, (str(declared_file), str(declared_directory)),
    )
    assert all(item["status"] == "skipped" for item in replies)
    assert declared_file.is_dir() and declared_directory.is_file()


def test_manifest_retains_directory_type_from_task_declaration(tmp_path):
    from kkrunner import FileSpec
    from kkrunner.files.manifest import FileManifest
    from kkrunner import ExecutionSpec

    spec = ExecutionSpec(
        ["true"],
        file_plan=FilePlan(
        directory=str(tmp_path),
        output_files=(
            FileSpec("tau", kind="directory"),
            FileSpec("filename.dir"),
        ),
    ),
    )
    manifest = FileManifest.from_plan(spec.file_plan)
    kinds = {entry.local_path: entry.kind for entry in manifest.outputs}
    assert kinds[str(tmp_path / "tau")] == "directory"
    assert kinds[str(tmp_path / "filename.dir")] == "file"
    assert FileManifest(outputs=OutputDeclarations(({"remote_path": "/tmp/legacy"},))).outputs[0].kind == "file"
    with pytest.raises(ValueError, match="kind"):
        FileSpec("invalid", kind="other")


def test_endpoint_cleanup_keeps_symbolic_confirmation_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / "result.out"
    path.write_text("result")
    symbolic = "~/result.out"
    absolute = str(path)
    transport = LoopbackSshTransport()
    access = FileAccess(transport)

    async def no_home_query(self):
        raise AssertionError("Cleanup must resolve its path inside the target operation")

    monkeypatch.setattr(LoopbackSshTransport, "home_directory", no_home_query)
    record = SimpleNamespace(
        execution=SimpleNamespace(target=transport),
        files=FileManifest(outputs=OutputDeclarations((
            FileEntry(remote_path=symbolic),
            FileEntry(remote_path=absolute, kind="directory"),
        ))),
    )
    preview = access.inspect_remote_files(record, (symbolic, absolute))
    assert [item["path"] for item in preview] == [symbolic, absolute]
    assert [item["status"] for item in preview] == ["ok", "skipped"]
    deleted = access.delete_remote_files(record, {symbolic: _identity(preview[0])})
    assert deleted[0]["path"] == symbolic
    assert deleted[0]["status"] == "deleted"
    assert not path.exists()


def test_endpoint_cleanup_does_not_normalize_away_parent_traversal(tmp_path):
    path = tmp_path / "result.out"
    path.write_text("keep")
    (tmp_path / "nested").mkdir()
    declared = str(tmp_path / "nested" / ".." / "result.out")
    transport = LoopbackSshTransport()
    access = FileAccess(transport)
    record = SimpleNamespace(
        execution=SimpleNamespace(target=transport),
        files=FileManifest(outputs=OutputDeclarations((FileEntry(remote_path=declared),))),
    )
    preview = access.inspect_remote_files(record, (declared,))
    assert preview[0]["status"] == "skipped"
    assert "Parent traversal" in preview[0]["message"]
    assert path.read_text() == "keep"


def test_cleanup_refuses_filesystem_root_before_walking(monkeypatch):
    import os

    def unexpected_walk(path):
        pytest.fail("Cleanup must not enumerate the filesystem root")

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", unexpected_walk)
        reply = remote_file_cleanup(("/",), kinds={"/": "directory"})[0]
    assert reply["status"] == "skipped"
    assert "filesystem root" in reply["message"]


def test_remote_cleanup_distinguishes_pattern_from_concrete_member(tmp_path):
    local = tmp_path / "local"
    remote = tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    pattern = remote / "result*.dat"
    member = remote / "result[1].dat"
    pattern.write_text("not a discovered member")
    member.write_text("actual result")
    transport = LoopbackSshTransport()
    access = FileAccess(transport)
    declaration = FileEntry(local / pattern.name, pattern, kind="pattern")
    concrete = FileEntry(local / member.name, member)
    record = SimpleNamespace(
        execution=SimpleNamespace(
            target=transport,
            directory=WorkingDirectory(str(local), str(remote)),
            backend=BackendConfig(),
        ),
        files=FileManifest(outputs=OutputDeclarations((declaration, concrete))),
    )
    assert record.files.concrete_entries == (concrete,)
    with pytest.raises(ValueError, match="declared remote manifest"):
        access.inspect_remote_files(record, (str(pattern),))
    with pytest.raises(ValueError, match="declared remote manifest"):
        access.delete_remote_files(record, {str(pattern): {
            "kind": "file", "mtime_ns": 0, "size": 0, "device": 0, "inode": 0, "contents": [],
        }})
    review = access.inspect_remote_files(record, (str(member),))
    assert review[0]["status"] == "ok"
    assert access.delete_remote_files(record, {str(member): _identity(review[0])})[0]["status"] == "deleted"
    assert pattern.read_text() == "not a discovered member"
    assert not member.exists()


def test_empty_remote_cleanup_does_not_contact_target(monkeypatch):
    from kkrunner.targets import SshTarget

    class Offline(SshTarget):
        def call(self, *args, **kwargs):
            raise ConnectionError("offline")

    transport = Offline("unreachable")
    access = FileAccess(transport)
    monkeypatch.setattr("kkrunner.support.client_loop._client_loop",
                        lambda *a, **k: pytest.fail("Empty cleanup needs no event loop"))
    record = SimpleNamespace(execution=SimpleNamespace(target=transport), files=FileManifest())
    assert access.inspect_remote_files(record, iter(())) == ()
    assert access.delete_remote_files(record, {}) == ()


def test_remote_cleanup_checks_kinds_of_selected_paths_only(tmp_path):
    path = tmp_path / "selected"
    path.write_text("result")
    unrelated = str(tmp_path / "unrelated")
    transport = LoopbackSshTransport()
    access = FileAccess(transport)
    record = SimpleNamespace(
        execution=SimpleNamespace(target=transport),
        files=FileManifest(outputs=OutputDeclarations((
            FileEntry(remote_path=str(path)),
            FileEntry(remote_path=unrelated),
            FileEntry(remote_path=unrelated, kind="directory"),
        ))),
    )
    preview = access.inspect_remote_files(record, (str(path),))
    assert preview[0]["status"] == "ok"
    with pytest.raises(ValueError, match="Contradictory declared kinds"):
        access.inspect_remote_files(record, (unrelated,))
    assert access.delete_remote_files(record, {str(path): _identity(preview[0])})[0]["status"] == "deleted"
    assert not path.exists()

def test_remote_cleanup_rejects_missing_remote_identity(tmp_path, monkeypatch):
    transport = LoopbackSshTransport()
    record = SimpleNamespace(
        execution=SimpleNamespace(target=transport),
        files=FileManifest(outputs=OutputDeclarations((FileEntry(local_path=str(tmp_path / "local-only")),))),
    )
    monkeypatch.setattr("kkrunner.support.client_loop._client_loop",
                        lambda *a, **k: pytest.fail("Invalid cleanup needs no event loop"))
    with pytest.raises(ValueError, match="declared remote manifest"):
        FileAccess(transport).inspect_remote_files(record, (None,))


def test_directory_cleanup_checks_nested_changes_before_removal(tmp_path):
    root = tmp_path / "tree"
    nested = root / "nested"
    nested.mkdir(parents=True)
    (nested / "original").write_text("data")
    kinds = {str(root): "directory"}
    preview, = remote_file_cleanup((str(root),), kinds=kinds)
    # The root's own metadata is unchanged by a new grandchild.
    (nested / "new").write_text("unreviewed data")
    reply, = remote_file_cleanup((str(root),), kinds=kinds,
                                 expected={str(root): preview})
    assert reply["status"] == "changed"
    assert (nested / "new").read_text() == "unreviewed data"


def test_directory_cleanup_does_not_repeat_confirmed_tree_scan(tmp_path, monkeypatch):
    import os

    root = tmp_path / "tree"
    nested = root / "nested"
    nested.mkdir(parents=True)
    (nested / "original").write_text("data")
    kinds = {str(root): "directory"}
    preview, = remote_file_cleanup((str(root),), kinds=kinds)
    scandir = os.scandir
    visits = []
    def observe(path):
        if isinstance(path, (str, bytes, os.PathLike)):
            visits.append(os.fsdecode(path))
        return scandir(path)

    # Separate the confirmation scan from shutil.rmtree's own traversal.
    import shutil
    removed = []
    monkeypatch.setattr(shutil, "rmtree", lambda path: removed.append(path))
    monkeypatch.setattr(os, "scandir", observe)
    reply, = remote_file_cleanup((str(root),), kinds=kinds,
                                 expected={str(root): preview})
    assert reply["status"] == "deleted"
    assert visits == [str(root), str(nested)]
    assert removed == [str(root)]


def test_directory_cleanup_rejects_incomplete_tree_and_preserves_link_identity(tmp_path, monkeypatch):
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

    preview, = remote_file_cleanup((str(root),), kinds=kinds)
    assert [(os.path.relpath(item["path"], root), item["kind"]) for item in preview["contents"]] == [
        ("alias", "symlink"), ("nested", "directory"),
        (os.path.join("nested", "data"), "file"), ("z", "file"),
    ]

    scandir = os.scandir
    def unreadable(path):
        if path == str(nested):
            raise PermissionError("cannot read nested directory")
        return scandir(path)

    monkeypatch.setattr(os, "scandir", unreadable)
    reply, = remote_file_cleanup((str(root),), kinds=kinds, expected={str(root): preview})
    assert reply["status"] == "skipped"
    assert (nested / "data").read_text() == "data"
    assert (outside / "keep").read_text() == "keep"


def test_cleanup_uses_concrete_manifest_roles_not_collection_policy(tmp_path):
    transport = LoopbackSshTransport()
    access = FileAccess(transport)
    stream = tmp_path / "stdout[1].log"
    scratch = tmp_path / "scratch.dat"
    cache = tmp_path / "remote-cache.dat"
    for path in (stream, scratch, cache):
        path.write_text("result")
    files = FileManifest(
        stdout=FileEntry(stream, stream),
        outputs=OutputDeclarations((FileEntry(scratch, scratch, collect=False),), caches=(FileEntry(remote_path=cache),)),
    )
    record = SimpleNamespace(execution=SimpleNamespace(target=transport), files=files)
    paths = tuple(map(str, (stream, scratch, cache)))
    review = access.inspect_remote_files(record, paths)
    assert tuple(item["path"] for item in review) == paths
    assert all(item["status"] == "ok" for item in review)
    with pytest.raises(ValueError, match="distinct"):
        access.inspect_remote_files(record, (paths[0], paths[0]))
    assert all(item["status"] == "deleted" for item in access.delete_remote_files(
        record, {item["path"]: _identity(item) for item in review},
    ))
    assert not any(path.exists() for path in (stream, scratch, cache))


def test_remote_cleanup_uses_synchronous_transport_timeout(tmp_path, monkeypatch):
    transport = LoopbackSshTransport()
    path = tmp_path / "result.out"
    path.write_text("result")
    record = SimpleNamespace(
        execution=SimpleNamespace(target=transport),
        files=FileManifest(outputs=OutputDeclarations((FileEntry(remote_path=str(path)),))),
    )
    from kkrunner.support import client_loop

    original = transport.call
    timeouts = []

    def call(self, operation, *args, rpc_timeout=None, **kwargs):
        timeouts.append(rpc_timeout)
        return original(operation, *args, rpc_timeout=rpc_timeout, **kwargs)

    monkeypatch.setattr(LoopbackSshTransport, "call", call)
    monkeypatch.setattr(client_loop, "_client_loop",
                        lambda: pytest.fail("Cleanup must not start the client loop"))
    access = FileAccess(transport)
    preview, = access.inspect_remote_files(record, (str(path),))
    deleted, = access.delete_remote_files(record, {str(path): _identity(preview)})
    assert deleted["status"] == "deleted"
    assert timeouts == [15, 45]


def test_remote_delete_timeout_does_not_invent_result_or_retry(tmp_path, monkeypatch):
    transport = LoopbackSshTransport()
    path = tmp_path / "result.out"
    path.write_text("result")
    record = SimpleNamespace(
        execution=SimpleNamespace(target=transport),
        files=FileManifest(outputs=OutputDeclarations((FileEntry(remote_path=str(path)),))),
    )
    access = FileAccess(transport)
    preview, = access.inspect_remote_files(record, (str(path),))
    original = transport.call
    calls = []

    def lost_reply(self, operation, *args, **kwargs):
        calls.append(kwargs["rpc_timeout"])
        original(operation, *args, **kwargs)
        raise TimeoutError("Reply lost after remote deletion")

    monkeypatch.setattr(LoopbackSshTransport, "call", lost_reply)
    with pytest.raises(TimeoutError, match="Reply lost"):
        access.delete_remote_files(record, {str(path): _identity(preview)})
    assert calls == [45]
    assert not path.exists()
