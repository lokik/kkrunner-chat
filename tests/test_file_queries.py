"""Portable file service contracts and real CLI round trips."""

from kkrunner.targets.contracts import Operation
from kkrunner.files import FileMapping
import glob


import errno
import hashlib
import os
import stat
from pathlib import Path

import pytest

from kkrunner.files import FileFingerprint, queries
from kkrunner.files.transport import query_target_files
from kkrunner.targets import LocalTarget

from .transfer_helpers import LoopbackSshTransport as _LoopbackSshTransport


def _matching_paths(target, sources, root):

    sources = (sources,) if isinstance(sources, str) else sources
    groups = target.call(Operation.standalone(queries.discover_members),
                         [(source, "pattern") for source in sources], root=str(root))
    return tuple(sorted({path for group, error in groups for path, _ in group if error is None}))


@pytest.mark.parametrize("operation", ["resize", "replace", "disappear", "redirect", "fifo"])
def test_file_observation_rejects_changed_or_substituted_source(tmp_path, monkeypatch, operation):
    from dataclasses import replace
    from io import BytesIO
    from kkrunner.files.versions import FileState, FileVersion, FileVersionCaptureError
    from kkrunner.files.snapshots import stream_snapshot
    from kkrunner.files.transfer import send_archive

    path, other = tmp_path / "source", tmp_path / "other"
    path.write_bytes(b"old")
    captured = FileVersion.capture(path, strict=True)
    mutation = operation in ("resize", "replace", "disappear")
    fifo = operation == "fifo"
    calls = []
    if fifo and not hasattr(os, "mkfifo"):
        pytest.skip("requires POSIX FIFOs")
    if mutation:
        original = queries.open_regular_file

        def changed_during_hash(source, **kwargs):
            opened = original(source, **kwargs)
            calls.append(str(source))
            if len(calls) == 1:
                if operation == "resize":
                    path.write_bytes(b"new contents")
                elif operation == "replace":
                    info = path.stat()
                    other.write_bytes(b"new")
                    os.utime(other, ns=(info.st_atime_ns, info.st_mtime_ns))
                    other.replace(path)
                else:
                    path.unlink()
            return opened

        monkeypatch.setattr(queries, "open_regular_file", changed_during_hash)
    else:
        other.write_bytes(b"new")
        original_open = os.open

        def substituted(name, flags, *args, **kwargs):
            if os.fsdecode(name) == str(path):
                if fifo:
                    assert flags & os.O_NONBLOCK
                    path.unlink()
                    os.mkfifo(path)
                else:
                    name = other
            return original_open(name, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", substituted)
    if operation == "redirect":
        with pytest.raises(FileVersionCaptureError, match="stable contents"):
            FileVersion.capture(path, strict=True)
        assert not FileVersion.capture(path).available
        assert replace(captured, fingerprint=None).state(path) is FileState.OVERWRITTEN
        with pytest.raises(OSError) as exc:
            queries.file_digest(path)
        assert exc.value.errno == errno.EAGAIN
    reply = queries.query_files([str(path)], digest=True)[str(path)]
    if operation == "disappear":
        assert reply is None
    else:
        assert "digest" not in reply
        error = queries.decode_files({str(path): reply})[str(path)]
        assert isinstance(error, OSError) and error.errno == (errno.EINVAL if fifo else errno.EAGAIN)
        if mutation:
            assert "changed while observing" in str(error)
    if fifo:
        item = queries.query_files([path], digest=True)[str(path)]
        assert stat.S_ISFIFO(item["fingerprint"][2]) and "digest" not in item
        for observe in (lambda: send_archive(tmp_path, stream=BytesIO(), files={"source": ("source", False)}),
                        lambda: stream_snapshot(path, stream=BytesIO())):
            path.unlink()
            path.write_bytes(b"old")
            with pytest.raises(ValueError, match="not a regular file"):
                observe()
    if operation == "resize":
        path.write_bytes(b"old")
        calls.clear()
        expected = FileVersion.capture(path, digest=False)
        with pytest.raises(FileVersionCaptureError, match="File identity changed before capture"):
            FileVersion.capture(path, expected=expected)
        assert calls == [str(path)]
        path.write_bytes(b"old")
        calls.clear()
        captured = FileVersion.capture(path, strict=True)
        assert calls == [str(path)] * 2
        assert captured.digest == queries.file_digest(path) and captured.is_current(path)


@pytest.mark.parametrize("factory", [LocalTarget, lambda: _LoopbackSshTransport(isolated=True)])
def test_mixed_discovery_keeps_literal_names_and_membership(tmp_path, factory, monkeypatch):
    root = tmp_path / "work[1]"
    tree = root / "TAU[1]"
    (tree / "empty").mkdir(parents=True)
    (tree / ".hidden.dat").write_text("hidden")
    (root / ".hidden").mkdir()
    (root / ".hidden" / "other.dat").write_text("hidden")
    (tree / "a.dat").write_text("data")
    (root / "literal[1].dat").write_text("literal")
    (root / "literal1.dat").write_text("other")
    requests = [
        ("literal[1].dat", "file"), ("literal[1].dat", "pattern"),
        ("TAU[1]", "tree"), ("TAU*/**/*.dat", "pattern"),
        ("TAU[1]/empty", "tree"), ("absent", "tree"),
        ("TAU[1]", "tree"), ("TAU[1]/a.dat", "file"), ("TAU[1]/empty", "directory"),
        ("TAU[1]/a.dat", "directory"), ("./TAU*/**/*.dat", "pattern"),
        (str(root / "*.dat"), "pattern"), (str(root / glob.escape("literal[1].dat")), "pattern"),
        ("**/.*.dat", "pattern"), ("**/.hidden/*.dat", "pattern"),
    ]
    target = factory()
    operation = Operation.standalone(queries.discover_members)
    reply = target.call(operation, requests, root=str(root), digest=[("TAU[1]/a.dat", "file")], compare_sizes={str(tree / ".hidden.dat"): 4})
    assert all(error is None for _, error in reply)
    groups = [[(path, kind) for path, kind, _ in members] for members, _ in reply]
    evidence = {path: item for members, _ in reply for path, _, item in members}
    member, empty = [(str(tree / "a.dat"), "file")], [(str(tree / "empty"), "directory")]
    whole_tree = [(str(tree), "directory"), (str(tree / ".hidden.dat"), "file"), *member, *empty]
    assert groups == [
        [(str(root / "literal[1].dat"), "file")], [(str(root / "literal1.dat"), "file")],
        whole_tree, member, empty, [], whole_tree, member, empty, [], member,
        [(str(root / name), "file") for name in ("literal1.dat", "literal[1].dat")],
        [(str(root / "literal[1].dat"), "file")],
        [(str(tree / ".hidden.dat"), "file")], [(str(root / ".hidden/other.dat"), "file")],
    ]
    assert set(evidence) == {path for group in groups for path, _ in group}
    assert tuple(evidence[str(tree / "a.dat")]["fingerprint"]) == queries.stat_identity((tree / "a.dat").stat())
    assert evidence[str(tree / "a.dat")]["digest"] == hashlib.sha256(b"data").hexdigest()
    assert all("digest" not in item for path, item in evidence.items() if path != str(tree / "a.dat"))
    if factory is LocalTarget:
        from unittest.mock import call, patch

        independent = tmp_path / "independent"
        independent.mkdir()
        for owner, method, failed_path in ((Path, "lstat", root), (os, "scandir", tree)):
            original = getattr(owner, method)
            for error_number in (errno.EACCES, errno.EIO):
                def fail(path, *args, **kwargs):
                    if Path(path) == failed_path:
                        raise OSError(error_number, "cannot inspect directory", str(failed_path))
                    return original(path, *args, **kwargs)

                good = independent if owner is Path else root / ".hidden"
                with patch.object(owner, method, fail):
                    failed, child, retained, literal = queries.discover_members(
                        [(str(path), "tree") for path in (root, tree / "empty", good)]
                        + [(str(tree), "directory")])
                assert failed[1]["errno"] == child[1]["errno"] == error_number
                assert child[0] == []
                assert (str(good), "directory") in retained[0] and retained[1] is None
                if owner is os:
                    assert (str(good), "directory") in failed[0]
                assert literal == ([(str(tree), "directory")], None)

        empty, missing = tree / "empty", tree / "missing"
        for paths in ((root, tree, empty, missing, tree), (tree, root, empty, missing, tree)):
            with (patch.object(queries, "directory_entries", wraps=queries.directory_entries) as walk,
                  patch("os.lstat", wraps=os.lstat) as stat_calls):
                observed = queries.discover_members([(str(path), "tree") for path in paths], root=root)
            assert walk.call_args_list == [call(root, metadata=False)]
            assert not {os.fspath(c.args[0]) for c in stat_calls.call_args_list} & {
                str(tree / ".hidden.dat"), str(tree / "a.dat")}
            assert len(paths) == len(observed)
            assert all(error is None for _, error in observed)
            selected = dict(zip(paths, (members for members, _ in observed)))
            assert selected[tree] == groups[2] and selected[empty] == groups[4] and not selected[missing]
            assert set(selected[root]) == set(groups[2]) | {
                (str(root), "directory"), (str(root / ".hidden"), "directory"),
                (str(root / ".hidden/other.dat"), "file"), *groups[0], *groups[1]}
    other = tmp_path / "work1"
    other.mkdir()
    outside = other / "outside.dat"
    outside.write_bytes(b"secret")
    paths = [tree / name for name in ("a.dat", "a b.dat", "tab\tline\nquote'\".dat",
                                        "-option.dat", "žluťoučký.dat", "[literal]*.dat")]
    for path in paths[1:]:
        path.write_bytes(b"data")
    os.utime(paths[0], ns=(1729000000123456789, 1729000000123456789))
    assert _matching_paths(target, ["TAU*/**/*.dat", "TAU*/a.dat", "absent*.dat"], root) == tuple(sorted(map(str, paths)))
    a, b, d, *_ = map(str, paths)
    absent = str(root / "absent")
    selected = query_target_files(target, iter((*paths, paths[0], absent)),
                                  digest={a: 4, b: 5, d: None, absent: None})
    assert list(selected) == [*map(str, paths), absent]
    from kkrunner.files.versions import FileVersion

    assert all(selected[str(path)].fingerprint.size == 4 for path in paths)
    assert query_target_files(target, os.fsencode(paths[0])) == {a: FileVersion(selected[a].fingerprint)}
    assert query_target_files(target, [a], digest=True,
                              fingerprints={a: selected[a].fingerprint}) == {a: selected[a]}
    assert {path for path, item in selected.items() if item is not None and item.digest is not None} == {a, d}
    assert selected[a].digest == selected[d].digest == hashlib.sha256(b"data").hexdigest()
    assert selected[absent] is None
    (root / "alias").symlink_to(outside)
    for pattern in ("../work1/outside.dat", str(outside), "a/../../work1/outside.dat", "alias", "ali*", str(root / "ali*")):
        with pytest.raises(ValueError, match="outside source root"):
            _matching_paths(target, pattern, root)
    assert outside.read_bytes() == b"secret"
    (root / "file-link").symlink_to(tree / "a.dat")
    (root / "dir-link").symlink_to(tree, target_is_directory=True)
    (root / "missing-link").symlink_to(root / "absent")
    for kinds in (("directory", "file"), ("file", "directory")):
        typed = [(str(root / name), kind) for kind in kinds
                 for name in ("literal[1].dat", "TAU[1]", "file-link", "dir-link", "missing-link")]
        observed = target.call(operation, typed, digest=False)
        metadata = {path: item for members, _ in observed for path, _, item in members}
        assert len(typed) == len(observed)
        for (path, kind), (members, error) in zip(typed, observed):
            assert error is None
            name = os.path.basename(path)
            present = (kind == "file" and name in ("literal[1].dat", "file-link")
                       or kind == "directory" and name == "TAU[1]")
            assert [(name, concrete) for name, concrete, _ in members] == ([(path, kind)] if present else [])
        assert tuple(metadata[str(root / "file-link")]["fingerprint"]) == queries.stat_identity((tree / "a.dat").stat())
    linked, directory, dangling = query_target_files(
        target, [root / "file-link", tree, root / "missing-link"], digest=True).values()
    assert dangling == selected[absent]
    assert stat.S_ISDIR(directory.fingerprint.mode) and directory.digest is None
    assert selected[a].fingerprint == FileFingerprint.from_stat(paths[0].stat())
    assert linked == selected[a]
    assert query_target_files(target, []) == {}
    if factory is LocalTarget:
        denied = str(root / "denied")
        stat_file = os.stat
        requested = (a, absent, str(paths[-1]), a, absent, denied, denied)
        for error_number in (errno.EACCES, errno.EIO, errno.ENOTDIR):
            def inspect(path, *args, **kwargs):
                if os.fspath(path) == denied:
                    raise OSError(error_number, "denied", denied)
                return stat_file(path, *args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(queries.os, "stat", inspect)
                results = queries.query_files(iter(requested), digest=True)
            assert list(results) == list(dict.fromkeys(requested))
            assert results[absent] is None
            assert results[denied]["errno"] == error_number
            error = queries.decode_files(results)[denied]
            assert isinstance(error, OSError) and error.errno == error_number
            assert results[str(paths[-1])]["digest"] == selected[a].digest
        from kkrunner.files.manifest import FileEntry
        from kkrunner.files.paths import discovered_paths

        for pattern, member in (("file-*", root / "file-link"), ("dir-*/a.dat", root / "dir-link/a.dat")):
            assert queries.discover_members([(pattern, "pattern")], root=root) == [([(str(member), "file")], None)]
            with pytest.raises(ValueError, match="symbolic-link alias"):
                queries.discover_members([(pattern, "pattern")], root=root, reject_file_aliases=True)
        assert queries.discover_members([("TAU*/a.dat", "pattern")], root=root,
            reject_file_aliases=True) == [([(str(tree / "a.dat"), "file")], None)]
        declaration = FileEntry(local_path=str(root / "*.dat"), remote_path="/remote/*.dat", kind="pattern")
        assert discovered_paths(declaration, str(root / "literal[1].dat"),
            map_other=FileMapping(root, "/remote").map_local) == (str(root / "literal[1].dat"), "/remote/literal[1].dat")

        for invalid in (root / "dir-link", tree / "a.dat", root / "missing-link", tree / "a.dat/child"):
            failed, good, literal = queries.discover_members([
                (str(invalid), "tree"), (str(tree), "tree"), (str(invalid), "file")])
            assert failed[1]["errno"] == (errno.ENOTDIR if invalid.name == "child" else None)
            assert good == (groups[2], None)
            assert literal == ([(str(invalid), "file")] if invalid == tree / "a.dat" else [], None)
        blocked = tree / "blocked.dat"
        blocked.touch()
        original_lstat = os.lstat
        def fail_member(path, *args, **kwargs):
            if os.fspath(path) == str(blocked):
                raise PermissionError(errno.EACCES, "cannot inspect member", path)
            return original_lstat(path, *args, **kwargs)
        with patch("os.lstat", side_effect=fail_member):
            (members, error), = queries.discover_members([(str(tree / "*.dat"), "pattern")])
        assert members == [(str(tree / "a.dat"), "file")] and error["errno"] == errno.EACCES
        blocked.unlink()
        alias = tree / "alias"
        for create in (lambda: alias.symlink_to(tree / "a.dat"),
                       *((lambda: os.mkfifo(alias),) if hasattr(os, "mkfifo") else ())):
            create()
            failed, = queries.discover_members([(str(tree), "tree")])
            assert "Invalid directory member" in failed[1]["message"]
            assert failed[0] == groups[2]
            alias.unlink()
        walk = queries.directory_entries(tree, metadata=False)
        assert any(path == str(tree / "empty") and kind == "directory" for path, kind, _ in walk)
        moved = (tree / "empty").rename(tmp_path / "moved-empty")
        (tree / "empty").symlink_to(moved, target_is_directory=True)
        assert any(kind is None and "Directory changed during traversal" in str(info)
                   for _, kind, info in walk)
        (tree / "empty").unlink()
        moved.rename(tree / "empty")

        original = os.lstat
        def redirect(path, *args, **kwargs):
            info = original(path, *args, **kwargs)
            if os.fspath(path) == str(tree / "a.dat") and not tree.is_symlink():
                tree.symlink_to(tree.rename(root / "moved"), target_is_directory=True)
            return info
        with patch("os.lstat", side_effect=redirect), pytest.raises(ValueError, match="symbolic-link alias"):
            queries.discover_members([("TAU*/a.dat", "pattern")], root=root, reject_file_aliases=True)


def test_ensure_directories_validates_all_paths_before_creation(tmp_path):
    selected, retained, invalid = (tmp_path / name for name in ("selected", "retained", "invalid"))
    invalid.write_bytes(b"not a directory")
    with pytest.raises(ValueError, match="not a directory"):
        queries.ensure_directories([selected, retained, invalid], root=tmp_path)
    assert not selected.exists() and not retained.exists()
    result = queries.ensure_directories([selected, invalid], root=tmp_path, best_effort=True)
    assert result[selected] is True and "not a directory" in result[invalid]
    selected.rmdir()
    invalid.unlink()
    assert queries.ensure_directories([selected, retained], root=tmp_path, create=False) == dict.fromkeys((selected, retained), False)
    assert not selected.exists() and not retained.exists()
    assert queries.ensure_directories([selected, retained], root=tmp_path) == dict.fromkeys((selected, retained), True)
    assert selected.is_dir() and retained.is_dir()
