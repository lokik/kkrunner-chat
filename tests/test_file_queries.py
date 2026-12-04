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


def _discover(target, requests, root, *, strict=False, digest=True):
    from dataclasses import asdict
    from kkrunner.files.manifest import FileEntry

    root = str(root)
    declarations = [("input", asdict(FileEntry(local_path=os.path.abspath(os.path.join(root, path)),
                    kind=kind, optional=True)), False) for path, kind in requests]
    manifest, failures, transfers = target.call(Operation.standalone(queries.discover_manifest),
        declarations, roots=(root, root), strict=strict, digest_regular=digest)
    assert not transfers
    return {entry["local_path"]: entry for _, entry in manifest}, failures


def _matching_paths(target, sources, root):
    sources = (sources,) if isinstance(sources, str) else sources
    manifest, failures = _discover(target, [(source, "pattern") for source in sources], root)
    assert not failures
    return tuple(sorted(path for path, entry in manifest.items() if entry["availability_state"] == "available"))



def test_discovery_decides_before_visiting_the_next_file(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from dataclasses import asdict
    from kkrunner.files.manifest import FileEntry

    local, remote = tmp_path / "source", tmp_path / "destination"
    local.mkdir()
    remote.mkdir()
    (local / "a").write_text("new")
    (local / "z").write_text("same")
    (remote / "extra").write_text("obsolete")
    (remote / "z").write_text("same")
    declarations = [("input", asdict(FileEntry(local, remote, kind="tree")), True)]
    roots = (str(local), str(remote))
    observe = queries.file_observation
    observed = []

    def observation(path, fingerprint, **kwargs):
        observed.append(path)
        return observe(path, fingerprint, **kwargs)

    scan = os.scandir

    @contextmanager
    def scandir(path):
        with scan(path) as entries:
            def members():
                for index, entry in enumerate(sorted(entries, key=lambda e: e.name)):
                    if index == 1 and Path(path) == local:
                        assert observed == [str(local / "a")]
                    if index == 1 and Path(path) == remote:
                        assert not (remote / "extra").exists()
                    yield entry
            yield members()

    monkeypatch.setattr(queries, "file_observation", observation)
    monkeypatch.setattr(os, "scandir", scandir)
    source, failures, transfers = queries.discover_manifest(
        declarations, roots=roots, separate=True, upload=True, strict=True)
    assert not failures and not transfers
    assert all(entry["availability_state"] == "available" for _, entry in source)
    destination, failures, transfers = queries.discover_manifest(
        declarations, roots=roots, separate=True, remote=True, upload=True, source=source,
        policy="always", retain=True, strict=True)
    assert not failures and not (remote / "extra").exists()
    assert set(transfers) == {str(remote / name) for name in ("", "a", "z")}
    assert all(entry["availability_state"] == "pending" for _, entry in destination)
    assert observed == [str(local / "a"), str(local / "z")]
    assert all(entry["availability_state"] == "available" for _, entry in source)


def test_discovery_cannot_transfer_over_protected_alias(tmp_path):
    from dataclasses import asdict
    from kkrunner.files.manifest import FileEntry

    local, remote = tmp_path / "local", tmp_path / "remote"
    (local / "input").mkdir(parents=True)
    (remote / "alias").mkdir(parents=True)
    protected = local / "input" / "data"
    protected.write_text("input")
    (local / "alias").symlink_to(local / "input", target_is_directory=True)
    (remote / "alias" / "data").write_text("result")
    declarations = [("output", asdict(FileEntry(local / "alias" / "data", remote / "alias" / "data")), True)]
    roots = (str(local), str(remote))
    source, failures, _ = queries.discover_manifest(declarations, roots=roots, separate=True, remote=True)
    assert not failures
    with pytest.raises(ValueError, match="Transfer destination conflicts"):
        queries.discover_manifest(declarations, roots=roots, separate=True, source=source,
                                  protected=[(str(protected), "file")])
    assert protected.read_text() == "input"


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
    target = factory()
    requests = [
        ("literal[1].dat", "file"), ("literal[1].dat", "pattern"),
        ("TAU[1]", "tree"), ("TAU*/**/*.dat", "pattern"),
        ("TAU[1]/empty", "tree"), ("absent", "tree"),
        ("TAU[1]", "tree"), ("TAU[1]/a.dat", "file"), ("TAU[1]/empty", "directory"),
        ("./TAU*/**/*.dat", "pattern"), (str(root / "*.dat"), "pattern"),
        (str(root / glob.escape("literal[1].dat")), "pattern"),
        ("**/.*.dat", "pattern"), ("**/.hidden/*.dat", "pattern"),
    ]
    manifest, failures = _discover(target, requests, root)
    assert not failures
    assert set(manifest) == {str(root / name) for name in (
        "literal[1].dat", "literal1.dat", "TAU[1]", "TAU[1]/empty",
        "TAU[1]/a.dat", "TAU[1]/.hidden.dat", ".hidden/other.dat")}
    assert all(entry["availability_state"] == "available" for entry in manifest.values())
    version = manifest[str(tree / "a.dat")]["version"]
    assert tuple(version["fingerprint"]) == queries.stat_identity((tree / "a.dat").stat())
    assert version["digest"] == hashlib.sha256(b"data").hexdigest()
    if factory is LocalTarget:
        from unittest.mock import patch
        independent = tmp_path / "independent"
        independent.mkdir()
        for owner, method, failed_path in ((os, "lstat", root), (os, "scandir", tree)):
            original = getattr(owner, method)
            def fail(path, *args, **kwargs):
                if Path(path) == failed_path:
                    raise OSError(errno.EACCES, "cannot inspect directory", str(failed_path))
                return original(path, *args, **kwargs)
            with patch.object(owner, method, fail):
                manifest, failures = _discover(target, [(str(root), "tree"), (str(independent), "tree")], tmp_path)
            assert failures and "cannot inspect directory" in failures[0][1]["availability_message"]
            assert manifest[str(independent)]["availability_state"] == "available"
        with patch("os.scandir", wraps=os.scandir) as scans:
            manifest, failures = _discover(target, [(str(path), "tree") for path in (root, tree, tree / "empty", root)], root)
        assert not failures
        assert sum(os.fspath(call.args[0]) == str(tree) for call in scans.call_args_list) == 1
        assert manifest[str(tree / "a.dat")]["availability_state"] == "available"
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
    for name, kind in (("literal[1].dat", "directory"), ("TAU[1]", "file")):
        manifest, failures = _discover(target, [(name, kind)], root)
        assert not failures and manifest[str(root / name)]["availability_state"] == "failed"
    manifest, failures = _discover(target, [("file-link", "file")], root)
    assert not failures
    assert tuple(manifest[str(root / "file-link")]["version"]["fingerprint"]) == queries.stat_identity((tree / "a.dat").stat())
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

            with monkeypatch.context() as context:
                context.setattr(queries.os, "stat", inspect)
                results = queries.query_files(iter(requested), digest=True)
            assert list(results) == list(dict.fromkeys(requested))
            assert results[absent] is None
            assert results[denied]["errno"] == error_number
            error = queries.decode_files(results)[denied]
            assert isinstance(error, OSError) and error.errno == error_number
            assert results[str(paths[-1])].digest == selected[a].digest
        from kkrunner.files.manifest import FileEntry
        from kkrunner.files.paths import discovered_paths

        for pattern, member in (("file-*", root / "file-link"), ("dir-*/a.dat", root / "dir-link/a.dat")):
            manifest, failures = _discover(target, [(pattern, "pattern")], root)
            assert not failures and set(manifest) == {str(member)}
            with pytest.raises(ValueError, match="symbolic-link alias"):
                _discover(target, [(pattern, "pattern")], root, strict=True)
        assert _matching_paths(target, ["TAU*/a.dat"], root) == (str(tree / "a.dat"),)
        declaration = FileEntry(local_path=str(root / "*.dat"), remote_path="/remote/*.dat", kind="pattern")
        assert discovered_paths(declaration, str(root / "literal[1].dat"),
            map_other=FileMapping(root, "/remote").map_local) == (str(root / "literal[1].dat"), "/remote/literal[1].dat")

        for invalid in (root / "dir-link", tree / "a.dat", root / "missing-link"):
            manifest, failures = _discover(target, [(str(invalid), "tree")], root)
            assert failures and not manifest
        selected, retained = root / "selected", root / "retained"
        invalid = tree / "a.dat"
        with pytest.raises(ValueError, match="not a directory"):
            queries.ensure_directories([selected, retained, invalid], root=root)
        assert not selected.exists() and not retained.exists()
        result = queries.ensure_directories([selected, invalid], root=root, best_effort=True)
        assert result[selected] is True and "not a directory" in result[invalid]
        selected.rmdir()
        assert queries.ensure_directories([selected, retained], root=root, create=False) == dict.fromkeys((selected, retained), False)
        assert not selected.exists() and not retained.exists()
        assert queries.ensure_directories([selected, retained], root=root) == dict.fromkeys((selected, retained), True)
        selected.rmdir()
        retained.rmdir()

        original_scan = os.scandir
        def fail_scan(path):
            if os.fspath(path) == str(tree):
                raise PermissionError(errno.EACCES, "cannot enumerate directory", path)
            return original_scan(path)
        with patch("os.scandir", side_effect=fail_scan):
            _, failures = _discover(target, [(str(tree), "tree")], root)
        assert failures and "cannot enumerate" in failures[0][1]["availability_message"]
        blocked = tree / "blocked.dat"
        blocked.touch()
        from contextlib import contextmanager
        from unittest.mock import Mock

        @contextmanager
        def fail_member(path):
            with original_scan(path) as scan:
                def entries():
                    for entry in scan:
                        if entry.path == str(blocked):
                            proxy = Mock(wraps=entry)
                            proxy.path = entry.path
                            proxy.stat.side_effect = PermissionError(errno.EACCES, "cannot inspect member", entry.path)
                            yield proxy
                        else:
                            yield entry
                yield entries()

        with patch("os.scandir", side_effect=fail_member):
            manifest, failures = _discover(target, [(glob.escape(tree.name) + "/*.dat", "pattern")], root)
        assert str(tree / "a.dat") in manifest and failures and "cannot inspect member" in failures[0][1]["availability_message"]
        blocked.unlink()
        alias = tree / "alias"
        for create in (lambda: alias.symlink_to(tree / "a.dat"),
                       *((lambda: os.mkfifo(alias),) if hasattr(os, "mkfifo") else ())):
            create()
            manifest, failures = _discover(target, [(str(tree), "tree")], root)
            assert failures and "Invalid directory member" in failures[0][1]["availability_message"]
            assert str(tree / "a.dat") in manifest
            alias.unlink()
        walk = queries.directory_entries(tree)
        assert any(path == str(tree / "empty") and kind == "directory" for path, kind, _ in walk)
        moved = (tree / "empty").rename(tmp_path / "moved-empty")
        (tree / "empty").symlink_to(moved, target_is_directory=True)
        assert any(kind is None and "Directory changed during traversal" in str(info)
                   for _, kind, info in walk)
        (tree / "empty").unlink()
        moved.rename(tree / "empty")

        @contextmanager
        def redirect(path):
            with original_scan(path) as scan:
                def entries():
                    for entry in scan:
                        if entry.path == str(tree / "a.dat") and not tree.is_symlink():
                            tree.symlink_to(tree.rename(root / "moved"), target_is_directory=True)
                        yield entry
                yield entries()

        with patch("os.scandir", side_effect=redirect), pytest.raises(ValueError, match="symbolic-link alias"):
            _discover(target, [("TAU*/a.dat", "pattern")], root, strict=True)
