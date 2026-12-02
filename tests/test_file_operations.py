"""Cached local filesystem observations and refresh semantics."""

import os

import pytest

from kkrunner.files import FileOperations


def test_metadata_cache_refresh_invalidation(tmp_path):
    ops = FileOperations()
    path = tmp_path / "file.dat"
    path.write_bytes(b"old")
    initial = ops.fingerprint(path)
    assert ops.is_file(path)
    path.write_bytes(b"longer")
    assert ops.fingerprint(path) == initial
    refreshed = ops.fingerprint(path, refresh=True)
    assert refreshed.size == 6 and refreshed != initial
    path.write_bytes(b"new")
    assert ops.fingerprint(path) == refreshed
    ops.invalidate()
    latest = ops.fingerprint(path)
    assert latest.size == 3
    path.unlink()
    assert ops.fingerprint(path) == latest
    assert not ops.exists(path, refresh=True)
    assert not ops.is_file(path)
    path.write_bytes(b"restored")
    assert ops.fingerprint(path).size == 8


def test_directory_cache_refresh_missing_and_recreation(tmp_path):
    ops = FileOperations()
    tree = tmp_path / "results"
    tree.mkdir()
    for name in (".hidden", "a.out"):
        (tree / name).write_text(name)
    assert ops.exists(tree) and not ops.is_file(tree)
    assert ops.listdir(tree) == (".hidden", "a.out")
    before = ops.fingerprint(tree)
    (tree / "b.out").write_text("new")
    os.utime(tree, ns=(before.mtime_ns, before.mtime_ns + 1_000_000_000))
    assert ops.fingerprint(tree) == before
    assert ops.listdir(tree) == (".hidden", "a.out")
    assert ops.listdir(tree, refresh=True) == (".hidden", "a.out", "b.out")
    assert ops.fingerprint(tree) != before
    assert ops.listdir(tree) == (".hidden", "a.out", "b.out")
    for child in tree.iterdir():
        child.unlink()
    tree.rmdir()
    with pytest.raises(FileNotFoundError):
        ops.listdir(tree, refresh=True)
    assert not ops.exists(tree)
    with pytest.raises(FileNotFoundError):
        ops.listdir(tree)
    tree.mkdir()
    (tree / "new.dat").write_text("new")
    assert ops.listdir(tree) == ("new.dat",) and ops.exists(tree)


def test_failed_refresh_does_not_retain_old_metadata(tmp_path, monkeypatch):
    ops = FileOperations()
    path = tmp_path / "result"
    path.write_bytes(b"data")
    assert ops.exists(path)
    original = os.stat

    def denied(source, *args, **kwargs):
        if source == path or source == str(path):
            raise PermissionError("inaccessible")
        return original(source, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "stat", denied)
        with pytest.raises(PermissionError):
            ops.exists(path, refresh=True)
        with pytest.raises(PermissionError):
            ops.fingerprint(path)
    path.unlink()
    assert not ops.exists(path)


def test_symlinked_paths_keep_original_name(tmp_path):
    ops = FileOperations()
    root = tmp_path / "real"
    root.mkdir()
    (root / "value").write_bytes(b"data")
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(root, target_is_directory=True)
    except OSError:
        pytest.skip("Symlinks not supported")
    assert ops.fingerprint(alias / "value") == ops.fingerprint(root / "value")


