"""Cached local filesystem observations and refresh semantics."""

import os

import pytest

from kkrunner.files import FileOperations, FileState


@pytest.mark.parametrize("refresh", [False, True])
def test_metadata_refresh_updates_cache(tmp_path, refresh):
    from kkrunner.files.fingerprints import FileFingerprint, file_fingerprint

    ops = FileOperations()
    path = tmp_path / "file.dat"
    path.write_bytes(b"old")
    info = path.stat()
    initial = FileFingerprint(
        info.st_dev, info.st_ino, info.st_mode, info.st_size,
        info.st_mtime_ns, info.st_ctime_ns,
    )
    assert file_fingerprint(path) == initial
    assert ops.fingerprint(path, refresh=refresh) == initial
    assert ops.is_file(path)
    captured = ops.capture_version(path, digest=False)

    path.write_bytes(b"longer")
    assert ops.fingerprint(path) == initial
    assert ops.capture_version(path, digest=False) == captured
    refreshed = ops.fingerprint(path, refresh=True)
    assert refreshed == file_fingerprint(path) != initial
    assert refreshed.size == 6
    assert ops.capture_version(path, digest=False).fingerprint == refreshed
    path.write_bytes(b"new")
    assert ops.fingerprint(path) == refreshed

    ops.invalidate()
    assert ops.fingerprint(path).size == 3


@pytest.mark.parametrize("refresh", [False, True])
def test_directory_refresh_updates_cache(tmp_path, refresh):
    ops = FileOperations()
    (tmp_path / ".hidden").write_text("secret")
    (tmp_path / "a.out").write_bytes(b"a")
    assert ops.listdir(tmp_path, refresh=refresh) == (".hidden", "a.out")

    (tmp_path / "b.out").write_bytes(b"b")
    assert ops.listdir(tmp_path) == (".hidden", "a.out")
    assert ops.listdir(tmp_path, refresh=True) == (".hidden", "a.out", "b.out")
    assert ops.listdir(tmp_path) == (".hidden", "a.out", "b.out")


@pytest.mark.parametrize("replacement", [b"BBB", b"changed-contents"])
def test_content_capture_reads_current_bytes_and_publishes_fingerprint(tmp_path, monkeypatch, replacement):
    ops = FileOperations()
    path = tmp_path / "result.dat"
    path.write_bytes(b"AAA")
    assert ops.fingerprint(path).size == 3
    old = ops.capture_version(path, require_digest=True)
    assert old.available and old.digest

    path.write_bytes(replacement)
    new = ops.capture_version(path, require_digest=True)
    assert new.digest != old.digest
    assert old.state() is FileState.OVERWRITTEN
    assert new.state() is FileState.CURRENT

    stat = os.stat

    def unexpected_stat(source, *args, **kwargs):
        if source == path or source == str(path):
            pytest.fail("A successful capture already observed this fingerprint")
        return stat(source, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "stat", unexpected_stat)
        assert ops.fingerprint(path) == new.fingerprint
        assert ops.is_file(path)
        assert ops.capture_version(path, digest=False).fingerprint == new.fingerprint


def test_directory_observation_does_not_capture_tree_contents(tmp_path):
    ops = FileOperations()
    directory = tmp_path / "results"
    directory.mkdir()
    (directory / "file.dat").write_bytes(b"old")
    assert ops.exists(directory)
    assert not ops.capture_version(directory).available
    assert ops.listdir(directory) == ("file.dat",)


def test_refresh_listdir_invalidates_directory_fingerprint(tmp_path):
    ops = FileOperations()
    directory = tmp_path / "results"
    directory.mkdir()
    (directory / "file.dat").write_bytes(b"first")
    before = ops.fingerprint(directory)
    assert ops.listdir(directory) == ("file.dat",)

    (directory / "other.dat").touch()
    os.utime(directory, ns=(before.mtime_ns, before.mtime_ns + 1_000_000_000))
    assert ops.fingerprint(directory) == before
    assert ops.listdir(directory, refresh=True) == ("file.dat", "other.dat")
    assert ops.fingerprint(directory) != before


@pytest.mark.parametrize("check", ["refresh", "strict", "best_effort"])
def test_disappeared_file_invalidates_cache_and_can_be_captured_again(tmp_path, check):
    ops = FileOperations()
    path = tmp_path / "result.dat"
    path.write_bytes(b"old")
    prior = ops.capture_version(path, require_digest=True)
    assert prior.state() is FileState.CURRENT
    path.unlink()

    if check == "refresh":
        assert not ops.exists(path, refresh=True)
    elif check == "strict":
        with pytest.raises(FileNotFoundError):
            ops.capture_version(path, require_digest=True)
    else:
        assert ops.capture_version(path).fingerprint is None
    with pytest.raises(FileNotFoundError):
        ops.fingerprint(path)
    assert ops.capture_version(path, digest=False).fingerprint is None
    assert prior.state() is FileState.MISSING
    path.write_bytes(b"old")
    assert ops.capture_version(path).available
    assert prior.state() is FileState.CURRENT


def test_metadata_capture_uses_same_fingerprint(tmp_path):
    ops = FileOperations()
    path = tmp_path / "result.dat"
    path.write_bytes(b"old")
    fingerprint = ops.fingerprint(path)
    path.write_bytes(b"newer contents")

    assert ops.capture_version(path, digest=False).fingerprint == fingerprint
    assert ops.fingerprint(path) == fingerprint
    refreshed = ops.capture_version(path, digest=False, refresh=True)
    assert refreshed.fingerprint.size == len(b"newer contents")
    assert ops.fingerprint(path) == refreshed.fingerprint
    ops.invalidate()
    assert ops.capture_version(refreshed) is refreshed
    # A validated metadata-only version is also a fresh observation.
    path.unlink()
    assert ops.fingerprint(path) == refreshed.fingerprint
    assert not ops.exists(path, refresh=True)


def test_missing_and_errors(tmp_path, monkeypatch):
    ops = FileOperations()
    missing = tmp_path / "missing"
    assert not ops.exists(missing)
    assert not ops.is_file(missing)
    with pytest.raises(FileNotFoundError):
        ops.fingerprint(missing)

    stat = os.stat

    def deny(path, *args, **kwargs):
        if path == missing or path == str(missing):
            raise PermissionError("inaccessible")
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", deny)
    with pytest.raises(PermissionError):
        ops.exists(missing, refresh=True)


def test_version_capture_missing_is_not_cached(tmp_path):
    ops = FileOperations()
    path = tmp_path / "missing"
    missing = ops.capture_version(path)
    assert missing.fingerprint is None
    path.write_bytes(b"hello")
    assert ops.capture_version(path).available
    with pytest.raises(ValueError, match="require_digest"):
        ops.capture_version(path, digest=False, require_digest=True)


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
    assert ops.capture_version(alias / "value").path == alias / "value"
    assert ops.fingerprint(alias / "value") == ops.fingerprint(root / "value")


def test_failed_directory_refresh_discards_positive_observations(tmp_path):
    ops = FileOperations()
    directory = tmp_path / "results"
    directory.mkdir()
    assert ops.listdir(directory) == ()
    assert ops.exists(directory)
    directory.rmdir()

    with pytest.raises(FileNotFoundError):
        ops.listdir(directory, refresh=True)
    assert not ops.exists(directory)
    with pytest.raises(FileNotFoundError):
        ops.listdir(directory)
    directory.mkdir()
    (directory / "new.dat").write_text("new")
    assert ops.listdir(directory) == ("new.dat",)
    assert ops.exists(directory)


def test_refresh_version_reuses_verified_contents_and_cached_metadata(tmp_path, monkeypatch):
    from kkrunner.files import queries

    ops = FileOperations()
    path = tmp_path / "potential"
    path.write_bytes(b"old")
    previous = ops.capture_version(path, require_digest=True)
    old_stat = path.stat()
    os.utime(path, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns + 1_000_000_000))
    open_file = queries.open_regular_file
    reads = []

    def observe(source, **kwargs):
        reads.append(source)
        return open_file(source, **kwargs)

    monkeypatch.setattr(queries, "open_regular_file", observe)
    current = ops.capture_version(previous, require_digest=True, refresh=True)
    assert current == previous
    assert current.fingerprint != previous.fingerprint
    assert ops.fingerprint(path) == current.fingerprint
    assert ops.capture_version(current, require_digest=True, refresh=True) is current
    assert reads == [str(path)]

    path.write_bytes(b"new")
    changed = ops.capture_version(current, require_digest=True, refresh=True)
    assert changed != current
    assert ops.fingerprint(path) == changed.fingerprint
    assert reads == [str(path), str(path)]


@pytest.mark.parametrize("cached", [False, True])
def test_failed_best_effort_capture_does_not_cache_disappeared_file(tmp_path, monkeypatch, cached):
    from kkrunner.files import queries

    path = tmp_path / "result"
    path.write_bytes(b"content")
    ops = FileOperations()
    if cached:
        assert ops.exists(path)
    open_file = queries.open_regular_file

    def remove_after_open(source, **kwargs):
        opened = open_file(source, **kwargs)
        path.unlink()
        return opened

    monkeypatch.setattr(queries, "open_regular_file", remove_after_open)
    assert not ops.capture_version(path).available
    assert not ops.exists(path)
    assert ops.capture_version(path, digest=False).fingerprint is None
