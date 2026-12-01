"""Cached local filesystem observations and refresh semantics."""

import pytest

from kkrunner.files import FileOperations, FileState


def test_metadata_refresh_updates_cache(tmp_path):
    ops = FileOperations()

    path = tmp_path / "file.dat"
    path.write_bytes(b"old")
    assert ops.stat(path).st_size == 3
    assert ops.fingerprint(path).size == 3
    from kkrunner.files.fingerprints import FileFingerprint
    assert FileFingerprint.from_stat(path.stat()) == ops.fingerprint(path)
    assert ops.is_file(path)

    path.write_bytes(b"longer")
    assert ops.stat(path).st_size == 3
    assert ops.stat(path, refresh=True).st_size == 6
    assert ops.stat(path).st_size == 6
    assert ops.fingerprint(path).size == 6

    ops.invalidate()
    assert ops.stat(path).st_size == 6


def test_directory_refresh_updates_cache(tmp_path):
    ops = FileOperations()
    (tmp_path / ".hidden").write_text("secret")
    first = tmp_path / "a.out"
    first.write_bytes(b"a")
    assert ops.listdir(tmp_path) == (".hidden", "a.out")

    second = tmp_path / "b.out"
    second.write_bytes(b"b")
    assert ops.listdir(tmp_path) == (".hidden", "a.out")
    assert ops.listdir(tmp_path, refresh=True) == (".hidden", "a.out", "b.out")
    # Refreshed observations are stored for subsequent non-refresh queries.
    assert ops.listdir(tmp_path) == (".hidden", "a.out", "b.out")


def test_content_capture_always_reads_current_bytes(tmp_path):
    ops = FileOperations()
    path = tmp_path / "result.dat"
    path.write_bytes(b"AAA")
    old = ops.capture_version(path, require_digest=True)
    assert old.available and old.digest

    path.write_bytes(b"BBB")
    new = ops.capture_version(path, require_digest=True)
    assert new.digest != old.digest
    # Version state is always checked against current bytes.
    assert old.state() is FileState.OVERWRITTEN
    assert new.state() is FileState.CURRENT



def test_version_capture_refresh_invalidates_inconsistent_stat(tmp_path):
    ops = FileOperations()
    path = tmp_path / "result.dat"
    path.write_bytes(b"original")
    assert ops.stat(path).st_size == 8
    old_version = ops.capture_version(path)

    path.write_bytes(b"changed-contents")
    new_version = ops.capture_version(path, refresh=True)
    assert new_version.digest != old_version.digest
    # Version capture reads fresh metadata even when a separate stat was
    # cached.  Subsequent stat must not return the older snapshot.
    assert ops.stat(path).st_size == len(b"changed-contents")


def test_directory_observation_does_not_capture_tree_contents(tmp_path):
    ops = FileOperations()
    directory = tmp_path / "results"
    directory.mkdir()
    (directory / "file.dat").write_bytes(b"old")
    assert ops.exists(directory)
    assert not ops.capture_version(directory).available
    assert ops.listdir(directory) == ("file.dat",)


def test_refresh_listdir_invalidates_directory_stat(tmp_path):
    ops = FileOperations()
    directory = tmp_path / "results"
    directory.mkdir()
    (directory / "file.dat").write_bytes(b"first")
    stat = ops.stat(directory)
    assert ops.listdir(directory) == ("file.dat",)

    (directory / "file.dat").write_bytes(b"second")
    assert ops.listdir(directory, refresh=True) == ("file.dat",)
    # Cached metadata was invalidated, not incorrectly treated as fresh.
    assert ops.stat(directory) is not stat


def test_version_state_always_fresh_for_missing_and_restored_content(tmp_path):
    ops = FileOperations()
    path = tmp_path / "result.dat"
    path.write_bytes(b"old")
    version = ops.capture_version(path)
    assert version.state() is FileState.CURRENT
    path.unlink()
    assert version.state() is FileState.MISSING
    path.write_bytes(b"old")
    assert version.state() is FileState.CURRENT


def test_refresh_missing_discards_positive_cache_entries(tmp_path):
    ops = FileOperations()
    path = tmp_path / "result.dat"
    path.write_bytes(b"original")
    ops.stat(path)
    prior = ops.capture_version(path)
    path.unlink()
    assert not ops.exists(path, refresh=True)
    with pytest.raises(FileNotFoundError):
        ops.stat(path)
    assert ops.capture_version(path).fingerprint is None
    assert prior.state() is FileState.MISSING


def test_metadata_capture_uses_same_stat_observation(tmp_path):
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


def test_failed_strict_capture_invalidates_cached_metadata(tmp_path):
    ops = FileOperations()
    path = tmp_path / "result.dat"
    path.write_bytes(b"old")
    assert ops.capture_version(path, digest=False).fingerprint is not None
    path.unlink()

    # The strict digest attempt must fail rather than pretending this is the
    # old file. Its fresh failure also invalidates cached metadata.
    with pytest.raises(FileNotFoundError):
        ops.capture_version(path, require_digest=True)
    assert ops.capture_version(path, digest=False).fingerprint is None


def test_missing_and_errors(tmp_path, monkeypatch):
    ops = FileOperations()
    missing = tmp_path / "missing"
    assert not ops.exists(missing)
    assert not ops.is_file(missing)
    with pytest.raises(FileNotFoundError):
        ops.stat(missing)

    def deny(path):
        raise PermissionError("inaccessible")

    monkeypatch.setattr("kkrunner.files.operations.os.stat", deny)
    with pytest.raises(PermissionError):
        ops.exists(missing, refresh=True)


def test_refresh_populates_empty_cache(tmp_path):
    ops = FileOperations()
    first = tmp_path / "first.out"
    first.write_bytes(b"A")
    assert ops.stat(first, refresh=True).st_size == 1
    captured = ops.capture_version(first, digest=False, refresh=True)
    assert ops.listdir(tmp_path, refresh=True) == ("first.out",)

    first.write_bytes(b"BBBB")
    second = tmp_path / "second.out"
    second.write_bytes(b"data")
    assert ops.stat(first).st_size == 1
    assert ops.capture_version(first, digest=False) == captured
    assert ops.listdir(tmp_path) == ("first.out",)

    assert ops.stat(first, refresh=True).st_size == 4
    assert ops.capture_version(first, digest=False).fingerprint != captured.fingerprint
    assert ops.listdir(tmp_path, refresh=True) == ("first.out", "second.out")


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
    import os
    from kkrunner.files import queries

    ops = FileOperations()
    path = tmp_path / "potential"
    path.write_bytes(b"old")
    previous = ops.capture_version(path, require_digest=True)
    old_stat = ops.stat(path)
    os.utime(path, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns + 1_000_000_000))
    open_file = queries.open_regular_file
    reads = []

    def observe(source):
        reads.append(source)
        return open_file(source)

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
