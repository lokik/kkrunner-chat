from __future__ import annotations

import os

import pytest

from kkrunner.files.versions import FileState, FileVersion


def test_version_tracks_content_through_metadata_replacement_rewrite_and_removal(
    tmp_path,
):
    path = tmp_path / "result.dat"
    original_content = b"same contents"
    path.write_bytes(original_content)
    version = FileVersion.capture(path)
    original = path.stat()

    assert version.digest is not None

    # A changed timestamp does not change content identity.
    os.utime(
        path,
        ns=(original.st_atime_ns, original.st_mtime_ns + 1_000_000_000),
    )
    assert version.current() == version
    assert version.state() is FileState.CURRENT

    # Replacing the inode with identical bytes also retains that identity.
    replacement = tmp_path / "replacement.dat"
    replacement.write_bytes(original_content)
    os.replace(replacement, path)
    assert version.current() == version
    assert len({version, version.current()}) == 1
    assert version.state() is FileState.CURRENT

    # A same-size rewrite remains distinguishable even if mtime is restored.
    prior = path.stat()
    changed_content = b"other content"
    assert len(changed_content) == len(original_content)
    path.write_bytes(changed_content)
    os.utime(path, ns=(prior.st_atime_ns, prior.st_mtime_ns))
    assert version.state() is FileState.OVERWRITTEN
    assert version.current() != version

    # A missing file takes precedence over its previous content identity.
    path.unlink()
    assert version.state() is FileState.MISSING


def test_metadata_only_snapshot_is_not_available_content_identity(tmp_path):
    path = tmp_path / "result.dat"
    path.write_bytes(b"contents")

    version = FileVersion.capture(path, digest=False)

    assert version.digest is None
    assert version.available is False
    content_version = FileVersion.capture(path)
    assert version.fingerprint == content_version.fingerprint
    assert version != content_version
    assert content_version != version
    assert len({version, content_version, FileVersion.capture(path, digest=False)}) == 2


def test_metadata_only_capture_cannot_validate_directory_as_regular_file(tmp_path):
    from kkrunner.files import FileState, FileVersion

    directory = tmp_path / "data"
    directory.mkdir()
    wrongly_typed = FileVersion.capture(directory, digest=False)
    assert wrongly_typed.kind == "file"
    assert not wrongly_typed.available
    assert wrongly_typed.state() is FileState.OVERWRITTEN
    assert not wrongly_typed.is_current()

    proper = FileVersion.capture(directory, digest=False, kind="directory")
    # A directory metadata-only identity does not claim verified contents.
    assert not proper.available


@pytest.mark.parametrize("kind", ["file", "directory"])
def test_strict_capture_rejects_wrong_filesystem_object(tmp_path, kind):
    from kkrunner.files.versions import FileVersionCaptureError

    path = tmp_path / "data"
    if kind == "file":
        path.mkdir()
    else:
        path.write_bytes(b"not a directory")
    with pytest.raises(FileVersionCaptureError, match=f"Expected {kind}"):
        FileVersion.capture(path, kind=kind, require_digest=True)
    assert not FileVersion.capture(path, kind=kind).available


def test_strict_capture_cannot_disable_digest(tmp_path):
    path = tmp_path / "data"
    path.write_bytes(b"contents")
    with pytest.raises(ValueError, match="require_digest"):
        FileVersion.capture(path, digest=False, require_digest=True)
    assert FileVersion.capture(path, require_digest=True).available


@pytest.mark.parametrize("kind", ("file", "directory"))
def test_current_reuses_one_content_capture(tmp_path, monkeypatch, kind):
    from kkrunner.files import versions

    path = tmp_path / "result"
    if kind == "directory":
        path.mkdir()
        member = path / "member"
    else:
        member = path
    member.write_bytes(b"old")
    original = FileVersion.capture(path, kind=kind)

    digest_name = "directory_digest" if kind == "directory" else "file_digest"
    digest = getattr(versions, digest_name)
    calls = []
    fingerprints = []
    fingerprint = versions.file_fingerprint

    def observe(path):
        calls.append(path)
        return digest(path)

    def stat(path):
        fingerprints.append(path)
        return fingerprint(path)

    monkeypatch.setattr(versions, digest_name, observe)
    monkeypatch.setattr(versions, "file_fingerprint", stat)
    if kind == "file":
        assert original.current() is original
        assert calls == []
        assert fingerprints == [path]
        info = member.stat()
        os.utime(member, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))

    fingerprints.clear()
    refreshed = original.current()
    assert refreshed == original
    assert calls == [path]
    assert fingerprints == [path, path]
    calls.clear()
    if kind == "file":
        # Equal contents can have a new fingerprint. Retaining it avoids
        # rehashing the unchanged file on every subsequent observation.
        assert refreshed.current() is refreshed
        assert calls == []

    member.write_bytes(b"new contents")
    fingerprints.clear()
    refreshed = refreshed.current()
    assert refreshed.available
    assert refreshed != original
    assert calls == [path]
    assert fingerprints == [path, path]


def test_manifest_merge_reuses_request_only_with_unchanged_input_evidence(tmp_path):
    from dataclasses import replace
    from kkrunner.files import FileEntry, FileManifest

    path = tmp_path / "input"
    path.write_bytes(b"input")
    original = FileVersion.capture(path)
    saved = FileManifest(input=FileEntry(str(path)), input_versions=(original,))
    requested = replace(saved, outputs=(FileEntry(str(tmp_path / "output")),))
    assert saved.merge_result(requested) is requested

    # Equal but independently reconstructed versions are not the owner.
    reconstructed = replace(requested, input_versions=(replace(original),))
    assert reconstructed.input_versions == saved.input_versions
    assert saved.merge_result(reconstructed).input_versions is saved.input_versions

    # Equal contents do not imply an equal original stat observation.
    info = path.stat()
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
    later = FileVersion.capture(path)
    assert later == original
    assert later.fingerprint != original.fingerprint
    changed = replace(requested, input_versions=(later,))
    merged = saved.merge_result(changed)
    assert merged.input_versions[0].fingerprint == original.fingerprint
    assert merged.outputs == requested.outputs

    missing = replace(requested, input_versions=())
    assert saved.merge_result(missing).input_versions == (original,)


@pytest.mark.parametrize("kind", ["file", "directory"])
@pytest.mark.parametrize("strict", [False, True])
def test_capture_does_not_retry_io_errors(tmp_path, monkeypatch, kind, strict):
    from kkrunner.files import versions

    path = tmp_path / "data"
    if kind == "directory":
        path.mkdir()
        (path / "member").write_bytes(b"data")
    else:
        path.write_bytes(b"data")
    name = "directory_digest" if kind == "directory" else "file_digest"
    digest = getattr(versions, name)
    error = PermissionError("cannot read data")
    failed = False

    def fail_once(path):
        nonlocal failed
        if not failed:
            failed = True
            raise error
        return digest(path)

    monkeypatch.setattr(versions, name, fail_once)
    if strict:
        with pytest.raises(PermissionError) as raised:
            FileVersion.capture(path, kind=kind, require_digest=True)
        assert raised.value is error
    else:
        assert not FileVersion.capture(path, kind=kind).available


def test_strict_capture_retries_observed_file_rewrite(tmp_path, monkeypatch):
    from kkrunner.files import versions

    path = tmp_path / "data"
    path.write_bytes(b"old")
    digest = versions.file_digest
    changed = False

    def rewrite_once(path):
        nonlocal changed
        result = digest(path)
        if not changed:
            changed = True
            path.write_bytes(b"new contents")
        return result

    monkeypatch.setattr(versions, "file_digest", rewrite_once)
    captured = FileVersion.capture(path, require_digest=True)
    assert captured.digest == digest(path)
    assert captured.is_current()


def test_strict_capture_does_not_retry_unsupported_directory(tmp_path, monkeypatch):
    from kkrunner.files import versions

    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "data").write_bytes(b"data")
    try:
        (tree / "alias").symlink_to(tree / "data")
    except OSError:
        pytest.skip("Symlinks not supported")

    digest = versions.directory_digest
    calls = []

    def observe(path):
        calls.append(path)
        return digest(path)

    monkeypatch.setattr(versions, "directory_digest", observe)
    with pytest.raises(versions.FileVersionCaptureError):
        FileVersion.capture(tree, kind="directory", require_digest=True)
    assert calls == [tree]
    assert not FileVersion.capture(tree, kind="directory").available


@pytest.mark.parametrize("stage", ["before", "digest", "after"])
@pytest.mark.parametrize("error, expected", [
    (FileNotFoundError, FileState.MISSING),
    (PermissionError, FileState.UNAVAILABLE),
])
def test_version_state_classifies_io_failure_at_each_stage(tmp_path, monkeypatch, stage, error, expected):
    from dataclasses import replace
    from kkrunner.files import versions

    path = tmp_path / "data"
    path.write_bytes(b"data")
    captured = replace(FileVersion.capture(path, require_digest=True), fingerprint=None)
    fingerprint = versions.file_fingerprint
    digest = versions.file_digest
    calls = 0

    def observe(path):
        nonlocal calls
        calls += 1
        if (stage == "before" and calls == 1) or (stage == "after" and calls == 2):
            raise error("test failure")
        return fingerprint(path)

    def read(path):
        if stage == "digest":
            raise error("test failure")
        return digest(path)

    monkeypatch.setattr(versions, "file_fingerprint", observe)
    monkeypatch.setattr(versions, "file_digest", read)
    assert captured.state() is expected


def test_version_state_skips_hash_for_different_file_size(tmp_path, monkeypatch):
    from dataclasses import replace
    from kkrunner.files import versions

    path = tmp_path / "data"
    path.write_bytes(b"old")
    original = FileVersion.capture(path, require_digest=True)
    without_fingerprint = replace(original, fingerprint=None)
    path.write_bytes(b"new contents")
    digest = versions.file_digest
    calls = []

    def observe(path):
        calls.append(path)
        return digest(path)

    monkeypatch.setattr(versions, "file_digest", observe)
    assert original.state() is FileState.OVERWRITTEN
    assert calls == []
    # Remote provenance may carry only a digest, not a local fingerprint.
    assert without_fingerprint.state() is FileState.OVERWRITTEN
    assert calls == [path]

    # Equal size alone does not establish content identity.
    path.write_bytes(b"new")
    calls.clear()
    assert original.state() is FileState.OVERWRITTEN
    assert calls == [path]


@pytest.mark.parametrize("changed", [False, True])
def test_result_capture_uses_manifest_publication_identity(tmp_path, monkeypatch, changed):
    from kkrunner.files import FileEntry, FileManifest, versions
    from kkrunner.files.availability import snapshot_result_files
    from kkrunner.files.versions import FileVersionCaptureError

    path = tmp_path / "output.dat"
    path.write_bytes(b"published")
    version = FileVersion.capture(path, require_digest=True)
    files = FileManifest(stdout=FileEntry(path, availability_state="available"),
                         output_versions=(version,))
    if changed:
        path.write_bytes(b"replaced after publication")
        with pytest.raises(FileVersionCaptureError, match="Published output changed before capture"):
            snapshot_result_files(files, sync=False)
        assert files.captured_at is None
        assert files.output_versions == (version,)
    else:
        def unexpected_digest(path):
            pytest.fail("Unchanged published file should not be hashed again")

        monkeypatch.setattr(versions, "file_digest", unexpected_digest)
        captured = snapshot_result_files(files, sync=False)
        assert captured.captured_at is not None
        assert captured.output_versions[0] is version


def test_input_version_normalizes_names_without_resolving_symlinks(tmp_path, monkeypatch):
    from kkrunner.files import FileManifest

    source = tmp_path / "input.dat"
    source.write_bytes(b"first")
    sub = tmp_path / "sub"
    sub.mkdir()
    first = FileVersion.capture(sub / ".." / source.name, require_digest=True)
    source.write_bytes(b"second")
    second = FileVersion.capture(source, require_digest=True)
    alias = tmp_path / "alias.dat"
    alias.symlink_to(source)
    files = FileManifest(input_versions=(first, second))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for name in (source, source.name, sub / ".." / source.name, "~/input.dat"):
        assert files.input_version(name) is first
    assert files.input_version(alias) is None
    assert files.input_version(tmp_path / "missing.dat") is None


def test_result_merge_never_compares_committed_input_versions(tmp_path, monkeypatch):
    from dataclasses import replace
    from kkrunner.files.manifest import FileManifest

    path = tmp_path / "input"
    path.write_bytes(b"input")
    original = FileVersion.capture(path)
    saved = FileManifest(input_versions=(original,))
    requested = replace(saved, input_versions=(replace(original),))

    def unexpected(*args):
        pytest.fail("Result publication must not compare input provenance")

    monkeypatch.setattr(FileVersion, "__eq__", unexpected)
    merged = saved.merge_result(requested)
    assert merged.input_versions is saved.input_versions
    assert FileManifest().merge_result(requested) is requested


@pytest.mark.parametrize("failure", ["none", "transfer", "capture"])
def test_cache_baselines_survive_only_until_successful_capture(tmp_path, failure):
    from kkrunner.files.manifest import CacheEntry, FileEntry, FileManifest
    from kkrunner.files.availability import snapshot_result_files
    from kkrunner.files.versions import FileVersionCaptureError

    output = tmp_path / "out"
    output.write_bytes(b"published")
    version = FileVersion.capture(output, require_digest=True)
    caches = (
        CacheEntry(FileEntry(tmp_path / "cache.dat", "/remote/cache.dat",
                             availability_state="available"), before=(1, 2, 3, 4, 5, 6)),
        CacheEntry(FileEntry(remote_path="/remote/old-cache.dat"), before=(2, 3, 4, 5, 6, 7)),
        CacheEntry(FileEntry(tmp_path / "tree", "/remote/tree", kind="directory",
                             availability_state="skipped"), before=("directory", "old-digest")),
        CacheEntry(FileEntry(tmp_path / "new-cache.dat", "/remote/new-cache.dat",
                             availability_state="available")),
    )
    files = FileManifest(stdout=FileEntry(output, availability_state="available"),
                         output_versions=(version,), caches=caches)
    if failure == "transfer":
        files = files.with_file_availabilities({
            str(tmp_path / "cache.dat"): ("failed", "download failed"),
        })
        assert snapshot_result_files(files, sync=False) is files
    elif failure == "capture":
        output.write_bytes(b"changed")
        with pytest.raises(FileVersionCaptureError, match="Published output changed"):
            snapshot_result_files(files, sync=False)
    else:
        completed = snapshot_result_files(files, sync=False)
        assert completed.captured_at is not None
        assert completed.output_versions == (version,)
        assert completed.cache_entries == files.cache_entries
        assert completed.result_files == files.result_files
        assert completed.concrete_entries == files.concrete_entries
        assert all(cache.before is None for cache in completed.caches)
        assert snapshot_result_files(completed, sync=False) is completed

    assert files.captured_at is None
    assert tuple(cache.before for cache in files.caches) == tuple(cache.before for cache in caches)
