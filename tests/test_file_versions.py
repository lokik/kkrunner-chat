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
    directory = tmp_path / "data"
    directory.mkdir()
    version = FileVersion.capture(directory, digest=False)
    assert not version.available
    assert version.state() is FileState.OVERWRITTEN
    assert not version.is_current()


def test_strict_capture_rejects_directory(tmp_path):
    from kkrunner.files.versions import FileVersionCaptureError

    path = tmp_path / "data"
    path.mkdir()
    with pytest.raises(FileVersionCaptureError, match="Expected file"):
        FileVersion.capture(path, require_digest=True)
    assert not FileVersion.capture(path).available


def test_strict_capture_cannot_disable_digest(tmp_path):
    path = tmp_path / "data"
    path.write_bytes(b"contents")
    with pytest.raises(ValueError, match="require_digest"):
        FileVersion.capture(path, digest=False, require_digest=True)
    assert FileVersion.capture(path, require_digest=True).available


def test_current_reuses_one_content_capture(tmp_path, monkeypatch):
    from kkrunner.files import versions

    path = tmp_path / "result"
    path.write_bytes(b"old")
    original = FileVersion.capture(path)
    digest = versions.file_digest
    calls = []
    fingerprints = []
    fingerprint = versions.file_fingerprint

    def observe(path):
        calls.append(path)
        return digest(path)

    def stat(path):
        fingerprints.append(path)
        return fingerprint(path)

    monkeypatch.setattr(versions, "file_digest", observe)
    monkeypatch.setattr(versions, "file_fingerprint", stat)
    assert original.current() is original
    assert not calls
    assert fingerprints == [path]
    info = path.stat()
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))

    fingerprints.clear()
    refreshed = original.current()
    assert refreshed == original
    assert calls == [path]
    assert fingerprints == [path, path]
    calls.clear()
    assert refreshed.current() is refreshed
    assert not calls

    path.write_bytes(b"new contents")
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
    saved = FileManifest(input=FileEntry(str(path)), input_members=(FileEntry(str(path), version=original),))
    requested = replace(saved, outputs=(FileEntry(str(tmp_path / "output")),))
    assert saved.merge_result(requested) is requested

    # Equal but independently reconstructed versions are not the owner.
    reconstructed = replace(requested, input_members=(replace(saved.input_members[0], version=replace(original)),))
    assert reconstructed.input_versions == saved.input_versions
    assert saved.merge_result(reconstructed).input_members is saved.input_members

    # Equal contents do not imply an equal original stat observation.
    info = path.stat()
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
    later = FileVersion.capture(path)
    assert later == original
    assert later.fingerprint != original.fingerprint
    changed = replace(requested, input_members=(replace(saved.input_members[0], version=later),))
    merged = saved.merge_result(changed)
    assert merged.input_versions[0].fingerprint == original.fingerprint
    assert merged.outputs == requested.outputs

    missing = replace(requested, input_members=())
    assert saved.merge_result(missing).input_versions == (original,)


@pytest.mark.parametrize("strict", [False, True])
def test_capture_does_not_retry_io_errors(tmp_path, monkeypatch, strict):
    from kkrunner.files import versions

    path = tmp_path / "data"
    path.write_bytes(b"data")
    digest = versions.file_digest
    error = PermissionError("cannot read data")
    failed = False

    def fail_once(path):
        nonlocal failed
        if not failed:
            failed = True
            raise error
        return digest(path)

    monkeypatch.setattr(versions, "file_digest", fail_once)
    if strict:
        with pytest.raises(PermissionError) as raised:
            FileVersion.capture(path, require_digest=True)
        assert raised.value is error
    else:
        assert not FileVersion.capture(path).available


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


def test_directory_capture_does_not_read_children(tmp_path, monkeypatch):
    from kkrunner.files import versions

    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "data").write_bytes(b"data")

    def unexpected(path):
        pytest.fail("A directory has no file content version")

    monkeypatch.setattr(versions, "file_digest", unexpected)
    with pytest.raises(versions.FileVersionCaptureError):
        FileVersion.capture(tree, require_digest=True)
    assert not FileVersion.capture(tree).available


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
    files = FileManifest(stdout=FileEntry(path, availability_state="available", version=version))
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
    from kkrunner.files import FileEntry, FileManifest

    source = tmp_path / "input.dat"
    source.write_bytes(b"first")
    sub = tmp_path / "sub"
    sub.mkdir()
    first = FileVersion.capture(sub / ".." / source.name, require_digest=True)
    source.write_bytes(b"second")
    second = FileVersion.capture(source, require_digest=True)
    alias = tmp_path / "alias.dat"
    alias.symlink_to(source)
    files = FileManifest(input_members=tuple(FileEntry(v.path, version=v) for v in (first, second)))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for name in (source, source.name, sub / ".." / source.name, "~/input.dat"):
        assert files.input_version(name) is first
    assert files.input_version(alias) is None
    assert files.input_version(tmp_path / "missing.dat") is None


def test_result_merge_never_compares_committed_input_versions(tmp_path, monkeypatch):
    from dataclasses import replace
    from kkrunner.files.manifest import FileEntry, FileManifest

    path = tmp_path / "input"
    path.write_bytes(b"input")
    original = FileVersion.capture(path)
    saved = FileManifest(input_members=(FileEntry(path, version=original),))
    requested = replace(saved, input_members=(replace(saved.input_members[0], version=replace(original)),))

    def unexpected(*args):
        pytest.fail("Result publication must not compare input provenance")

    monkeypatch.setattr(FileVersion, "__eq__", unexpected)
    merged = saved.merge_result(requested)
    assert merged.input_members is saved.input_members
    assert FileManifest().merge_result(requested) is requested


@pytest.mark.parametrize("failure", ["none", "transfer", "capture"])
def test_cache_baselines_survive_only_until_successful_capture(tmp_path, failure):
    from dataclasses import replace
    from kkrunner.files.manifest import FileEntry, FileManifest
    from kkrunner.files.availability import snapshot_result_files
    from kkrunner.files.versions import FileVersionCaptureError

    output = tmp_path / "out"
    output.write_bytes(b"published")
    version = FileVersion.capture(output, require_digest=True)
    caches = (
        FileEntry(tmp_path / "cache.dat", "/remote/cache.dat", availability_state="available"),
        FileEntry(remote_path="/remote/old-cache.dat"),
        FileEntry(tmp_path / "tree", "/remote/tree", kind="directory", availability_state="skipped"),
        FileEntry(tmp_path / "new-cache.dat", "/remote/new-cache.dat", availability_state="available"),
    )
    baselines = {"/remote/cache.dat": (1, 2, 3, 4, 5, 6),
                 "/remote/old-cache.dat": (2, 3, 4, 5, 6, 7),
                 "/remote/tree": ("directory",)}
    caches = tuple(replace(entry, remote_baseline=baselines.get(entry.remote_path)) for entry in caches)
    files = FileManifest(stdout=FileEntry(output, availability_state="available", version=version),
                         caches=caches)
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
        assert completed.caches == tuple(replace(entry, remote_baseline=None) for entry in files.caches)
        assert not any(entry.remote_baseline is not None for entry in completed.caches)
        assert [(entry.local_path, entry.remote_path) for entry in completed.concrete_entries] == [
            (entry.local_path, entry.remote_path) for entry in files.concrete_entries
        ]
        assert snapshot_result_files(completed, sync=False) is completed

    assert files.captured_at is None
    assert {entry.remote_path: entry.remote_baseline for entry in files.caches
            if entry.remote_baseline is not None} == baselines


@pytest.mark.parametrize("changed", [False, True])
def test_metadata_only_publication_is_verified_without_hashing(tmp_path, monkeypatch, changed):
    from kkrunner.files import FileEntry, FileManifest, versions
    from kkrunner.files.availability import snapshot_result_files
    from kkrunner.files.versions import FileVersionCaptureError

    path = tmp_path / "output.dat"
    path.write_bytes(b"published")
    version = FileVersion.capture(path, digest=False)
    files = FileManifest(stdout=FileEntry(path, availability_state="available", version=version))

    def unexpected_digest(*args, **kwargs):
        pytest.fail("A metadata-only receipt cannot be verified using a new digest")

    monkeypatch.setattr(versions, "file_digest", unexpected_digest)
    if changed:
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"published")
        replacement.replace(path)
        with pytest.raises(FileVersionCaptureError, match="Published output changed before capture"):
            snapshot_result_files(files, sync=False, digest_regular_files=False)
    else:
        captured = snapshot_result_files(files, sync=False, digest_regular_files=False)
        assert captured.output_versions[0] is version
        assert captured.output_versions[0].is_current()
    assert files.captured_at is None


def test_input_version_is_owned_by_its_concrete_file(tmp_path):
    from kkrunner.files import FileEntry, FileManifest

    path = tmp_path / "input[1]"
    path.write_text("input")
    version = FileVersion.capture(path)
    entry = FileEntry(path, version=version)
    files = FileManifest(input_members=(entry,), stdin=FileEntry(path))
    assert files.input_versions == (version,)
    assert files.input_version(path) is version
    with pytest.raises(ValueError, match="concrete local file"):
        FileEntry(tmp_path / "other", version=version)
    with pytest.raises(ValueError, match="concrete local file"):
        FileEntry(path, kind="directory", version=version)
    with pytest.raises(ValueError, match="concrete local file"):
        FileEntry(remote_path="/remote/input", version=version)
    with pytest.raises(TypeError):
        FileManifest(input_versions=(version,))


def test_output_versions_belong_to_concrete_collected_entries(tmp_path):
    from dataclasses import replace
    from kkrunner.files import FileEntry, FileManifest

    path = tmp_path / "output[1]"
    path.write_text("result")
    version = FileVersion.capture(path)
    entry = FileEntry(path, availability_state="available")
    files = FileManifest(stdout=entry, stderr=entry)
    captured = files.with_output_versions((version,))
    assert captured.stdout.version is captured.stderr.version is version
    assert captured.output_versions == (version,)
    assert files.output_versions == ()
    assert captured.with_output_versions(()).output_versions == ()
    with pytest.raises(ValueError, match="concrete collected file"):
        FileManifest().with_output_versions((version,))
    with pytest.raises(TypeError):
        FileManifest(output_versions=(version,))
    # Content equality must not suppress a new fingerprint on the same entry.
    updated = replace(version, fingerprint=version.fingerprint._replace(
        mtime_ns=version.fingerprint.mtime_ns + 1,
    ))
    assert updated == version
    assert captured.with_output_versions((updated,)).stdout.version is updated



def test_final_version_index_reads_concrete_entries_without_projections(tmp_path, monkeypatch):
    from kkrunner.files import FileEntry, FileManifest

    source = tmp_path / "source"
    shared = tmp_path / "shared"
    output = tmp_path / "output"

    def entry(path, digest):
        return FileEntry(path, version=FileVersion(path, None, digest))

    first = entry(source, "first")
    later_input = entry(source, "later-input")
    before = entry(shared, "before")
    stream = entry(shared, "stream")
    after = entry(shared, "after")
    result = entry(output, "result")
    files = FileManifest(
        input_members=(first, later_input, before),
        stdout=stream, outputs=(result, after),
    )

    def unexpected(self):
        pytest.fail("The final index must not construct role-specific projections")

    monkeypatch.setattr(FileManifest, "input_versions", property(unexpected))
    monkeypatch.setattr(FileManifest, "output_versions", property(unexpected))
    versions = files.versions_by_path
    assert versions.keys() == {str(source), str(shared), str(output)}
    assert versions[str(source)] is first.version
    assert versions[str(shared)] is after.version
    assert versions[str(output)] is result.version


@pytest.mark.parametrize("digest", [False, True])
def test_final_capture_reads_publication_directly_from_entries(tmp_path, monkeypatch, digest):
    from kkrunner.files import FileEntry, FileManifest, versions
    from kkrunner.files.availability import snapshot_result_files

    path = tmp_path / "out"
    path.write_text("published")
    version = FileVersion.capture(path, digest=digest)
    files = FileManifest(stdout=FileEntry(path, availability_state="available", version=version),
                         stderr=FileEntry(path, availability_state="available"))

    def unexpected(*args, **kwargs):
        pytest.fail("Final capture must reuse the entry's publication evidence")

    monkeypatch.setattr(FileManifest, "output_versions", property(unexpected))
    monkeypatch.setattr(versions, "file_digest", unexpected)
    captured = snapshot_result_files(files, sync=False, digest_regular_files=digest)
    assert captured.captured_at is not None
    assert captured.stdout.version is captured.stderr.version is version


@pytest.mark.parametrize("reverse", [False, True])
def test_final_capture_keeps_normalized_receipt_precedence(tmp_path, reverse):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.availability import snapshot_result_files

    path = tmp_path / "out"
    sub = tmp_path / "a"
    sub.mkdir()
    alias = sub / ".." / path.name
    path.write_text("old")
    stale = FileVersion.capture(alias, require_digest=True)
    path.write_text("published")
    current = FileVersion.capture(path, require_digest=True)
    entries = (FileEntry(alias, availability_state="available", version=stale),
               FileEntry(path, availability_state="available", version=current))
    if reverse:
        entries = entries[::-1]
    manifest = FileManifest(outputs=entries)
    assert manifest.normalized_output_versions() == {str(path): current}
    assert manifest.normalized_output_versions()[str(path)] is current
    result = snapshot_result_files(manifest, sync=False)
    assert all(entry.version is current for entry in result.outputs)



def test_manifest_publication_retains_refreshed_fingerprint_without_equality(tmp_path, monkeypatch):
    from dataclasses import replace
    from kkrunner.files import FileEntry, FileManifest

    path = tmp_path / "out"
    path.write_text("unchanged")
    version = FileVersion.capture(path)
    updated = replace(version, fingerprint=version.fingerprint._replace(
        mtime_ns=version.fingerprint.mtime_ns + 1,
    ))
    assert updated == version
    output = FileEntry(path, availability_state="available", version=version)
    cache = FileEntry(tmp_path / "cache", availability_state="available")
    scratch = FileEntry(tmp_path / "scratch", collect=False)
    files = FileManifest(stdout=output, outputs=(output, scratch), caches=(cache,))

    def unexpected(*args):
        pytest.fail("Publication must not compare content identities")

    monkeypatch.setattr(FileVersion, "__eq__", unexpected)
    refreshed = files.with_output_versions((updated,))
    assert refreshed.stdout.version is refreshed.outputs[0].version is updated
    assert refreshed.outputs[1] is scratch
    assert refreshed.caches[0] is cache
    assert refreshed.with_output_versions((updated,)) is refreshed
    assert refreshed.with_file_availabilities({str(path): ("available", None)}) is refreshed
