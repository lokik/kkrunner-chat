from __future__ import annotations

from kkrunner.files import InputFiles, OutputDeclarations, OutputFiles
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
    files = FileManifest(outputs=OutputFiles(stdout=FileEntry(path, availability_state="available", version=version)))
    if changed:
        path.write_bytes(b"replaced after publication")
        with pytest.raises(FileVersionCaptureError, match="Published output changed before capture"):
            snapshot_result_files(files, sync=False)
        assert files.captured_at is None
        assert tuple(files.outputs.versions_by_path().values()) == (version,)
    else:
        def unexpected_digest(path):
            pytest.fail("Unchanged published file should not be hashed again")

        monkeypatch.setattr(versions, "file_digest", unexpected_digest)
        captured = snapshot_result_files(files, sync=False)
        assert captured.captured_at is not None
        assert tuple(captured.outputs.versions_by_path().values())[0] is version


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
    files = FileManifest(inputs=InputFiles(tuple(FileEntry(v.path, version=v) for v in (first, second))))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for name in (source, source.name, sub / ".." / source.name, "~/input.dat"):
        assert files.inputs.version(name) is first
    assert files.inputs.version(alias) is None
    assert files.inputs.version(tmp_path / "missing.dat") is None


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
    files = FileManifest(
                         outputs=OutputFiles(caches=caches, stdout=FileEntry(output, availability_state="available", version=version)))
    if failure == "transfer":
        files = files.publish_results(availability={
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
        assert tuple(completed.outputs.versions_by_path().values()) == (version,)
        assert completed.caches == tuple(replace(entry, remote_baseline=None) for entry in files.caches)
        assert not any(entry.remote_baseline is not None for entry in completed.caches)
        assert [(entry.local_path, entry.remote_path) for entry in completed.namespace_entries()] == [
            (entry.local_path, entry.remote_path) for entry in files.namespace_entries()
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
    files = FileManifest(outputs=OutputFiles(stdout=FileEntry(path, availability_state="available", version=version)))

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
        assert tuple(captured.outputs.versions_by_path().values())[0] is version
        assert tuple(captured.outputs.versions_by_path().values())[0].is_current()
    assert files.captured_at is None


def test_input_version_is_owned_by_its_concrete_file(tmp_path):
    from kkrunner.files import FileEntry, FileManifest

    path = tmp_path / "input[1]"
    path.write_text("input")
    version = FileVersion.capture(path)
    entry = FileEntry(path, version=version)
    files = FileManifest(inputs=InputFiles((entry,)), stdin_path=path)
    assert files.inputs.versions == (version,)
    assert files.inputs.version(path) is version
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
    files = FileManifest(outputs=OutputDeclarations(stdout=entry, stderr=entry))
    captured = files.publish_results(versions={str(path): version})
    assert captured.stdout.version is captured.stderr.version is version
    assert tuple(captured.outputs.versions_by_path().values()) == (version,)
    assert tuple(files.outputs.versions_by_path().values()) == ()
    assert tuple(captured.publish_results(versions={}).outputs.versions_by_path().values()) == ()
    with pytest.raises(ValueError, match="concrete collected file"):
        FileManifest().publish_results(versions={str(path): version})
    with pytest.raises(TypeError):
        FileManifest(output_versions=(version,))
    # Content equality must not suppress a new fingerprint on the same entry.
    updated = replace(version, fingerprint=version.fingerprint._replace(
        mtime_ns=version.fingerprint.mtime_ns + 1,
    ))
    assert updated == version
    assert captured.publish_results(versions={str(path): updated}).stdout.version is updated



@pytest.mark.parametrize("digest", [False, True])
def test_final_capture_reads_publication_directly_from_entries(tmp_path, monkeypatch, digest):
    from kkrunner.files import FileEntry, FileManifest, versions
    from kkrunner.files.availability import snapshot_result_files

    path = tmp_path / "out"
    path.write_text("published")
    version = FileVersion.capture(path, digest=digest)
    files = FileManifest(outputs=OutputFiles(stdout=FileEntry(path, availability_state="available", version=version), stderr=FileEntry(path, availability_state="available")))

    def unexpected(*args, **kwargs):
        pytest.fail("Final capture must reuse the entry's publication evidence")

    monkeypatch.setattr(OutputFiles, "versions_by_path", unexpected)
    monkeypatch.setattr(versions, "file_digest", unexpected)
    captured = snapshot_result_files(files, sync=False, digest_regular_files=digest)
    assert captured.captured_at is not None
    assert captured.stdout.version is captured.stderr.version is version


def test_final_capture_uses_last_receipt_for_canonical_path(tmp_path):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.availability import snapshot_result_files

    path = tmp_path / "out"
    alias = tmp_path / "unused" / ".." / path.name
    path.write_text("old")
    stale = FileVersion.capture(alias, require_digest=True)
    path.write_text("published")
    current = FileVersion.capture(path, require_digest=True)
    entries = (FileEntry(alias, availability_state="available", version=stale),
               FileEntry(path, availability_state="available", version=current))
    assert stale.path == current.path == path
    assert entries[0].local_path == entries[1].local_path == str(path)
    manifest = FileManifest(outputs=OutputFiles(entries))
    assert manifest.outputs.versions_by_path() == {str(path): current}
    assert manifest.outputs.versions_by_path()[str(path)] is current
    result = snapshot_result_files(manifest, sync=False)
    assert all(entry.version is current for entry in result.outputs)


def test_file_identity_normalizes_before_observing_symlink_parent(tmp_path, monkeypatch):
    from kkrunner.files import FileEntry, FileManifest, FileOperations

    (tmp_path / "other" / "child").mkdir(parents=True)
    (tmp_path / "alias").symlink_to(tmp_path / "other" / "child", target_is_directory=True)
    path = tmp_path / "value"
    path.write_text("lexical")
    (tmp_path / "other" / "value").write_text("different")
    monkeypatch.chdir(tmp_path)
    spelling = "alias/../value"
    version = FileVersion.capture(spelling, require_digest=True)
    entry = FileEntry(spelling, version=version)
    files = FileManifest(inputs=InputFiles((entry,)), input_path=spelling, stdin_path=spelling)
    assert version.path == path
    assert version.digest == FileVersion.capture(path, require_digest=True).digest
    assert FileOperations().capture_version(spelling).digest == version.digest
    assert entry.local_path == str(path)
    assert files.input is files.stdin is entry
    assert files.inputs.version(spelling) is version
    # Ordinary symbolic aliases remain distinct lexical identities.
    assert FileEntry("alias").local_path == str(tmp_path / "alias")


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
    files = FileManifest( outputs=OutputDeclarations((output, scratch), caches=(cache,), stdout=output),)

    def unexpected(*args):
        pytest.fail("Publication must not compare content identities")

    monkeypatch.setattr(FileVersion, "__eq__", unexpected)
    refreshed = files.publish_results(versions={str(path): updated})
    assert refreshed.stdout.version is refreshed.outputs[0].version is updated
    assert refreshed.outputs[1] is scratch
    assert refreshed.caches[0] is cache
    assert refreshed.publish_results(versions={str(path): updated}) is refreshed
    assert refreshed.publish_results(availability={str(path): ("available", None)}) is refreshed


def test_result_publication_updates_identity_and_availability_together(tmp_path):
    from kkrunner.files import FileEntry, FileManifest, OutputDeclarations

    path = tmp_path / "out"
    path.write_text("result")
    version = FileVersion.capture(path)
    output = FileEntry(path, availability_state="pending")
    cache = FileEntry(path, availability_state="pending")
    scratch = FileEntry(path, collect=False)
    files = FileManifest(outputs=OutputDeclarations((scratch,), (cache,), stdout=output))
    published = files.publish_results(
        availability={str(path): ("available", None)}, versions={str(path): version},
    )
    assert published.stdout.version is version
    assert published.stdout.availability_state == "available"
    assert published.caches[0].availability_state == "available"
    assert published.caches[0].version is None
    assert published.outputs[0] is scratch
    assert published.publish_results(availability={str(path): ("available", None)},
                                     versions={str(path): version}) is published
    assert published.publish_results(availability={str(path): ("failed", "error")}).stdout.version is version
    assert published.publish_results(versions={}).stdout.version is None


def test_file_state_reads_final_literal_versions(tmp_path):
    from kkrunner.files import FileEntry, FileManifest, OutputFiles

    path = tmp_path / "out"
    path.write_text("before")
    old = FileVersion.capture(path)
    path.write_text("after")
    final = FileVersion.capture(path)
    files = FileManifest(outputs=OutputFiles(
        (FileEntry(path, version=final),), stdout=FileEntry(path, version=old),
        captured_at="2026-11-30T12:00:00+00:00",
    ))

    assert files.state is FileState.CURRENT
    path.write_text("different")
    assert files.state is FileState.OVERWRITTEN


def test_final_capture_publishes_versions_and_retires_baselines_in_one_update(tmp_path, monkeypatch):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files import manifest as model
    from kkrunner.files.availability import snapshot_result_files

    path = tmp_path / "out"
    path.write_text("result")
    output = FileEntry(path, availability_state="available")
    remote_cache = FileEntry(remote_path="/remote/old-cache", remote_baseline=(1, 2))
    unchanged = FileEntry(tmp_path / "cache", availability_state="available")
    files = FileManifest(outputs=OutputFiles((output,), (remote_cache, unchanged)))
    original_replace = model.replace
    updates = []

    def observe_replace(instance, **changes):
        if isinstance(instance, (FileManifest, OutputFiles)):
            updates.append(type(instance))
        return original_replace(instance, **changes)

    monkeypatch.setattr(model, "replace", observe_replace)
    captured = snapshot_result_files(files, sync=False)
    assert updates == [OutputFiles, FileManifest]
    assert captured.captured_at is not None
    assert captured.outputs[0].version.is_current()
    assert captured.caches[0].remote_baseline is None
    assert captured.caches[0].remote_path == remote_cache.remote_path
    assert captured.caches[1] is unchanged
    assert files.caches[0] is remote_cache
    assert files.outputs[0] is output
    assert files.captured_at is None


def test_file_version_decodes_fingerprint_only_at_history_boundary(tmp_path):
    import json
    from kkrunner import RunManager, RunStore
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.fingerprints import FileFingerprint

    path = tmp_path / "input"
    path.write_text("contents")
    version = FileVersion.capture(path, require_digest=True)
    raw = list(version.fingerprint)

    with pytest.raises(TypeError, match="FileFingerprint"):
        FileVersion(path, raw, version.digest)
    with pytest.raises(TypeError, match="FileFingerprint"):
        FileVersion(path, version.fingerprint._asdict(), version.digest)
    with pytest.raises(TypeError, match="array"):
        FileVersion.from_dict(dict(path=str(path), fingerprint=version.fingerprint._asdict(),
                                   digest=version.digest))

    store = RunStore(tmp_path / "runs")
    record = RunManager(store).new_record(directory=tmp_path, files=FileManifest(
        inputs=InputFiles((FileEntry(path, version=version),)),
    ))
    stored = store.save(record)
    restored = store.get(stored.id).files.inputs.entries[0].version
    assert restored == version
    assert isinstance(restored.fingerprint, FileFingerprint)
    assert restored.fingerprint == version.fingerprint
    encoded = json.loads(json.dumps(stored.to_dict()))
    assert encoded["files"]["inputs"]["entries"][0]["version"]["fingerprint"] == raw


def test_cache_baselines_round_trip_as_immutable_observations(tmp_path):
    import json
    from kkrunner import RunManager, RunStore
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.fingerprints import file_fingerprint

    path = tmp_path / "cache"
    path.write_text("contents")
    signature = tuple(file_fingerprint(path))
    caches = (
        FileEntry(path, "/work/cache", remote_baseline=signature),
        FileEntry(remote_path="/work/tree", kind="directory", remote_baseline=("directory",)),
    )
    store = RunStore(tmp_path / "runs")
    record = store.save(RunManager(store).new_record(
        directory=tmp_path, files=FileManifest(outputs=OutputDeclarations(caches=caches)),
    ))
    encoded = json.loads(json.dumps(record.to_dict()))
    assert [entry["remote_baseline"] for entry in encoded["files"]["outputs"]["caches"]] == [
        list(signature), ["directory"],
    ]
    assert store.get(record.id).files.caches == caches
    with pytest.raises(TypeError, match="tuple"):
        FileEntry(path, "/work/cache", remote_baseline=list(signature))
    encoded["files"]["outputs"]["caches"][0]["remote_baseline"] = "invalid"
    with pytest.raises(TypeError, match="array"):
        FileManifest.from_dict(encoded["files"])
