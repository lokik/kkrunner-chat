from __future__ import annotations
from tests._helpers import named_outputs, ordinary_outputs

from kkrunner.runs.records import RunRecord
from kkrunner.files import OutputFiles
from kkrunner.files.fingerprints import FileFingerprint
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
    assert FileVersion.capture(path, previous=version) == version
    assert version.state(path) is FileState.CURRENT

    # Replacing the inode with identical bytes also retains that identity.
    replacement = tmp_path / "replacement.dat"
    replacement.write_bytes(original_content)
    os.replace(replacement, path)
    assert FileVersion.capture(path, previous=version) == version
    assert len({version, FileVersion.capture(path, previous=version)}) == 1
    assert version.state(path) is FileState.CURRENT

    # A same-size rewrite remains distinguishable even if mtime is restored.
    prior = path.stat()
    changed_content = b"other content"
    assert len(changed_content) == len(original_content)
    path.write_bytes(changed_content)
    os.utime(path, ns=(prior.st_atime_ns, prior.st_mtime_ns))
    assert version.state(path) is FileState.OVERWRITTEN
    assert FileVersion.capture(path, previous=version) != version

    # A missing file takes precedence over its previous content identity.
    path.unlink()
    assert version.state(path) is FileState.MISSING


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


def test_capture_rejects_directory_without_reading_children(tmp_path, monkeypatch):
    from kkrunner.files import queries
    from kkrunner.files.versions import FileVersionCaptureError

    directory = tmp_path / "data"
    directory.mkdir()
    (directory / "child").write_bytes(b"payload")
    monkeypatch.setattr(queries, "open_regular_file", lambda *a, **k: pytest.fail("Directory content is not a file version"))
    with pytest.raises(FileVersionCaptureError, match="Expected file"):
        FileVersion.capture(directory, require_digest=True)
    for digest in (False, True):
        version = FileVersion.capture(directory, digest=digest)
        assert not version.available
        assert version.state(directory) is FileState.OVERWRITTEN
        assert not version.is_current(directory)


def test_strict_capture_cannot_disable_digest(tmp_path):
    path = tmp_path / "data"
    path.write_bytes(b"contents")
    with pytest.raises(ValueError, match="require_digest"):
        FileVersion.capture(path, digest=False, require_digest=True)
    assert FileVersion.capture(path, require_digest=True).available
    with pytest.raises(ValueError, match="strict capture"):
        FileVersion.capture(path, before=FileVersion.capture(path, digest=False).fingerprint)
    version = FileVersion.capture(path, require_digest=True)
    with pytest.raises(ValueError, match="strict capture of a path"):
        FileVersion.capture(path, previous=version, before=version.fingerprint, require_digest=True)
    assert FileVersion.capture(path, previous=version, digest=False).digest is None


def test_current_reuses_one_content_capture(tmp_path, monkeypatch):
    from kkrunner.files import queries

    path = tmp_path / "result"
    path.write_bytes(b"old")
    original = FileVersion.capture(path)
    open_file, stat_file = queries.open_regular_file, os.stat
    calls, stats = [], []

    def observe(source, **kwargs):
        calls.append(os.fspath(source))
        return open_file(source, **kwargs)

    def inspect(source, *args, **kwargs):
        if source == path or source == str(path):
            stats.append(source)
        return stat_file(source, *args, **kwargs)

    monkeypatch.setattr(queries, "open_regular_file", observe)
    monkeypatch.setattr(os, "stat", inspect)
    assert FileVersion.capture(path, previous=original) is original
    assert not calls
    assert len(stats) == 1
    info = path.stat()
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))

    stats.clear()
    refreshed = FileVersion.capture(path, previous=original)
    assert len(stats) == 2  # initial pathname observation and final verification
    assert refreshed == original
    assert refreshed.fingerprint != original.fingerprint
    assert calls == [str(path)]
    calls.clear()
    stats.clear()
    assert FileVersion.capture(path, previous=refreshed) is refreshed
    assert not calls
    assert len(stats) == 1

    path.write_bytes(b"new contents")
    stats.clear()
    refreshed = FileVersion.capture(path, previous=refreshed)
    assert len(stats) == 2
    assert refreshed.available
    assert refreshed != original
    assert calls == [str(path)]


def test_strict_capture_retries_observed_file_rewrite(tmp_path, monkeypatch):
    from kkrunner.files import queries

    path = tmp_path / "data"
    path.write_bytes(b"old")
    open_file = queries.open_regular_file
    calls = []

    def rewrite_once(source, **kwargs):
        result = open_file(source, **kwargs)
        calls.append(source)
        if len(calls) == 1:
            path.write_bytes(b"new contents")
        return result

    monkeypatch.setattr(queries, "open_regular_file", rewrite_once)
    captured = FileVersion.capture(path, require_digest=True)
    assert calls == [str(path), str(path)]
    assert captured.digest == queries.file_digest(path)
    assert captured.is_current(path)


@pytest.mark.parametrize("operation", ["state", "strict", "best_effort"])
@pytest.mark.parametrize("stage", ["before", "digest", "after"])
@pytest.mark.parametrize("error, expected", [
    (FileNotFoundError, FileState.MISSING),
    (PermissionError, FileState.UNAVAILABLE),
])
def test_file_identity_io_failure_is_not_retried(tmp_path, monkeypatch, operation, stage, error, expected):
    from dataclasses import replace
    from kkrunner.files import queries, versions

    path = tmp_path / "data"
    path.write_bytes(b"data")
    captured = FileVersion.capture(path, require_digest=True)
    fingerprint = versions.file_fingerprint
    open_file, stat_file = queries.open_regular_file, os.stat
    failure = error("test failure")
    events = []
    opened = False

    def observe(source):
        events.append("before")
        if stage == "before":
            raise failure
        return fingerprint(source)

    def read(source, **kwargs):
        nonlocal opened
        events.append("digest")
        if stage == "digest":
            raise failure
        result = open_file(source, **kwargs)
        opened = True
        return result

    def inspect(source, *args, **kwargs):
        if opened and (source == path or source == str(path)):
            events.append("after")
            if stage == "after":
                raise failure
        return stat_file(source, *args, **kwargs)

    monkeypatch.setattr(versions, "file_fingerprint", observe)
    monkeypatch.setattr(queries, "open_regular_file", read)
    monkeypatch.setattr(os, "stat", inspect)
    if operation == "state":
        assert replace(captured, fingerprint=None).state(path) is expected
    elif operation == "strict":
        with pytest.raises(error) as raised:
            FileVersion.capture(path, require_digest=True)
        assert raised.value is failure
    else:
        observed = FileVersion.capture(path)
        assert observed.digest is None
        assert observed.fingerprint == (None if stage == "before" else captured.fingerprint)
    stages = ["before", "digest", "after"]
    assert events == stages[:stages.index(stage) + 1]


def test_version_state_skips_hash_for_different_file_size(tmp_path, monkeypatch):
    from dataclasses import replace
    from kkrunner.files import queries

    path = tmp_path / "data"
    path.write_bytes(b"old")
    original = FileVersion.capture(path, require_digest=True)
    without_fingerprint = replace(original, fingerprint=None)
    path.write_bytes(b"new contents")
    open_file = queries.open_regular_file
    calls = []

    def observe(source, **kwargs):
        calls.append(os.fspath(source))
        return open_file(source, **kwargs)

    monkeypatch.setattr(queries, "open_regular_file", observe)
    assert original.state(path) is FileState.OVERWRITTEN
    assert calls == []
    # Remote provenance may carry only a digest, not a local fingerprint.
    assert without_fingerprint.state(path) is FileState.OVERWRITTEN
    assert calls == [str(path)]

    # Equal size alone does not establish content identity.
    path.write_bytes(b"new")
    calls.clear()
    assert original.state(path) is FileState.OVERWRITTEN
    assert calls == [str(path)]


@pytest.mark.parametrize("digest", [False, True])
@pytest.mark.parametrize("changed", [False, True])
def test_final_capture_verifies_and_reuses_published_version(tmp_path, monkeypatch, digest, changed):
    from kkrunner.files import FileEntry, FileManifest, queries
    from kkrunner.files.availability import snapshot_result_files
    from kkrunner.files.versions import FileVersionCaptureError

    path = tmp_path / "output.dat"
    path.write_bytes(b"published")
    version = FileVersion.capture(path, digest=digest)
    files = FileManifest(outputs=named_outputs(
        stdout=FileEntry(path, availability_state="available", version=version),
        stderr=FileEntry(path, availability_state="available", version=version), concrete=True))

    def unexpected(*args, **kwargs):
        pytest.fail("Final capture must reuse the entry's publication evidence")

    if not changed or not digest:
        monkeypatch.setattr(queries, "open_regular_file", unexpected)
    if changed:
        if digest:
            path.write_bytes(b"replaced after publication")
        else:
            replacement = tmp_path / "replacement"
            replacement.write_bytes(b"published")
            replacement.replace(path)
        with pytest.raises(FileVersionCaptureError, match="Published output changed before capture"):
            snapshot_result_files(files, sync=False, digest_regular_files=digest)
    else:
        captured = snapshot_result_files(files, sync=False, digest_regular_files=digest)
        assert captured.outputs.captured_at is not None
        assert captured.outputs.stdout.version is captured.outputs.stderr.version is version
        assert captured.outputs.stdout.version.is_current(captured.outputs.stdout.local_path)
    assert files.outputs.captured_at is None
    assert files.outputs.stdout.version is version
    assert files.outputs.stdout is files.outputs.stderr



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
    baselines = {"/remote/cache.dat": FileFingerprint(1, 2, 0o100644, 4, 5, 6),
                 "/remote/old-cache.dat": FileFingerprint(2, 3, 0o100644, 5, 6, 7),
                 "/remote/tree": FileFingerprint(1, 2, 0o40755, 0, 0, 0)}
    files = FileManifest(outputs=OutputFiles(declarations=None,members=(FileEntry(output, availability_state="available", version=version),), stdout_index=0, caches=caches, cache_baselines=tuple(baselines.items())))
    if failure == "transfer":
        files = files.with_outputs(files.outputs.publish_results({str(tmp_path / "cache.dat"): {"availability": ("failed", "download failed")}}))
        assert snapshot_result_files(files, sync=False) is files
    elif failure == "capture":
        output.write_bytes(b"changed")
        with pytest.raises(FileVersionCaptureError, match="Published output changed"):
            snapshot_result_files(files, sync=False)
    else:
        completed = snapshot_result_files(files, sync=False)
        assert completed.outputs.captured_at is not None
        assert tuple(completed.outputs.versions_by_path().values()) == (version,)
        assert completed.outputs.caches is files.outputs.caches
        assert completed.outputs.cache_baselines == ()
        assert [(entry.local_path, entry.remote_path) for entry in completed.namespace_entries()] == [
            (entry.local_path, entry.remote_path) for entry in files.namespace_entries()
        ]
        assert snapshot_result_files(completed, sync=False) is completed

    assert files.outputs.captured_at is None
    assert dict(files.outputs.cache_baselines) == baselines


def test_input_version_is_owned_by_its_concrete_file(tmp_path):
    from kkrunner.files import FileEntry, FileManifest

    path = tmp_path / "input[1]"
    path.write_text("input")
    version = FileVersion.capture(path)
    entry = FileEntry(path, version=version)
    files = FileManifest(input_declarations=None, input_members=(entry,), stdin_path=path)
    assert files.inputs[0].version is version
    other = tmp_path / "other"
    other.write_text("different")
    alias = FileEntry(other, version=version)
    assert alias.version is entry.version
    assert entry.version.is_current(path)
    assert not alias.version.is_current(other)
    with pytest.raises(ValueError, match="concrete local file"):
        FileEntry(path, kind="directory", version=version)
    with pytest.raises(ValueError, match="concrete local file"):
        FileEntry(remote_path="/remote/input", version=version)


def test_output_versions_belong_to_concrete_collected_entries(tmp_path):
    from kkrunner.files import FileEntry, FileManifest

    path = tmp_path / "output[1]"
    path.write_text("result")
    version = FileVersion.capture(path)
    entry = FileEntry(path, availability_state="available")
    files = FileManifest(outputs=named_outputs(stdout=entry, stderr=entry))
    captured = files.with_outputs(files.outputs.publish_results({str(path): {"version": version}}))
    assert captured.outputs.stdout is captured.outputs.stderr is captured.outputs.entries[0]
    assert captured.outputs.stdout.version is version
    assert tuple(captured.outputs.versions_by_path().values()) == (version,)
    assert tuple(files.outputs.versions_by_path().values()) == ()
    assert captured.outputs.publish_results({}) is captured.outputs
    with pytest.raises(ValueError, match="concrete collected file"):
        OutputFiles().publish_results({str(path): {"version": version}})



@pytest.mark.parametrize("last_state", ["available", "skipped"])
@pytest.mark.parametrize("first_receipt", [False, True])
def test_final_capture_uses_last_receipt_for_canonical_path(tmp_path, last_state, first_receipt):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.availability import snapshot_result_files

    path = tmp_path / "out"
    alias = tmp_path / "unused" / ".." / path.name
    path.write_text("old")
    stale = FileVersion.capture(alias, require_digest=True)
    path.write_text("published")
    current = FileVersion.capture(path, require_digest=True)
    unused = tmp_path / "skipped"
    unused.write_text("not selected")
    unused_version = FileVersion.capture(unused, require_digest=True)
    unused.unlink()
    entries = (FileEntry(alias, availability_state="available", version=stale if first_receipt else None),
               FileEntry(path, availability_state=last_state, version=current),
               FileEntry(unused, availability_state="skipped", version=unused_version))
    assert entries[0].local_path == entries[1].local_path == str(path)
    manifest = FileManifest(outputs=OutputFiles(declarations=None,members=entries))
    result = snapshot_result_files(manifest, sync=False)
    assert ordinary_outputs(result.outputs)[0].version is ordinary_outputs(result.outputs)[1].version is current
    assert ordinary_outputs(result.outputs)[2].version is None
    assert ordinary_outputs(manifest.outputs)[2].version is unused_version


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
    files = FileManifest(input_declarations=None, input_members=(entry,), input_path=spelling, stdin_path=spelling)
    assert version.digest == FileVersion.capture(path, require_digest=True).digest
    assert FileOperations().capture_version(spelling).digest == version.digest
    assert entry.local_path == str(path)
    assert files.input is files.stdin is entry
    assert files.input.version is version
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
    other_path = tmp_path / "other"
    other_path.write_text("independent result")
    other = FileEntry(other_path, availability_state="available", version=FileVersion.capture(other_path))
    cache = FileEntry(tmp_path / "cache", availability_state="available")
    scratch = FileEntry(tmp_path / "scratch")
    files = FileManifest(outputs=OutputFiles(declarations=(output, other), uncollected=(scratch,), caches=(cache,), stdout_index=0, stderr_index=0))

    def unexpected(*args):
        pytest.fail("Publication must not compare content identities")

    monkeypatch.setattr(FileVersion, "__eq__", unexpected)
    refreshed = files.with_outputs(files.outputs.publish_results({str(path): {"version": updated}}))
    assert refreshed.outputs.stdout.version is refreshed.outputs.stderr.version is refreshed.outputs.entries[0].version is updated
    assert refreshed.outputs.uncollected == (scratch,)
    assert refreshed.outputs.entries[1] is other
    assert refreshed.outputs.caches[0] is cache
    assert refreshed.with_outputs(refreshed.outputs.publish_results({str(path): {"version": updated}})) is refreshed
    assert refreshed.with_outputs(refreshed.outputs.publish_results({str(path): {"availability": ("available", None)}})) is refreshed


def test_result_publication_updates_identity_and_availability_together(tmp_path):
    from kkrunner.files import FileEntry, FileManifest, OutputFiles

    path = tmp_path / "out"
    path.write_text("result")
    version = FileVersion.capture(path)
    output = FileEntry(path, availability_state="pending")
    cache = FileEntry(path, availability_state="pending")
    scratch = FileEntry(path)
    files = FileManifest(outputs=named_outputs((), (cache,), uncollected=(scratch,), stdout=output))
    published = files.with_outputs(files.outputs.publish_results({str(path): {"availability": ("available", None), "version": version}}))
    assert published.outputs.stdout.version is version
    assert published.outputs.stdout.availability_state == "available"
    assert published.outputs.caches[0].availability_state == "available"
    assert published.outputs.caches[0].version is None
    assert published.outputs.uncollected == (scratch,)
    assert published.with_outputs(published.outputs.publish_results({str(path): {"availability": ("available", None), "version": version}})) is published
    assert published.with_outputs(published.outputs.publish_results({str(path): {"availability": ("failed", "error")}})).outputs.stdout.version is version
    assert published.outputs.publish_results({}) is published.outputs


def test_file_state_reads_final_literal_versions(tmp_path):
    from kkrunner.files import FileEntry, FileManifest, OutputFiles

    path = tmp_path / "out"
    path.write_text("before")
    path.write_text("after")
    final = FileVersion.capture(path)
    files = FileManifest(outputs=OutputFiles(declarations=None,
        members=(FileEntry(path, version=final),), stdout_index=0, stderr_index=0,
        captured_at="2026-11-30T12:00:00+00:00"))

    assert files.outputs.state is FileState.CURRENT
    path.write_text("different")
    assert files.outputs.state is FileState.OVERWRITTEN


def test_final_capture_publishes_versions_and_retires_baselines(tmp_path):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.availability import snapshot_result_files

    path = tmp_path / "out"
    path.write_text("result")
    output = FileEntry(path, availability_state="available")
    remote_cache = FileEntry(remote_path="/remote/old-cache")
    unchanged = FileEntry(tmp_path / "cache", availability_state="available")
    files = FileManifest(outputs=OutputFiles(declarations=None,members=(output,), caches=(remote_cache, unchanged),
                         cache_baselines=((remote_cache.remote_path, FileFingerprint(1, 2, 0o100644, 0, 0, 0)),)))
    captured = snapshot_result_files(files, sync=False)
    assert captured.outputs.captured_at is not None
    assert ordinary_outputs(captured.outputs)[0].version.is_current(path)
    assert captured.outputs.cache_baselines == ()
    assert captured.outputs.caches[0] is remote_cache
    assert captured.outputs.caches[0].remote_path == remote_cache.remote_path
    assert captured.outputs.caches[1] is unchanged
    assert files.outputs.caches[0] is remote_cache
    assert ordinary_outputs(files.outputs)[0] is output
    assert files.outputs.captured_at is None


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
        FileVersion(raw, version.digest)
    with pytest.raises(TypeError, match="FileFingerprint"):
        FileVersion(version.fingerprint._asdict(), version.digest)
    with pytest.raises(TypeError, match="array"):
        FileVersion.from_dict(dict(fingerprint=version.fingerprint._asdict(),
                                   digest=version.digest))

    store = RunStore(tmp_path / "runs")
    record = RunRecord.new(store=store, directory=tmp_path, files=FileManifest(input_declarations=None, input_members=(FileEntry(path, version=version),)))
    stored = store.save(record)
    restored = store.get(stored.id).files.inputs[0].version
    assert restored == version
    assert isinstance(restored.fingerprint, FileFingerprint)
    assert restored.fingerprint == version.fingerprint
    encoded = json.loads(json.dumps(stored.to_dict()))
    assert encoded["files"]["inputs"][0]["version"]["fingerprint"] == raw


def test_cache_baselines_round_trip_as_immutable_observations(tmp_path):
    import json
    from kkrunner import RunManager, RunStore
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.fingerprints import file_fingerprint

    path = tmp_path / "cache"
    path.write_text("contents")
    signature = file_fingerprint(path)
    directory = file_fingerprint(tmp_path)
    caches = (
        FileEntry(path, "/work/cache"),
        FileEntry(remote_path="/work/tree", kind="directory"),
    )
    store = RunStore(tmp_path / "runs")
    record = store.save(RunRecord.new(store=store,
        directory=tmp_path, files=FileManifest(outputs=OutputFiles(caches=caches,
            cache_baselines=(("/work/cache", signature), ("/work/tree", directory)))),
    ))
    encoded = json.loads(json.dumps(record.to_dict()))
    assert encoded["files"]["outputs"]["cache_baselines"] == [
        ["/work/cache", list(signature)], ["/work/tree", list(directory)],
    ]
    restored = store.get(record.id).files.outputs
    assert restored == record.files.outputs
    assert all(isinstance(value, FileFingerprint) for _, value in restored.cache_baselines)
    with pytest.raises(TypeError, match="fingerprint"):
        OutputFiles(cache_baselines=(("/work/cache", list(signature)),))
    encoded["files"]["outputs"]["cache_baselines"][0][1] = "invalid"
    with pytest.raises(TypeError, match="array"):
        FileManifest.from_dict(encoded["files"])


@pytest.mark.parametrize("sync", [False, True])
def test_final_capture_synchronizes_materialized_directory_members(tmp_path, monkeypatch, sync):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.availability import snapshot_result_files
    from kkrunner.files import availability

    tree = tmp_path / "tree"
    empty = tree / "empty"
    data = tree / "data"
    empty.mkdir(parents=True)
    data.mkdir()
    member = data / "result"
    member.write_text("result")
    entries = tuple(FileEntry(path, kind=kind, availability_state="available")
                    for path, kind in ((tree, "directory"), (empty, "directory"),
                                       (data, "directory"), (member, "file")))
    files = FileManifest(outputs=OutputFiles(declarations=None,members=entries))
    synced = []
    monkeypatch.setattr(availability, "sync_file_data",
                        lambda path, fingerprint: synced.append(("file", path)))
    from kkrunner.support import durability
    monkeypatch.setattr(durability, "fsync_directory",
                        lambda path: synced.append(("directory", path)))

    captured = snapshot_result_files(files, sync=sync)
    assert captured.outputs.captured_at is not None
    if sync:
        assert synced == [("file", str(member)), ("directory", str(data)),
                          ("directory", str(empty)), ("directory", str(tree)),
                          ("directory", str(tmp_path))]
    else:
        assert not synced


def test_pathless_content_identity_is_shared_without_sharing_file_location(tmp_path):
    from dataclasses import asdict
    from kkrunner.files import FileEntry

    first, second = tmp_path / "first", tmp_path / "second"
    first.write_bytes(b"same contents")
    second.write_bytes(b"same contents")
    version = FileVersion.capture(first, require_digest=True)
    assert version == FileVersion.capture(second, require_digest=True)
    assert hash(version) == hash(FileVersion.capture(second, require_digest=True))
    assert set(asdict(version)) == {"fingerprint", "digest"}
    entries = FileEntry(first, version=version), FileEntry(second, version=version)
    assert entries[0] != entries[1]
    assert entries[0].version is entries[1].version
    second.write_bytes(b"other content")
    assert version.is_current(first)
    assert not version.is_current(second)


def test_manifest_version_selection_preserves_original_and_last_receipt(tmp_path):
    from kkrunner.files import FileEntry, FileManifest

    path = tmp_path / "in-place"
    path.write_text("original")
    original = FileVersion.capture(path)
    path.write_text("first output")
    first = FileVersion.capture(path)
    path.write_text("last output")
    final = FileVersion.capture(path)
    path.unlink()
    files = FileManifest(input_declarations=None, input_members=(FileEntry(path, version=original),),
        outputs=OutputFiles(declarations=None, members=(FileEntry(path, version=first),
            FileEntry(path, version=final), FileEntry(path))))
    assert [entry.version for entry in files.versioned_entries()] == [final, first, original]
    assert [entry.version for entry in files.versioned_entries(original_input=True)] == [original]
