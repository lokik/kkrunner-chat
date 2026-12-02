from __future__ import annotations
from tests._helpers import named_outputs, ordinary_outputs

from kkrunner.files import OutputFiles
from kkrunner.files.fingerprints import FileFingerprint
import os

import pytest

from kkrunner.files.versions import FileState, FileVersion


def test_file_version_identity_and_metadata_only_capture(tmp_path):
    path = tmp_path / "result.dat"
    path.write_bytes(b"contents")

    version = FileVersion.capture(path, digest=False)

    assert version.digest is None
    assert version.available is False
    content_version = FileVersion.capture(path)
    assert version.fingerprint == content_version.fingerprint
    assert len({version, content_version, FileVersion.capture(path, digest=False)}) == 2
    assert FileVersion.capture(path, expected=version, digest=False, strict=True) == version
    assert FileVersion.capture(path, expected=version).matches(version) is False
    assert version.matches(content_version) and not content_version.matches(version)
    assert not FileVersion(None).matches(FileVersion(None))
    with pytest.raises(ValueError, match="previous or expected"):
        FileVersion.capture(path, previous=content_version, expected=version)
    assert FileVersion.capture(path, previous=content_version, digest=False).digest is None
    info = path.stat()
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
    refreshed = FileVersion.capture(path, previous=content_version)
    assert refreshed == content_version and refreshed.fingerprint != content_version.fingerprint

    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"contents")
    os.replace(replacement, path)
    assert content_version.state(path) is FileState.CURRENT

    prior = path.stat()
    path.write_bytes(b"modified")
    os.utime(path, ns=(prior.st_atime_ns, prior.st_mtime_ns))
    assert content_version.state(path) is FileState.OVERWRITTEN
    from dataclasses import replace
    from kkrunner.files.versions import FileVersionCaptureError
    with pytest.raises(FileVersionCaptureError, match="File identity changed"):
        FileVersion.capture(path, expected=content_version)
    assert replace(content_version, fingerprint=None).state(path) is FileState.OVERWRITTEN
    path.unlink()
    assert content_version.state(path) is FileState.MISSING


def test_capture_rejects_directory_without_reading_children(tmp_path, monkeypatch):
    from kkrunner.files import queries
    from kkrunner.files.versions import FileVersionCaptureError

    directory = tmp_path / "data"
    directory.mkdir()
    child = directory / "child"
    child.write_bytes(b"payload")
    from kkrunner.files import FileEntry
    version = FileVersion.capture(child)
    for fields in ({"local_path": directory, "kind": "directory"}, {"remote_path": "/remote/input"}):
        with pytest.raises(ValueError, match="concrete local file"):
            FileEntry(version=version, **fields)
    monkeypatch.setattr(queries, "open_regular_file", lambda *a, **k: pytest.fail("Directory content is not a file version"))
    for digest in (False, True):
        with pytest.raises(FileVersionCaptureError, match="Expected file"):
            FileVersion.capture(directory, digest=digest, strict=True)
        version = FileVersion.capture(directory, digest=digest)
        assert not version.available
        assert version.state(directory) is FileState.OVERWRITTEN
        assert not version.is_current(directory)


@pytest.mark.parametrize("bound", [False, True])
def test_strict_capture_retries_only_unbound_file_rewrite(tmp_path, monkeypatch, bound):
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

    expected = FileVersion.capture(path, digest=False) if bound else None
    monkeypatch.setattr(queries, "open_regular_file", rewrite_once)
    if bound:
        from kkrunner.files.versions import FileVersionCaptureError
        with pytest.raises(FileVersionCaptureError, match="File identity changed before capture"):
            FileVersion.capture(path, expected=expected)
        assert calls == [str(path)]
        return
    captured = FileVersion.capture(path, strict=True)
    assert calls == [str(path), str(path)]
    assert captured.digest == queries.file_digest(path)
    assert captured.is_current(path)


@pytest.mark.parametrize("operation, stage, error, expected", [
    ("state", "before", FileNotFoundError, FileState.MISSING),
    ("state", "digest", PermissionError, FileState.UNAVAILABLE),
    ("state", "after", FileNotFoundError, FileState.MISSING),
    ("strict", "before", PermissionError, FileState.UNAVAILABLE),
    ("strict_metadata", "before", FileNotFoundError, FileState.MISSING),
    ("strict", "digest", FileNotFoundError, FileState.MISSING),
    ("strict", "after", PermissionError, FileState.UNAVAILABLE),
    ("best_effort", "before", FileNotFoundError, FileState.MISSING),
    ("best_effort", "digest", PermissionError, FileState.UNAVAILABLE),
    ("best_effort", "after", FileNotFoundError, FileState.MISSING),
])
def test_file_identity_io_failure_is_not_retried(tmp_path, monkeypatch, operation, stage, error, expected):
    from dataclasses import replace
    from kkrunner.files import queries, versions

    path = tmp_path / "data"
    path.write_bytes(b"data")
    captured = FileVersion.capture(path, strict=True)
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
    elif operation in ("strict", "strict_metadata"):
        with pytest.raises(error) as raised:
            FileVersion.capture(path, digest=operation == "strict", strict=True)
        assert raised.value is failure
    else:
        observed = FileVersion.capture(path)
        assert observed.digest is None
        assert observed.fingerprint == (None if stage == "before" else captured.fingerprint)
    stages = ["before", "digest", "after"]
    assert events == stages[:stages.index(stage) + 1]


@pytest.mark.parametrize("digest, change", [
    *((digest, change) for digest in (False, True) for change in ("unchanged", "metadata", "content")),
    (True, "transfer"), (True, "new-receipt"),
])
def test_final_capture_verifies_published_version_and_retires_cache_baselines(tmp_path, monkeypatch, digest, change):
    from kkrunner.files import FileEntry, FileManifest, queries
    from kkrunner.files.availability import snapshot_result_files
    from kkrunner.files.versions import FileVersionCaptureError
    from unittest.mock import Mock

    path = tmp_path / "output.dat"
    path.write_bytes(b"published")
    version = None if change == "new-receipt" else FileVersion.capture(path, digest=digest)
    cache = FileEntry(tmp_path / "cache.dat", "/remote/cache.dat", availability_state="available")
    caches = (cache, FileEntry(remote_path="/remote/old-cache.dat"),
              FileEntry(tmp_path / "tree", "/remote/tree", kind="directory", availability_state="skipped"))
    baselines = tuple((entry.remote_path, FileFingerprint(1, 2, 0o100644 if entry.kind == "file" else 0o40755, 4, 5, 6))
                      for entry in caches)
    stream = FileEntry(path, availability_state="available", version=version)
    files = FileManifest(outputs=named_outputs(stdout=stream, stderr=stream, caches=caches,
        cache_baselines=baselines, concrete=True))
    if change == "content":
        path.write_bytes(b"rewritten")
    elif change == "metadata":
        info = path.stat()
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
    elif change == "transfer":
        files = files.with_outputs(files.outputs.publish_results({cache.local_path: {"availability": ("failed", "download failed")}}))
    current = FileFingerprint.from_stat(path.stat())
    opened = Mock(wraps=queries.open_regular_file)
    monkeypatch.setattr(queries, "open_regular_file", opened)
    sync = change == "metadata" and digest
    captured = snapshot_result_files(files, sync=sync, digest_regular_files=digest)
    if change == "content" or change == "metadata" and not digest:
        assert captured.outputs.stdout.version is None
        assert captured.outputs.stdout.availability_state == "failed"
        assert "File identity changed before capture" in captured.outputs.stdout.availability_message
        assert opened.call_count == int(digest)
    else:
        refreshed = captured.outputs.stdout.version
        assert refreshed is captured.outputs.stderr.version
        assert refreshed.fingerprint == current
        assert version is None or refreshed == version
        if change == "unchanged" and digest:
            assert refreshed is version
        assert opened.call_count == int(digest and change not in ("unchanged", "transfer"))
        assert captured.outputs.captured_at is not None
        assert captured.outputs.caches is files.outputs.caches and not captured.outputs.cache_baselines
        if change == "transfer":
            assert captured.outputs.first_failed_file.availability_message == "download failed"
        assert snapshot_result_files(captured, sync=False) is captured
        assert [(entry.local_path, entry.remote_path) for entry in captured.namespace_entries()] == [
            (entry.local_path, entry.remote_path) for entry in files.namespace_entries()]
    assert files.outputs.stdout.version is version and files.outputs.captured_at is None
    assert files.outputs.cache_baselines == baselines


def test_file_identity_normalizes_before_observing_symlink_parent(tmp_path, monkeypatch):
    from kkrunner.files import FileManifest

    (tmp_path / "other" / "child").mkdir(parents=True)
    (tmp_path / "alias").symlink_to(tmp_path / "other" / "child", target_is_directory=True)
    path = tmp_path / "value"
    path.write_text("lexical")
    (tmp_path / "other" / "value").write_text("different")
    monkeypatch.chdir(tmp_path)
    spelling = "alias/../value"
    version = FileVersion.capture(spelling, strict=True)
    files = FileManifest.from_declarations(directory=tmp_path, input_file=spelling, input_files=("alias",))
    assert version.digest == FileVersion.capture(path, strict=True).digest
    assert files.input.local_path == str(path)
    assert files.inputs[1].local_path == str(tmp_path / "alias")


@pytest.mark.parametrize("sync", [False, True])
def test_final_capture_synchronizes_materialized_directory_members(tmp_path, monkeypatch, sync):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.availability import snapshot_result_files
    from kkrunner.files import queries
    from unittest.mock import Mock

    tree = tmp_path / "tree"
    empty = tree / "empty"
    data = tree / "data"
    empty.mkdir(parents=True)
    data.mkdir()
    member = data / "result"
    member.write_text("result")
    second = data / "second"
    second.write_text("other result")
    entries = tuple(FileEntry(path, kind=kind, availability_state="available")
                    for path, kind in ((tree, "directory"), (empty, "directory"),
                                       (data, "directory"), (member, "file"), (second, "file")))
    files = FileManifest(outputs=OutputFiles(declarations=None,members=entries))
    synced = []
    names = {path.stat().st_ino: str(path) for path in (member, second)}
    monkeypatch.setattr(os, "fsync", lambda fd: synced.append(("file", names[os.fstat(fd).st_ino])))
    open_file = Mock(wraps=queries.open_regular_file)
    monkeypatch.setattr(queries, "open_regular_file", open_file)
    from kkrunner.support import durability
    monkeypatch.setattr(durability, "fsync_directory",
                        lambda path: synced.append(("directory", path)))

    captured = snapshot_result_files(files, sync=sync)
    assert [str(call.args[0]) for call in open_file.call_args_list] == list(map(str, (member, second)))
    assert captured.outputs.captured_at is not None
    if sync:
        assert synced == [("file", str(member)), ("file", str(second)), ("directory", str(data)),
                          ("directory", str(empty)), ("directory", str(tree)),
                          ("directory", str(tmp_path))]
        def fail(directory):
            raise OSError("directory sync failed")
        monkeypatch.setattr(durability, "fsync_directory", fail)
        with pytest.raises(OSError, match="directory sync failed"):
            snapshot_result_files(files, sync=True)
    else:
        assert not synced
        empty.rmdir()
        with pytest.raises(OSError):
            snapshot_result_files(files, sync=False)
        empty.mkdir()
        member.unlink()
        with pytest.raises(OSError):
            snapshot_result_files(files, sync=False)


def test_staging_keeps_original_input_versions_after_collection(tmp_path):
    from kkrunner import ExecutionSpec, FileSpec, RunState
    from kkrunner.execution import ExecutionStatus
    from kkrunner.client.file_session import prepare_submission
    from ._helpers import execution_configuration, mapped_file_session, attached_file_fixture, discover_and_collect, input_versions, input_version
    import sys

    source, tree, cache, out = (tmp_path / name for name in ("input", "tree", "cache", "out"))
    tree.mkdir()
    member = tree / "member"
    member.write_text("initial member")
    cache.write_text("old cache")
    with source.open("w+") as stream:
        stream.write("launch input")
        spec = ExecutionSpec.from_declarations((sys.executable,), directory=tmp_path,
            stdin=stream, input_files=(FileSpec(tree, kind="directory"),), output_file=out, cache_files=(cache,))
        _, staging = mapped_file_session(execution_configuration(), spec)
        _, before = prepare_submission(staging.record, spec=spec)
        assert source.read_text() == "launch input"
        assert input_version(before, source).is_current(source)
    assert input_version(before, member).is_current(member)
    source.write_text("different input")
    member.write_text("different member")
    cache.write_text("new cache")
    out.write_text("result")
    result = discover_and_collect(attached_file_fixture(staging.target, before),
        ExecutionStatus(RunState.FINISHED, return_code=0))
    assert input_versions(result) == input_versions(before)
    assert {entry.version for entry in result.versioned_entries(original_input=True)} == {
        entry.version for entry in result.inputs if entry.version is not None}
    assert result.outputs.stdout.version.is_current(out)
    assert all(entry.version.state(entry.local_path) is FileState.OVERWRITTEN
               for entry in result.inputs if entry.version is not None)
