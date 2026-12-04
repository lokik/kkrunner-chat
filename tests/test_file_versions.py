from __future__ import annotations
from dataclasses import replace
from tests._helpers import named_outputs

from kkrunner.files import OutputFiles
from kkrunner.files.fingerprints import FileFingerprint
import os

import pytest

from kkrunner.files.versions import FileState, FileVersion


@pytest.mark.parametrize("operation, stage, error, expected", [
    ("state", "before", FileNotFoundError, FileState.MISSING),
    ("state", "digest", PermissionError, FileState.UNAVAILABLE),
    ("state", "after", FileNotFoundError, FileState.MISSING),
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
    stat_file = os.stat
    failure = error("test failure")
    events = []

    def intercept(name, operation):
        def invoke(*args, **kwargs):
            events.append(name)
            if stage == name:
                raise failure
            return operation(*args, **kwargs)
        return invoke

    after = intercept("after", stat_file)

    def inspect(source, *args, **kwargs):
        return (after if "digest" in events and source in (path, str(path)) else stat_file)(
            source, *args, **kwargs)

    monkeypatch.setattr(versions, "file_fingerprint", intercept("before", versions.file_fingerprint))
    monkeypatch.setattr(queries, "open_regular_file", intercept("digest", queries.open_regular_file))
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
    *(pytest.param(True, change, marks=pytest.mark.skipif(os.name != "posix",
        reason="POSIX file synchronization")) for change in ("before", "during", "fifo")),
])
def test_final_capture_verifies_published_version(tmp_path, monkeypatch, digest, change):
    from kkrunner.files import FileEntry, FileManifest, queries
    from ._helpers import collect_fixture, file_fixture
    from kkrunner.targets import LocalTarget
    from unittest.mock import Mock

    path = tmp_path / "output.dat"
    path.write_bytes(b"published")
    version = None if change == "new-receipt" else FileVersion.capture(path, digest=digest)
    if change == "unchanged" and not digest:
        content = FileVersion.capture(path)
        assert version.digest is None and not version.available
        assert version.fingerprint == content.fingerprint
        assert len({version, content, FileVersion.capture(path, digest=False)}) == 2
        assert FileVersion.capture(path, expected=version, digest=False, strict=True) == version
        assert not FileVersion.capture(path, expected=version).matches(version)
        assert version.matches(content) and not content.matches(version)
        assert not FileVersion(None).matches(FileVersion(None))
    (tmp_path / "cache.dat").write_bytes(b"cache")
    cache = FileEntry(tmp_path / "cache.dat", "/remote/cache.dat", availability_state="available")
    caches = (cache, FileEntry(remote_path="/remote/old-cache.dat"),
              FileEntry(tmp_path / "tree", "/remote/tree", kind="directory", availability_state="skipped"))
    stream = FileEntry(path, availability_state="available", version=version)
    files = FileManifest(outputs=named_outputs(stdout=stream, stderr=stream, caches=caches,
        concrete=True))
    if change == "content":
        path.write_bytes(b"rewritten")
    elif change == "metadata":
        info = path.stat()
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
    elif change == "transfer":
        files = files.with_outputs(files.outputs.publish_results(
            lambda entry: entry.with_availability("failed", "download failed") if entry is cache else entry))
    current = FileFingerprint.from_stat(path.stat())
    open_file = queries.open_regular_file
    opened = Mock(wraps=open_file)
    monkeypatch.setattr(queries, "open_regular_file", opened)
    sync = change == "metadata" and digest
    if change in ("before", "during", "fifo"):
        replacement = tmp_path / "replacement"
        if change == "fifo":
            if not hasattr(os, "mkfifo"):
                pytest.skip("FIFO unavailable")
            os.mkfifo(replacement)
        else:
            replacement.write_bytes(b"published")
        real_fsync, synced = os.fsync, []

        def replace_before_open(path, **kwargs):
            if change in ("before", "fifo"):
                replacement.replace(path)
            return open_file(path, **kwargs)

        def replace_during_sync(fd):
            synced.append(fd)
            real_fsync(fd)
            if change == "during":
                replacement.replace(path)

        opened.side_effect = replace_before_open
        monkeypatch.setattr(os, "fsync", replace_during_sync)
        with pytest.raises((OSError, ValueError), match="changed|regular file"):
            collect_fixture(file_fixture(LocalTarget(), files), sync=True)
        assert len(synced) == int(change == "during")
    elif change == "transfer" or change == "content" or change == "metadata" and not digest:
        session = file_fixture(LocalTarget(), files)
        with pytest.raises(OSError, match="download failed" if change == "transfer" else "File identity changed before capture"):
            collect_fixture(session, sync=False, digest_regular_files=digest)
        assert session.files.outputs.captured_at is not None
        assert session.files.outputs.stdout.version == version
        assert session.files.outputs.stdout.version.fingerprint == version.fingerprint
        assert session.files.outputs.stdout.availability_state == ("available" if change == "transfer" else "failed")
        assert opened.call_count == int(change != "transfer" and digest)
    else:
        captured = collect_fixture(file_fixture(LocalTarget(), files), sync=sync, digest_regular_files=digest)
        refreshed = captured.outputs.stdout.version
        assert refreshed is captured.outputs.stderr.version
        assert refreshed.fingerprint == current
        assert version is None or refreshed == version
        assert opened.call_count == int(digest and change != "unchanged")
        assert captured.outputs.captured_at is not None
        assert {(entry.local_path, entry.remote_path, entry.availability_state) for entry in captured.outputs.caches} == {
            (entry.local_path, entry.remote_path, entry.availability_state) for entry in files.outputs.caches}
        assert {(entry.local_path, entry.remote_path) for entry in captured.namespace_entries()} == {
            (entry.local_path, entry.remote_path) for entry in files.namespace_entries()}
    assert files.outputs.stdout.version is version and files.outputs.captured_at is None

    if change == "metadata" and digest:
        assert refreshed.fingerprint != version.fingerprint and refreshed == version
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"published")
        replacement.replace(path)
        assert version.state(path) is FileState.CURRENT
        prior = path.stat()
        path.write_bytes(b"rewritten")
        os.utime(path, ns=(prior.st_atime_ns, prior.st_mtime_ns))
        from kkrunner.files.versions import FileVersionCaptureError
        with pytest.raises(FileVersionCaptureError, match="File identity changed"):
            FileVersion.capture(path, expected=version)
        assert replace(version, fingerprint=None).state(path) is FileState.OVERWRITTEN
        path.unlink()
        assert version.state(path) is FileState.MISSING


@pytest.mark.parametrize("sync", [False, True])
def test_final_capture_synchronizes_materialized_directory_members(tmp_path, monkeypatch, sync):
    from kkrunner.files import FileEntry, FileManifest
    from ._helpers import collect_fixture, file_fixture
    from kkrunner.targets import LocalTarget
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
    if not sync:
        from kkrunner.files.versions import FileVersionCaptureError

        version = FileVersion.capture(member)
        for fields in ({"local_path": tree, "kind": "directory"}, {"remote_path": "/remote/input"}):
            with pytest.raises(ValueError, match="concrete local file"):
                FileEntry(version=version, **fields)
        with monkeypatch.context() as patch:
            patch.setattr(queries, "open_regular_file", lambda *a, **k: pytest.fail("Directory content is not a file version"))
            for digest in (False, True):
                with pytest.raises(FileVersionCaptureError, match="Expected file"):
                    FileVersion.capture(tree, digest=digest, strict=True)
                observed = FileVersion.capture(tree, digest=digest)
                assert not observed.available and observed.state(tree) is FileState.OVERWRITTEN
    synced = []
    names = {path.stat().st_ino: str(path) for path in (member, second)}
    monkeypatch.setattr(os, "fsync", lambda fd: synced.append(("file", names[os.fstat(fd).st_ino])))
    open_file = Mock(wraps=queries.open_regular_file)
    monkeypatch.setattr(queries, "open_regular_file", open_file)
    from kkrunner.support import durability
    monkeypatch.setattr(durability, "fsync_directory",
                        lambda path: synced.append(("directory", path)))

    captured = collect_fixture(file_fixture(LocalTarget(), files), sync=sync)
    assert [str(call.args[0]) for call in open_file.call_args_list] == list(map(str, (member, second)))
    assert captured.outputs.captured_at is not None
    if sync:
        assert synced == [("file", str(member)), ("file", str(second)), ("directory", str(data)),
                          ("directory", str(empty)), ("directory", str(tree)),
                          ("directory", str(tmp_path))]
        def fail(directory):
            if directory == str(data):
                raise OSError("directory sync failed")
        monkeypatch.setattr(durability, "fsync_directory", fail)
        session = file_fixture(LocalTarget(), files)
        with pytest.raises(OSError, match="directory sync failed"):
            collect_fixture(session, sync=True)
        assert [entry.availability_state for entry in session.files.outputs.members] == [
            "available", "available", "failed", "failed", "failed"]
        assert set(session.files.outputs.versions_by_path()) == {str(member), str(second)}

        def interrupt(directory):
            raise KeyboardInterrupt("barrier interrupted")
        monkeypatch.setattr(durability, "fsync_directory", interrupt)
        session = file_fixture(LocalTarget(), files)
        with pytest.raises(KeyboardInterrupt):
            collect_fixture(session, sync=True)
        assert session.files.outputs.captured_at is None
        assert not session.files.outputs.pending_downloads  # The first capture was not committed.
        monkeypatch.setattr(durability, "fsync_directory", lambda _: None)
        resumed = collect_fixture(session, sync=True)
        assert resumed.outputs.captured_at is not None
        assert all(entry.availability_state == "available" for entry in resumed.outputs.members)
    else:
        assert not synced
        empty.rmdir()
        with pytest.raises(OSError):
            collect_fixture(file_fixture(LocalTarget(), files), sync=False)
        empty.mkdir()
        blocked = files.with_outputs(replace(files.outputs, members=(
            *entries[:2], entries[2].with_availability("failed", "directory unavailable"), *entries[3:])))
        open_file.reset_mock()
        session = file_fixture(LocalTarget(), blocked)
        with pytest.raises(OSError, match="directory unavailable"):
            collect_fixture(session, sync=False)
        assert not open_file.called
        assert [entry.availability_state for entry in session.files.outputs.members] == [
            "available", "available", "failed", "failed", "failed"]
        member.unlink()
        with pytest.raises(OSError):
            collect_fixture(file_fixture(LocalTarget(), files), sync=False)
