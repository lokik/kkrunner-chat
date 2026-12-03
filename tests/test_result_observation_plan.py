"""The concrete result observation is selected once, independently of discovery."""

from pathlib import Path
from tests._helpers import paired_directories, ordinary_outputs
import pytest
from unittest.mock import Mock

from .transfer_helpers import LoopbackFileTransfer
import kkrunner.client.file_session as file_session_module
from kkrunner.files import transport
from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping, FileSyncPolicy, OutputFiles
from kkrunner.files.transport import query_target_files
from kkrunner.targets import LocalTarget


@pytest.mark.parametrize("policy", list(FileSyncPolicy))
def test_regular_result_observation_respects_role_and_policy(tmp_path, policy, monkeypatch):
    from kkrunner.files.versions import FileVersion

    local, remote = paired_directories(tmp_path)
    def members(role):
        names = {name: f"{role}-{name}" for name in ("present", "dir", "done", "skipped", "absent")}
        (local / names["present"]).write_text("same")
        (remote / names["present"]).write_text("same")
        (remote / names["absent"]).write_text("data")
        (remote / names["dir"]).mkdir()
        (local / names["done"]).write_text("published")
        return tuple(FileEntry(local / names[name], remote / names[name], **options) for name, options in (
            ("present", {}), ("dir", {"kind": "directory"}), ("done", {"availability_state": "available",
                "version": FileVersion.capture(local / names["done"]) if role == "output" else None}),
            ("skipped", {"availability_state": "skipped"}), ("absent", {}),
        ))
    files = FileManifest(mapping=FileMapping(local, remote), output_sync=policy,
        outputs=OutputFiles(declarations=members("output"), caches=members("cache")))
    (local / "output-dir").mkdir()
    from kkrunner.client import file_access
    ensure = Mock(wraps=file_access.ensure_directories)
    monkeypatch.setattr(file_access, "ensure_directories", ensure)
    result, error = file_session_module.collect_results(LoopbackFileTransfer(), files, sync=False)
    assert error is None
    if policy == FileSyncPolicy.NEVER:
        ensure.assert_not_called()
    else:
        ensure.assert_called_once()
        expected = {str(local / "cache-dir")}
        if policy == FileSyncPolicy.ALWAYS:
            expected.add(str(local / "output-dir"))
        assert set(ensure.call_args.args[0]) == expected
    absent = "skipped" if policy == FileSyncPolicy.NEVER else "available"
    for role, selected in (("output", ordinary_outputs(result.outputs)), ("cache", result.outputs.caches)):
        existing = "skipped" if role == "cache" and policy == FileSyncPolicy.MISSING else "available"
        directory = "available" if role == "output" else absent
        assert [entry.availability_state for entry in selected] == [existing, directory, "available", "skipped", absent]
        assert (local / f"{role}-done").read_text() == "published"
        assert not (local / f"{role}-skipped").exists()
        assert (local / f"{role}-absent").exists() == (policy != FileSyncPolicy.NEVER)
        assert (local / f"{role}-dir").is_dir() == (directory == "available")


@pytest.mark.parametrize("request_digests, shared_source, disappear, during_digest", [
    (False, False, False, False), (True, True, False, False), (False, True, True, False),
    (True, False, False, True), (True, False, True, True),
])
def test_changed_inputs_do_not_reopen_comparison(tmp_path, monkeypatch, request_digests, shared_source, disappear, during_digest):
    from pathlib import Path
    from contextlib import nullcontext
    from kkrunner.files.versions import FileVersion

    local, remote = paired_directories(tmp_path)
    entries = {}
    for name in (("one",) if during_digest else ("one", "two")):
        source, target = local / ("shared" if shared_source else name), remote / name
        source.write_text("same" if during_digest else "different size")
        target.write_text("same")
        entries[str(target)] = FileEntry(source, target)
    from kkrunner.files import queries, versions
    sources = set(entry.local_path for entry in entries.values())
    observed, uploads, reads = [], [], []
    observation, put_files, contents = queries.file_observation, transport.put_files, versions.observe_file_contents

    def change(path):
        if disappear:
            Path(path).unlink()
        else:
            Path(path).write_text("different" if during_digest else "same")

    def observe(path, fingerprint, **kwargs):
        observed.append(path)
        return observation(path, fingerprint, **kwargs)

    class Target(LoopbackFileTransfer):
        def call(self, operation, *args, **kwargs):
            result = super().call(operation, *args, **kwargs)
            if operation.function is queries.discover_members and not during_digest:
                for path in sources:
                    change(path)
            return result

    def digest(path, before, **kwargs):
        reads.append(str(path))
        if during_digest:
            change(path)
        return contents(path, before, **kwargs)

    def upload(target, pairs, **kwargs):
        pairs = list(pairs)
        uploads.extend(pairs)
        return put_files(target, pairs, **kwargs)

    monkeypatch.setattr(queries, "file_observation", observe)
    monkeypatch.setattr(transport, "put_files", upload)
    monkeypatch.setattr(versions, "observe_file_contents", digest)
    files = FileManifest(mapping=FileMapping(local, remote), input_declarations=tuple(entries.values()))
    target = Target()
    retained = during_digest and disappear
    with nullcontext() if retained else pytest.raises(OSError):
        captured, transfers = file_session_module.collect_files(target, files, phase="input", sync=False,
                                                                digest_regular_files=request_digests)
        captured, error = file_session_module.transfer_files(target, captured, uploads=transfers, sync=False)
        if error is not None:
            raise error
    assert len(observed) == len(set(observed))
    assert set(observed) == sources | set(entries)
    assert len(reads) <= len(sources)
    assert all(Path(path).read_text() == "same" for path in entries)
    if retained:
        monkeypatch.setattr(versions, "observe_file_contents", contents)
        assert not uploads
        assert all(entry.version == FileVersion.capture(entry.remote_path) for entry in captured.inputs)
    elif request_digests:
        assert not uploads
    else:
        assert all(identity.fingerprint is not None and identity.digest is None for _, _, identity in uploads)


@pytest.mark.parametrize("policy, missing", [
    (FileSyncPolicy.MISSING, False), (FileSyncPolicy.MISSING, True),
    (FileSyncPolicy.ALWAYS, False), (FileSyncPolicy.CHANGED, False),
])
def test_remote_input_capture_uses_each_target_receipt(tmp_path, monkeypatch, policy, missing):
    from kkrunner.files.versions import FileVersion

    local, remote = paired_directories(tmp_path)
    source = local / "source"
    source.write_text("shared")
    first, second, cache, empty, absent, directory = (
        str(remote / name) for name in ("first", "second", "cache", "empty", "absent", "directory"))
    for name in (() if missing else ("first", "second")):
        (remote / name).write_text(name)
    (remote / "empty").touch()
    (remote / "directory").mkdir()
    (local / "cache").write_text("cache")
    (remote / "cache").write_text("cache")
    files = FileManifest(input_declarations=(FileEntry(source, first), FileEntry(source, second),
        *(FileEntry(local / name, path, optional=True)
          for name, path in (("empty", empty), ("absent", absent), ("directory", directory)))),
        outputs=OutputFiles(caches=(FileEntry(local / "cache", cache),)),
        mapping=FileMapping(local, remote), input_sync=policy)
    from kkrunner.files import queries, versions
    capture = Mock(wraps=versions.observe_file_contents)
    observe = Mock(wraps=queries.file_observation)
    monkeypatch.setattr(versions, "observe_file_contents", capture)
    monkeypatch.setattr(queries, "file_observation", observe)
    target = LoopbackFileTransfer()
    captured, transfers = file_session_module.collect_files(target, files, phase="input", sync=False)
    assert all(member.version is not None for member in captured.input_members)
    assert all(path in {entry.remote_path for entry in captured.input_members} for path in transfers)
    captured, error = file_session_module.transfer_files(target, captured, uploads=transfers, sync=False)
    assert error is None
    assert sum(str(c.args[0]) == str(source) for c in capture.call_args_list) == int(missing or policy != FileSyncPolicy.MISSING)
    inspected = [c.args[0] for c in observe.call_args_list]
    assert len(inspected) == len(set(inspected))
    assert [entry.remote_path for entry in captured.inputs] == [first, second, empty]
    assert [entry.version.digest for entry in captured.inputs] == [
        item.digest for item in query_target_files(LocalTarget(), [first, second, empty], digest=True).values()]
    assert [(remote / name).read_text() for name in ("first", "second")] == (
        ["shared", "shared"] if missing or policy != FileSyncPolicy.MISSING else ["first", "second"])
    for entry in captured.input_members:
        assert entry.version.fingerprint == FileVersion.capture(entry.remote_path, digest=False).fingerprint
        assert entry.cache_only == (entry.remote_path == cache)
    assert not any((local / name).exists() for name in ("empty", "absent", "directory"))

@pytest.mark.parametrize("case", [
    "separate", "aliases", "retained", "published", "unbound", "conflict", "role-conflict", "role-alias",
    "rewrite-always", "rewrite-missing", "late-missing", "skip-missing", "barrier", "shared-source", "source-changed", "cache-changed",
])
def test_collection_observes_one_source_and_publishes_all_destinations(tmp_path, monkeypatch, case):
    from pathlib import Path
    from kkrunner.files.versions import FileVersion

    local, remote = tmp_path / "local", tmp_path / "remote"
    (local / "actual").mkdir(parents=True)
    remote.mkdir()
    second_dir = local / "alias"
    if case in ("separate", "shared-source"):
        second_dir.mkdir()
    else:
        second_dir.symlink_to(local / "actual", target_is_directory=True)
    source = remote / "file[1]"
    source.write_text("result")
    first = local / "actual" / source.name
    second = second_dir / source.name
    rewrite = case.startswith("rewrite-")
    if rewrite or case in ("retained", "published", "conflict", "role-conflict", "role-alias"):
        first.write_text("result")
        inode = first.stat().st_ino
    if case in ("unbound", "skip-missing"):
        first.write_text("unrelated local contents")
    previous = FileVersion.capture(first, strict=True) if case == "published" else None
    other_source = source
    if case in ("conflict", "role-conflict"):
        other_source = remote / "other"
        other_source.write_text("result")
    entries = (FileEntry(first, source, version=previous, optional=case == "separate",
                         availability_state="available" if previous or case == "unbound" else "pending"),
               FileEntry(second, other_source, optional=case == "separate"))
    mixed_roles = case.startswith("role-")
    cache = mixed_roles or case == "shared-source"
    cache_only = case == "cache-changed"
    files = FileManifest(
        outputs=OutputFiles(declarations=() if cache_only else entries[:1] if cache else entries,
                            caches=entries if cache_only else entries[1:] if cache else ()), mapping=FileMapping(local, remote),
        output_sync=(FileSyncPolicy.MISSING if case.endswith("-missing") else
                     FileSyncPolicy.CHANGED if case in ("retained", "conflict") else FileSyncPolicy.ALWAYS),
    )
    from kkrunner.files import queries
    original = queries.file_observation
    calls = []
    frozen = False

    def observe(path, fingerprint, **kwargs):
        assert not frozen, "No observation after selection"
        calls.append(path)
        return original(path, fingerprint, **kwargs)

    downloads, plan, sources = [], {}, {}
    original_download = transport.get_files

    def download(target, pairs, **kwargs):
        pairs = list(pairs)
        downloads.extend(destination for _, destination, _ in pairs)
        assert frozen
        for source, destination, identity in pairs:
            names = plan[destination]
            expected = sources[names[0]]
            assert source == expected.remote_path and identity == expected.version
        receipts = original_download(target, pairs, **kwargs)
        if case == "rewrite-always":
            first.write_text("another producer")
        return receipts

    compared = []
    from kkrunner.files import versions
    original_hash = versions.observe_file_contents

    def compare(path, *args, **kwargs):
        assert not frozen, "No recapture after selection"
        compared.append(str(path))
        return original_hash(path, *args, **kwargs)

    capture = FileVersion.capture

    def capture_once(*args, **kwargs):
        assert not frozen, "No identity capture after the checkpoint"
        version = capture(*args, **kwargs)
        if case == "rewrite-missing" and str(args[0]) == str(first):
            first.write_text("another producer")
        return version

    monkeypatch.setattr(FileVersion, "capture", capture_once)
    monkeypatch.setattr(versions, "observe_file_contents", compare)
    monkeypatch.setattr(queries, "file_observation", observe)
    monkeypatch.setattr(transport, "query_target_files", lambda *a, **k: pytest.fail("No separate result query"))
    monkeypatch.setattr(transport, "get_files", download)
    def checkpoint(selected):
        from dataclasses import asdict
        import json

        nonlocal frozen
        frozen = True
        selected = FileManifest.from_dict(json.loads(json.dumps(asdict(selected))))
        plan.update(selected.outputs.pending_downloads)
        sources.update((entry.local_path, entry) for _, entries in selected.outputs.result_groups()
                       for entry in entries)
        if case.endswith("-missing"):
            first.write_text("another producer")
        elif case in ("source-changed", "cache-changed"):
            source.write_text("not the captured version")
        return selected

    if case == "barrier":
        from kkrunner.support import durability

        real_sync = durability.fsync_directory

        def fail_sync(path):
            if Path(path) == first.parent:
                raise OSError("directory barrier failed")
            real_sync(path)

        monkeypatch.setattr(durability, "fsync_directory", fail_sync)
    target = LoopbackFileTransfer()
    collected, error = file_session_module.collect_results(
        target, files, sync=case == "barrier", checkpoint=checkpoint,
    )
    if case == "barrier":
        assert isinstance(error, OSError) and str(error) == "directory barrier failed"
        captured_at = collected.outputs.captured_at
        assert captured_at is not None and not collected.outputs.settled and collected.outputs.pending_downloads
        assert all(entry.availability_state == "available" for entry in collected.outputs.entries)
        source.unlink()
        monkeypatch.setattr(durability, "fsync_directory", real_sync)
        collected, error = file_session_module.collect_results(target, collected, sync=True)
        assert collected.outputs.settled and collected.outputs.captured_at == captured_at
    monkeypatch.setattr(FileVersion, "capture", capture)
    monkeypatch.setattr(versions, "observe_file_contents", original_hash)
    if case in ("source-changed", "cache-changed"):
        assert error is None and collected.outputs.captured_at is not None
        assert collected.outputs.settled == cache_only
        assert all(entry.availability_state == "failed" for entry in (*collected.outputs.entries, *collected.outputs.caches))
        assert not first.exists()
        return
    if case in ("late-missing", "skip-missing"):
        late = case == "late-missing"
        assert error is None and bool(collected.outputs.pending_downloads) == late
        assert downloads == ([str(first)] if late else [])
        assert first.read_text() == ("another producer" if late else "unrelated local contents")
        assert all((entry.version is not None) == late and entry.availability_state == ("failed" if late else "skipped")
                   for entry in collected.outputs.entries)
        return
    if rewrite:
        assert error is None and collected.outputs.captured_at is not None
        assert all(not entry.version.is_current(entry.local_path) for entry in collected.outputs.entries)
        return
    if case == "conflict" or mixed_roles:
        assert isinstance(error, ValueError)
        assert ("Conflicting result roles" if mixed_roles else "Different result sources") in str(error)
        assert not downloads
        assert first.stat().st_ino == inode
        return
    assert error is None
    assert [path for path in calls if Path(path).is_relative_to(remote)] == [str(source)]
    assert len(calls) == len(set(calls))
    for entry in ordinary_outputs(collected.outputs):
        assert entry.availability_state == "available"
        assert entry.version.is_current(entry.local_path)
        assert Path(entry.local_path).read_text() == "result"
    if case in ("retained", "published"):
        assert not downloads
        assert first.stat().st_ino == inode
        assert compared == ([str(first)] if case == "retained" else [])
    else:
        assert downloads == ([str(first), str(second)] if case in ("separate", "shared-source") else [str(first)])
    if case == "shared-source":
        cache, = collected.outputs.caches
        assert cache.availability_state == "available" and cache.version.is_current(second)
        assert second.read_text() == "result"
