"""The concrete result observation is selected once, independently of discovery."""

from pathlib import Path
from tests._helpers import paired_directories, ordinary_outputs
import pytest
from unittest.mock import Mock

from .transfer_helpers import LoopbackFileTransfer
import kkrunner.client.file_session as file_session_module
from kkrunner.files import transport
from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping, FileSyncPolicy, OutputFiles


@pytest.mark.parametrize("policy, mutate", [
    *((policy, None) for policy in FileSyncPolicy),
    (FileSyncPolicy.CHANGED, "source"), (FileSyncPolicy.ALWAYS, "source"),
    (FileSyncPolicy.MISSING, "late-destination"),
])
def test_input_discovery_and_destination_synchronization_are_independent(tmp_path, monkeypatch, policy, mutate):
    from kkrunner.files import queries
    from kkrunner.files.versions import FileVersion

    local, remote = paired_directories(tmp_path)
    source = local / "shared"
    source.write_text("same")
    (remote / "one").write_text("same")
    if mutate != "late-destination":
        (remote / "two").write_text("diff")
    entries = tuple(FileEntry(source, remote / name) for name in ("one", "two", "three"))
    files = FileManifest(mapping=FileMapping(local, remote), input_declarations=entries, input_sync=policy)
    remote_queries, copied = [], []
    upload = transport.put_files

    class Target(LoopbackFileTransfer):
        def call(self, operation, *args, **kwargs):
            if operation.function is queries.discover_manifest:
                remote_queries.append(tuple(args[0]))
                if mutate == "source":
                    source.write_text("changed after discovery")
                reply = super().call(operation, *args, **kwargs)
                if mutate == "late-destination":
                    (remote / "two").write_text("another producer")
                return reply
            return super().call(operation, *args, **kwargs)

    def transfer(target, pairs, **kwargs):
        pairs = tuple(pairs)
        copied.extend(pairs)
        return upload(target, pairs, **kwargs)

    monkeypatch.setattr(transport, "put_files", transfer)
    target = Target()
    if mutate:
        with pytest.raises(OSError):
            file_session_module.collect_files(target, files, phase="input", sync=False)
        if mutate == "late-destination":
            assert (remote / "two").read_text() == "another producer"
        return
    captured = file_session_module.collect_files(target, files, phase="input", sync=False)
    expected = {"one", "two", "three"} if policy == FileSyncPolicy.ALWAYS else (
        {"two", "three"} if policy == FileSyncPolicy.CHANGED else {"three"} if policy == FileSyncPolicy.MISSING else set())
    assert {Path(path).name for _, path, _ in copied} == expected
    assert len(remote_queries) == 1
    assert {Path(entry.remote_path).name for entry in captured.inputs} == expected | {"one", "two"}
    assert all(entry.version == FileVersion.capture(entry.remote_path) for entry in captured.inputs)


@pytest.mark.parametrize("case", [
    "separate", "aliases", "retained", "published", "published-changed", "unbound", "conflict", "role-conflict", "role-alias",
    "rewrite-always", "rewrite-missing", "late-missing", "skip-missing", "barrier", "shared-source", "source-changed", "cache-changed",
    "source-disappeared", "cache-disappeared",
    *((side, conflict) for side in ("local", "remote") for conflict in ("kind", "role")),
    ("remote", "source"),
])
def test_collection_observes_one_source_and_publishes_all_destinations(tmp_path, monkeypatch, case):
    from pathlib import Path
    from kkrunner.files.versions import FileVersion

    local, remote = tmp_path / "local", tmp_path / "remote"
    (local / "actual").mkdir(parents=True)
    remote.mkdir()
    if isinstance(case, tuple):
        from kkrunner.targets import LocalTarget
        from dataclasses import replace
        side, conflict = case
        remote_only = side == "remote"
        root = remote if remote_only else local
        (root / "actual").mkdir(exist_ok=True)
        (root / "actual/member").write_text("result")
        def member(name, **kwargs):
            return FileEntry(local / name, remote / name if remote_only else None, **kwargs)
        literal = member("actual/member", kind="directory" if conflict == "kind" else "file")
        if conflict == "source":
            literal = replace(literal, remote_path=str(remote / "other"), optional=True)
        declaration = member("actual/*", kind="pattern") if conflict == "source" or not remote_only and conflict == "role" else member("actual", kind="tree")
        mixed = conflict == "role"
        outputs = OutputFiles(declarations=(literal,) if mixed else (literal, declaration), caches=(declaration,) if mixed else ())
        files = FileManifest(outputs=outputs, mapping=FileMapping(local, remote) if remote_only else None)
        with pytest.raises(ValueError, match="Conflicting result roles" if mixed else "Conflicting concrete member identity"):
            file_session_module.collect_files(LoopbackFileTransfer() if remote_only else LocalTarget(), files, sync=False)
        assert files.outputs is outputs and not outputs.members
        return
    second_dir = local / "alias"
    disappears = case.endswith("-disappeared")
    if case in ("separate", "shared-source", "published-changed") or disappears:
        second_dir.mkdir()
    else:
        second_dir.symlink_to(local / "actual", target_is_directory=True)
    source = remote / "file[1]"
    source.write_text("result")
    first = local / "actual" / source.name
    second = second_dir / source.name
    rewrite = case.startswith("rewrite-")
    if rewrite or case in ("retained", "published", "published-changed", "conflict", "role-conflict", "role-alias"):
        first.write_text("result")
        inode = first.stat().st_ino
    if case in ("unbound", "skip-missing"):
        first.write_text("unrelated local contents")
    previous = FileVersion.capture(first, strict=True) if case.startswith("published") else None
    if case == "published-changed":
        first.write_text("another producer")
    other_source = source
    if case in ("conflict", "role-conflict") or disappears:
        other_source = remote / "other"
        other_source.write_text("result")
    entries = (FileEntry(first, source, version=previous, optional=case == "separate",
                         availability_state="available" if previous or case == "unbound" else "pending"),
               FileEntry(second, other_source, optional=case == "separate"))
    mixed_roles = case.startswith("role-")
    cache = mixed_roles or case == "shared-source"
    cache_only = case.startswith("cache-")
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
    monkeypatch.setattr(queries, "observe_file_contents", compare)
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
        elif disappears:
            source.unlink()
            (remote / "late-file").write_text("not selected")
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
    monkeypatch.setattr(queries, "observe_file_contents", original_hash)
    if disappears:
        assert error is None and collected.outputs.captured_at is not None
        failed, delivered = collected.outputs.caches if cache_only else collected.outputs.entries
        assert failed.availability_state == "failed" and "not retrieved" in failed.availability_message
        assert delivered.availability_state == "available" and delivered.version.is_current(second)
        assert collected.outputs.settled == cache_only
        assert collected.outputs.pending_downloads == (() if cache_only else ((str(first), (str(first),)),))
        assert not first.exists() and not (local / "late-file").exists()
        return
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
    if case == "rewrite-missing":
        assert error is None and not downloads
        assert all(Path(path).is_relative_to(remote) for path in compared)
        assert first.read_text() == "result"
        assert all(entry.version is None and entry.availability_state == "skipped" for entry in collected.outputs.entries)
        return
    if rewrite or case == "published-changed":
        assert error is None and collected.outputs.captured_at is not None
        if case == "published-changed":
            assert collected.outputs.entries[0].version == previous
            assert not previous.is_current(first)
            assert second.read_text() == "result" and downloads == [str(second)]
        else:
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
        assert [path for path in compared if Path(path).is_relative_to(local)] == (
            [str(first)] if case == "retained" else [])
    else:
        assert downloads == ([str(first), str(second)] if case in ("separate", "shared-source") else [str(first)])
    if case == "shared-source":
        cache, = collected.outputs.caches
        assert cache.availability_state == "available" and cache.version.is_current(second)
        assert second.read_text() == "result"
