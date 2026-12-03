"""The concrete result observation is selected once, independently of discovery."""

from tests._helpers import paired_directories, ordinary_outputs
import pytest
from unittest.mock import Mock, call

from .transfer_helpers import LoopbackFileTransfer
import kkrunner.client.file_session as file_session_module
from kkrunner.files import transport
from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping, FileSyncPolicy, OutputFiles
from kkrunner.files.transport import query_target_files
from kkrunner.targets import LocalTarget


@pytest.mark.parametrize("policy", list(FileSyncPolicy))
def test_regular_result_observation_respects_role_and_policy(tmp_path, policy):
    local, remote = paired_directories(tmp_path)
    def members(role):
        names = {name: f"{role}-{name}" for name in ("present", "dir", "done", "skipped", "absent")}
        (local / names["present"]).write_text("same")
        (remote / names["present"]).write_text("same")
        (remote / names["absent"]).write_text("data")
        (remote / f"{role}-later").write_text("not selected")
        (remote / names["dir"]).mkdir()
        (local / names["done"]).write_text("another producer" if role == "cache" else "published")
        return tuple(FileEntry(local / names[name], remote / names[name], **options) for name, options in (
            ("present", {}), ("dir", {"kind": "directory"}), ("done", {"availability_state": "available"}),
            ("skipped", {"availability_state": "skipped"}),
            ("absent", {"availability_state": "failed", "availability_message": "earlier transfer failed"}),
        ))
    files = FileManifest(mapping=FileMapping(local, remote), output_sync=policy,
        outputs=OutputFiles(declarations=None, members=members("output"), caches=members("cache")))
    files = files.with_outputs(files.outputs.publish_results(retry_failed=True))
    result, error = file_session_module.collect_results(LoopbackFileTransfer(), files, sync=False)
    assert error is None
    absent = "skipped" if policy == FileSyncPolicy.NEVER else "available"
    for role, selected in (("output", ordinary_outputs(result.outputs)), ("cache", result.outputs.caches)):
        existing = "skipped" if role == "cache" and policy == FileSyncPolicy.MISSING else "available"
        assert [entry.availability_state for entry in selected] == [existing, absent, "available", "skipped", absent]
        assert (local / f"{role}-done").read_text() == ("another producer" if role == "cache" else "published")
        assert not (local / f"{role}-skipped").exists()
        assert (local / f"{role}-absent").exists() == (policy != FileSyncPolicy.NEVER)
        assert (local / f"{role}-dir").is_dir() == (policy != FileSyncPolicy.NEVER)
        assert not (local / f"{role}-later").exists()


@pytest.mark.parametrize("request_digests, shared_source, disappear, during_digest", [
    (False, False, False, False), (True, True, False, False), (False, True, True, False),
    (True, False, False, True), (True, False, True, True),
    (False, False, False, "late_destination"),
])
def test_changed_inputs_do_not_reopen_comparison(tmp_path, monkeypatch, request_digests, shared_source, disappear, during_digest):
    from kkrunner.files.queries import file_digest
    from pathlib import Path
    from contextlib import nullcontext

    local, remote = paired_directories(tmp_path)
    late_destination = during_digest == "late_destination"
    entries = {}
    for name in (("one",) if during_digest else ("one", "two")):
        source, target = local / ("shared" if shared_source else name), remote / name
        source.write_text("same" if during_digest else "different size")
        if not late_destination:
            target.write_text("same")
        entries[str(target)] = FileEntry(source, target)
    calls, uploads, reads = [], [], []
    sources = dict.fromkeys(entry.local_path for entry in entries.values())
    observe_local = Mock(wraps=file_session_module._local_stat)
    put_files, contents = transport.put_files, file_session_module.observe_file_contents

    def change(path):
        if disappear:
            Path(path).unlink()
        else:
            Path(path).write_text("different" if during_digest else "same")

    def observe(target, paths, *, digest=False):
        calls.append((list(paths), digest))
        result = query_target_files(LocalTarget(), paths, digest=digest)
        if late_destination:
            (remote / "one").write_text("another producer")
        elif not during_digest:
            for path in sources:
                change(path)
        return result

    def digest(path, before):
        reads.append(path)
        if during_digest:
            change(path)
        return contents(path, before)

    def upload(target, pairs, **kwargs):
        pairs = list(pairs)
        uploads.extend(pairs)
        return put_files(target, pairs, **kwargs)

    monkeypatch.setattr(transport, "query_target_files", observe)
    monkeypatch.setattr(transport, "put_files", upload)
    monkeypatch.setattr(file_session_module, "_local_stat", observe_local)
    monkeypatch.setattr(file_session_module, "observe_file_contents", digest)
    files = FileManifest(mapping=FileMapping(tmp_path, tmp_path),
                         input_sync=FileSyncPolicy.MISSING if late_destination else FileSyncPolicy.CHANGED)
    digests = dict.fromkeys(entries) if request_digests else {}
    if late_destination:
        with pytest.raises(FileExistsError, match="exist"):
            file_session_module._stage_inputs(LoopbackFileTransfer(), files, entries, tuple(entries), sync=False)
        assert list(remote.iterdir()) == [remote / "one"]
        assert (remote / "one").read_text() == "another producer"
        return
    with pytest.raises(FileNotFoundError) if disappear and not during_digest else nullcontext():
        file_session_module._stage_regular_inputs(LoopbackFileTransfer(), files, entries, digests)
    assert calls == [(list(entries), dict.fromkeys(entries, len("same" if during_digest else "different size")))]
    assert observe_local.call_args_list == [call(path, regular_only=True) for path in sources]
    if during_digest:
        assert reads == list(sources)
        path, = entries
        assert entries[path] == FileEntry(next(iter(sources)), path)
        assert Path(path).read_text() == ("same" if disappear else "different")
    else:
        assert uploads == [(entry.local_path, path, request_digests) for path, entry in entries.items()]
    assert digests == ({path: file_digest(path) for path in entries} if request_digests else {})
    if disappear:
        assert all(Path(path).read_text() == "same" for path in entries)


@pytest.mark.parametrize("policy, missing", [
    (FileSyncPolicy.MISSING, False), (FileSyncPolicy.MISSING, True),
    (FileSyncPolicy.ALWAYS, False), (FileSyncPolicy.CHANGED, False),
])
def test_remote_input_capture_uses_each_target_receipt(tmp_path, monkeypatch, policy, missing):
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
    plan = {first: FileEntry(source, first), second: FileEntry(source, second),
            cache: FileEntry(local / "cache", cache)}
    plan.update((path, FileEntry(local / name, path, optional=True))
                for name, path in (("empty", empty), ("absent", absent), ("directory", directory)))
    inputs = (first, second, empty, absent, directory)
    files = FileManifest(input_declarations=tuple(plan[path] for path in inputs),
                         mapping=FileMapping(local, remote), input_sync=policy)
    observe = Mock(wraps=file_session_module._local_stat)
    query = Mock(wraps=transport.query_target_files)
    monkeypatch.setattr(file_session_module, "_local_stat", observe)
    monkeypatch.setattr(transport, "query_target_files", query)
    captured = file_session_module._stage_inputs(LoopbackFileTransfer(), files, plan, inputs, sync=False)
    assert query.call_count == 1
    inspected = ([str(source), str(local / "cache"), str(local / "empty")]
                 if policy != FileSyncPolicy.MISSING else [str(source)] if missing else [])
    inspected.extend((str(local / "absent"), str(local / "directory")))
    assert observe.call_args_list == [call(path, regular_only=True) for path in inspected]
    assert [entry.remote_path for entry in captured.inputs] == [first, second, empty]
    assert [entry.version.digest for entry in captured.inputs] == [
        item["digest"] for item in query_target_files(LocalTarget(), [first, second, empty], digest=True).values()]
    assert [(remote / name).read_text() for name in ("first", "second")] == (
        ["shared", "shared"] if missing or policy != FileSyncPolicy.MISSING else ["first", "second"])
    assert list(plan) == [first, second, cache, empty]
    assert not any((local / name).exists() for name in ("empty", "absent", "directory"))

@pytest.mark.parametrize("case", [
    "separate", "aliases", "retained", "published", "conflict", "role-conflict", "role-alias",
    "rewrite-always", "rewrite-missing", "late-missing", "late-existing",
    "pending-same", "pending-changed", "pending-metadata", "pending-retained",
])
def test_collection_observes_one_source_and_publishes_all_destinations(tmp_path, monkeypatch, case):
    from pathlib import Path
    from kkrunner.files.versions import FileVersion, FileVersionCaptureError

    pending = case.startswith("pending-")
    late = case.startswith("late-")
    local, remote = paired_directories(tmp_path)
    (local / "actual").mkdir()
    second_dir = local / "alias"
    if case == "separate" or pending:
        second_dir.mkdir()
    else:
        second_dir.symlink_to(local / "actual", target_is_directory=True)
    source = remote / "file[1]"
    source.write_text("result")
    first = local / "actual" / source.name
    second = second_dir / source.name
    rewrite = case.startswith("rewrite-")
    if rewrite or pending or case in ("retained", "published", "conflict", "role-conflict", "role-alias"):
        first.write_text("result")
        inode = first.stat().st_ino
    if case == "late-existing":
        first.write_text("different length")
    previous = (FileVersion.capture(first, strict=True, digest=case != "pending-metadata")
                if pending or case == "published" else None)
    if pending and case != "pending-same":
        source.write_text("changed result")
        if case == "pending-retained":
            first.write_text("changed result")
    if pending and case != "pending-retained":
        first.unlink()
    other_source = source
    if pending or case in ("conflict", "role-conflict"):
        other_source = remote / "other"
        other_source.write_text("result")
    entries = (FileEntry(first, source, version=previous,
                         availability_state="available" if case == "published" else "pending"),
               FileEntry(second, other_source))
    mixed_roles = case.startswith("role-")
    files = FileManifest(
        outputs=OutputFiles(declarations=None, members=entries[:1] if mixed_roles or late else entries,
                            caches=entries[1:] if mixed_roles else (),
                            stdout_index=0 if pending else None, stderr_index=1 if pending else None),
        mapping=FileMapping(local, remote),
        output_sync=(FileSyncPolicy.MISSING if case == "rewrite-missing" or late else
                     FileSyncPolicy.CHANGED if case in ("retained", "conflict", "pending-retained") else FileSyncPolicy.ALWAYS),
    )
    query = transport.query_target_files

    def observe_late(*args, **kwargs):
        result = query(*args, **kwargs)
        first.write_text("another producer")
        return result

    observe = Mock(side_effect=observe_late if late else query)
    downloads = []
    original_download = transport.get_files

    def download(target, pairs, **kwargs):
        pairs = list(pairs)
        downloads.extend(destination for _, destination, _ in pairs)
        return original_download(target, pairs, **kwargs)

    compare = Mock(wraps=file_session_module.observe_file_contents)

    monkeypatch.setattr(file_session_module, "observe_file_contents", compare)
    monkeypatch.setattr(transport, "query_target_files", observe)
    monkeypatch.setattr(transport, "get_files", download)
    if rewrite:
        from kkrunner.files import availability
        capture = availability.snapshot_result_files

        def changed(files, **kwargs):
            first.write_text("another producer")
            return capture(files, **kwargs)

        monkeypatch.setattr(availability, "snapshot_result_files", changed)
    target = LoopbackFileTransfer()
    if pending:
        from kkrunner.runs import RunRecord
        from kkrunner.runs.processing import finish_files
        from kkrunner.execution import ExecutionStatus, RunState
        from kkrunner.backends.config import BackendConfig

        cancelled = case == "pending-same"
        record = RunRecord.new(directory=local, remote_directory=remote, target=target,
            backend=BackendConfig("unavailable-test-backend"), files=files)
        if cancelled:
            record = record.update_native(ExecutionStatus(RunState.RUNNING))
        completed, error = finish_files(record.update_native(ExecutionStatus(
            RunState.CANCELLED if cancelled else RunState.FINISHED, None if cancelled else 0)))
        out, err = completed.files.outputs.stdout, completed.files.outputs.stderr
        if cancelled:
            assert error is None and completed.files.outputs.captured_at is not None
            assert completed.state == RunState.CANCELLED
            assert out.version.digest == previous.digest and out.version.is_current(first)
            assert err.version.is_current(second) and second.read_text() == "result"
        else:
            assert completed.files.outputs.captured_at is None
            assert out.availability_state == "failed" and out.version is previous
            if case == "pending-changed":
                assert isinstance(error, OSError) and "expected digest" in str(error)
                assert not first.exists() and err.availability_state == "available"
                assert err.version.is_current(second)
            else:
                assert isinstance(error, FileVersionCaptureError)
                assert not second.exists() and first.exists() == (case == "pending-retained")
                if first.exists():
                    assert first.read_text() == "changed result"
        return
    collected, error = file_session_module.collect_results(target, files, sync=False)
    if late:
        absent = case == "late-missing"
        assert isinstance(error, FileExistsError) if absent else error is None
        assert [c.kwargs["digest"] for c in observe.call_args_list] == [False if absent else {str(source): len("different length")}]
        entry, = ordinary_outputs(collected.outputs)
        assert entry.availability_state == ("failed" if absent else "skipped") and entry.version is None
        assert downloads == ([str(first)] if absent else [])
        assert first.read_text() == "another producer"
        return
    if rewrite:
        assert isinstance(error, OSError) and "File identity changed before capture" in str(error)
        assert collected.outputs.captured_at is None
        return
    if case == "conflict" or mixed_roles:
        assert isinstance(error, ValueError)
        assert ("Conflicting result roles" if mixed_roles else "Different result sources") in str(error)
        assert not observe.called and not downloads
        assert first.stat().st_ino == inode
        return
    assert error is None
    assert [tuple(c.args[1]) for c in observe.call_args_list] == ([] if case == "published" else [(str(source),)])
    for entry in ordinary_outputs(collected.outputs):
        assert entry.availability_state == "available"
        assert entry.version.is_current(entry.local_path)
        assert Path(entry.local_path).read_text() == "result"
    if case in ("retained", "published"):
        assert not downloads
        assert first.stat().st_ino == inode
        assert [c.args[0] for c in compare.call_args_list] == ([str(first)] if case == "retained" else [])
    else:
        assert downloads == ([str(first), str(second)] if case == "separate" else [str(first)])
