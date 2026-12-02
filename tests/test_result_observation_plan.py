"""The concrete result observation is selected once, independently of discovery."""

from tests._helpers import paired_directories, ordinary_outputs
import pytest
from unittest.mock import Mock, call

from .transfer_helpers import LoopbackFileTransfer
import kkrunner.client.file_session as file_session_module
from kkrunner.files.availability import materialize_inputs
from kkrunner.files import transport
from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping, FileSyncPolicy, OutputFiles
from kkrunner.files.transport import query_target_files
from kkrunner.targets import LocalTarget, SshTarget


@pytest.mark.parametrize("role", ["output", "cache"])
@pytest.mark.parametrize("policy", list(FileSyncPolicy))
def test_regular_result_observation_respects_role_and_policy(tmp_path, role, policy):
    local, remote = paired_directories(tmp_path)
    (local / "present").write_text("same")
    (remote / "present").write_text("same")
    (remote / "absent").write_text("data")
    (remote / "dir").mkdir()
    (local / "done").write_text("published")
    members = tuple(FileEntry(local / name, remote / name, **options) for name, options in (
        ("present", {}), ("dir", {"kind": "directory"}), ("done", {"availability_state": "available"}),
        ("skipped", {"availability_state": "skipped"}), ("absent", {}),
    ))
    files = FileManifest(mapping=FileMapping(local, remote), output_sync=policy,
        outputs=OutputFiles(declarations=None, **{"members" if role == "output" else "caches": members}))
    result, error = file_session_module.collect_results(LoopbackFileTransfer(), files, sync=False)
    assert error is None
    selected = ordinary_outputs(result.outputs) if role == "output" else result.outputs.caches
    existing = "skipped" if role == "cache" and policy == FileSyncPolicy.MISSING else "available"
    absent = "skipped" if policy == FileSyncPolicy.NEVER else "available"
    assert [entry.availability_state for entry in selected] == [existing, absent, "available", "skipped", absent]
    assert (local / "done").read_text() == "published"
    assert not (local / "skipped").exists()
    assert (local / "absent").exists() == (policy != FileSyncPolicy.NEVER)
    assert (local / "dir").exists() == (policy != FileSyncPolicy.NEVER)


@pytest.mark.parametrize("request_digests, shared_source, disappear", [(False, False, False), (True, True, False), (False, True, True)])
def test_changed_inputs_do_not_reopen_comparison(tmp_path, monkeypatch, request_digests, shared_source, disappear):
    from kkrunner.files.queries import file_digest
    from pathlib import Path

    local, remote = paired_directories(tmp_path)
    entries = {}
    for name in ("one", "two"):
        source, target = local / ("shared" if shared_source else name), remote / name
        source.write_text("different size")
        target.write_text("same")
        entries[str(target)] = FileEntry(source, target)
    calls, uploads = [], []
    sources = dict.fromkeys(entry.local_path for entry in entries.values())
    observe_local = Mock(wraps=file_session_module._local_stat)
    put_files = transport.put_files

    def observe(target, paths, *, digest=False):
        calls.append((list(paths), digest))
        result = query_target_files(LocalTarget(), paths, digest=digest)
        for path in sources:
            if disappear:
                Path(path).unlink()
            else:
                Path(path).write_text("same")
        return result

    def upload(target, pairs, **kwargs):
        pairs = list(pairs)
        uploads.extend(pairs)
        return put_files(target, pairs, **kwargs)

    monkeypatch.setattr(transport, "query_target_files", observe)
    monkeypatch.setattr(transport, "put_files", upload)
    monkeypatch.setattr(file_session_module, "_local_stat", observe_local)
    files = FileManifest(mapping=FileMapping(tmp_path, tmp_path))
    digests = dict.fromkeys(entries) if request_digests else {}
    from contextlib import nullcontext
    with pytest.raises(FileNotFoundError) if disappear else nullcontext():
        file_session_module._stage_regular_inputs(LoopbackFileTransfer(), files, entries, digests)
    assert calls == [(list(entries), dict.fromkeys(entries, len("different size")))]
    assert observe_local.call_args_list == [call(path, regular_only=True) for path in sources]
    assert uploads == [(entry.local_path, path, request_digests) for path, entry in entries.items()]
    assert digests == ({path: file_digest(path) for path in entries} if request_digests else {})
    if disappear:
        assert all(Path(path).read_text() == "same" for path in entries)


@pytest.mark.parametrize("disappear", [False, True])
def test_input_comparison_does_not_retry_unstable_local_content(tmp_path, monkeypatch, disappear):
    from kkrunner.files.queries import file_digest

    local, remote = tmp_path / "source", tmp_path / "target"
    local.write_text("same")
    remote.write_text("same")
    entry = FileEntry(local, remote)
    original = file_session_module.observe_file_contents
    reads = []

    def change(path, before):
        reads.append(path)
        if disappear:
            local.unlink()
        else:
            local.write_text("different")
        return original(path, before)

    monkeypatch.setattr(file_session_module, "observe_file_contents", change)
    files = FileManifest(mapping=FileMapping(tmp_path, tmp_path))
    plan, digests = {str(remote): entry}, {str(remote): None}
    file_session_module._stage_regular_inputs(LoopbackFileTransfer(), files, plan, digests)
    assert plan == {str(remote): entry}
    assert reads == [str(local)]
    assert remote.read_text() == ("same" if disappear else "different")
    assert digests == {str(remote): file_digest(remote)}


@pytest.mark.parametrize("policy, remote_kind", [
    (FileSyncPolicy.ALWAYS, "empty"), (FileSyncPolicy.CHANGED, "directory"),
    (FileSyncPolicy.MISSING, "missing"), (FileSyncPolicy.MISSING, "empty"),
])
def test_input_comparison_distinguishes_empty_file_from_absent_regular_file(tmp_path, policy, remote_kind):
    local, remote = tmp_path / "source", tmp_path / "target"
    if remote_kind == "directory":
        remote.mkdir()
    elif remote_kind == "empty":
        remote.touch()
    entry = FileEntry(local, remote, optional=True)
    path = str(remote)

    files = FileManifest(mapping=FileMapping(tmp_path, tmp_path), input_sync=policy)
    digests = {path: None}
    plan = {path: entry}
    file_session_module._stage_regular_inputs(LoopbackFileTransfer(), files, plan, digests)
    if remote_kind == "empty":
        assert plan == {path: entry}
        assert digests == {path: query_target_files(LocalTarget(), [path], digest=True)[path]["digest"]}
    else:
        assert not plan
        assert not digests


@pytest.mark.parametrize("policy, explicit_required, reverse", [
    (FileSyncPolicy.ALWAYS, False, False), (FileSyncPolicy.ALWAYS, True, True),
    (FileSyncPolicy.CHANGED, False, True), (FileSyncPolicy.MISSING, True, False),
])
def test_input_materialization_combines_member_requiredness(tmp_path, policy, explicit_required, reverse):
    local, remote = tmp_path / "local", tmp_path / "remote"
    for root in (local, remote):
        (root / "tree").mkdir(parents=True)
        (root / "tree" / "common").write_text("same")
    (remote / "tree" / "remote-only").write_text("retained")
    tree = FileEntry(local / "tree", remote / "tree", kind="tree")
    explicit = FileEntry(local / "tree" / "remote-only", remote / "tree" / "remote-only",
                         optional=not explicit_required, write=True)
    declarations = (explicit, tree) if reverse else (tree, explicit)
    mapping = FileMapping(local, remote)
    files = FileManifest(input_declarations=declarations, mapping=mapping, input_sync=policy)
    plan, inputs, _ = materialize_inputs(files, remote_target=LoopbackFileTransfer(), separate=True)

    assert tuple(plan) == inputs and set(plan) == {str(remote / "tree"), str(remote / "tree" / "common"),
                                   str(remote / "tree" / "remote-only")}
    assert not plan[str(remote / "tree")].optional
    assert not plan[str(remote / "tree" / "common")].optional
    retained = plan[explicit.remote_path]
    assert retained.optional == (policy == FileSyncPolicy.ALWAYS and not explicit_required)
    assert retained.write


def test_input_pattern_uses_recorded_target_namespace(tmp_path):
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    member = local / "part-one.dat"
    member.write_text("input")
    target_pattern = remote / "part-*.dat"
    # The target namespace is authoritative even when a declaration's local
    # spelling differs from its mapped source.
    declarations = (FileEntry(local / "other-*.dat", target_pattern, kind="pattern"),)
    cache = FileEntry(local / "cache", remote / "cache")
    files = FileManifest(input_declarations=declarations, mapping=FileMapping(local, remote),
        outputs=OutputFiles(caches=(FileEntry(local / "part-*.dat", target_pattern, kind="pattern", write=True), cache)))
    plan, inputs, _ = materialize_inputs(files, remote_target=SshTarget("cluster"), separate=True)
    target = str(remote / member.name)
    assert list(plan) == [target, cache.remote_path]
    assert inputs == (target,)
    assert plan[target].local_path == str(member)
    assert not plan[target].optional
    assert plan[target].write


@pytest.mark.parametrize("policy, missing", [(FileSyncPolicy.MISSING, False), (FileSyncPolicy.MISSING, True), (FileSyncPolicy.ALWAYS, False)])
def test_remote_input_capture_uses_each_target_receipt(tmp_path, monkeypatch, policy, missing):
    local, remote = paired_directories(tmp_path)
    source = local / "source"
    source.write_text("shared")
    first, second, cache = (str(remote / name) for name in ("first", "second", "cache"))
    for name in (() if missing else ("first", "second")):
        (remote / name).write_text(name)
    (local / "cache").write_text("cache")
    (remote / "cache").write_text("cache")
    plan = {first: FileEntry(source, first), second: FileEntry(source, second), cache: FileEntry(local / "cache", cache)}
    files = FileManifest(input_declarations=(plan[first], plan[second]), mapping=FileMapping(local, remote), input_sync=policy)
    observe = Mock(wraps=file_session_module._local_stat)
    query = Mock(wraps=transport.query_target_files)
    monkeypatch.setattr(file_session_module, "_local_stat", observe)
    monkeypatch.setattr(transport, "query_target_files", query)
    captured = file_session_module._stage_inputs(LoopbackFileTransfer(), files, plan, (first, second), sync=False)
    assert query.call_count == (policy == FileSyncPolicy.MISSING)
    assert observe.call_args_list == [call(path, regular_only=True) for path in (
        [str(source), str(local / "cache")] if policy == FileSyncPolicy.ALWAYS else [str(source)] if missing else [])]
    assert [entry.remote_path for entry in captured.inputs] == [first, second]
    assert [entry.version.digest for entry in captured.inputs] == [
        item["digest"] for item in query_target_files(LocalTarget(), [first, second], digest=True).values()]
    assert [(remote / name).read_text() for name in ("first", "second")] == (
        ["shared", "shared"] if missing or policy == FileSyncPolicy.ALWAYS else ["first", "second"])
    assert list(plan) == [first, second, cache]

@pytest.mark.parametrize("case", ["separate", "aliases", "retained", "published", "conflict", "role-conflict", "role-alias"])
def test_collection_observes_one_source_and_publishes_all_destinations(tmp_path, monkeypatch, case):
    from pathlib import Path
    from kkrunner.files.versions import FileVersion

    local, remote = tmp_path / "local", tmp_path / "remote"
    (local / "actual").mkdir(parents=True)
    remote.mkdir()
    second_dir = local / "alias"
    if case == "separate":
        second_dir.mkdir()
    else:
        second_dir.symlink_to(local / "actual", target_is_directory=True)
    source = remote / "file[1]"
    source.write_text("result")
    first = local / "actual" / source.name
    second = second_dir / source.name
    if case in ("retained", "published", "conflict", "role-conflict", "role-alias"):
        first.write_text("result")
        inode = first.stat().st_ino
    previous = FileVersion.capture(first, strict=True) if case == "published" else None
    other_source = source
    if case in ("conflict", "role-conflict"):
        other_source = remote / "other"
        other_source.write_text("result")
    entries = (FileEntry(first, source, version=previous,
                         availability_state="available" if previous else "pending"),
               FileEntry(second, other_source))
    mixed_roles = case.startswith("role-")
    files = FileManifest(
        outputs=OutputFiles(declarations=None, members=entries[:1] if mixed_roles else entries,
                            caches=entries[1:] if mixed_roles else ()), mapping=FileMapping(local, remote),
        output_sync=FileSyncPolicy.CHANGED if case in ("retained", "conflict") else FileSyncPolicy.ALWAYS,
    )
    original = transport.query_target_files
    calls = []

    def observe(target, paths, **kwargs):
        calls.append(tuple(paths))
        return original(target, paths, **kwargs)

    downloads = []
    original_download = transport.get_files

    def download(target, pairs, **kwargs):
        pairs = list(pairs)
        downloads.extend(destination for _, destination, _ in pairs)
        return original_download(target, pairs, **kwargs)

    compared = []
    original_hash = file_session_module.observe_file_contents

    def compare(path, *args, **kwargs):
        compared.append(path)
        return original_hash(path, *args, **kwargs)

    monkeypatch.setattr(file_session_module, "observe_file_contents", compare)
    monkeypatch.setattr(transport, "query_target_files", observe)
    monkeypatch.setattr(transport, "get_files", download)
    collected, error = file_session_module.collect_results(
        LoopbackFileTransfer(), files, sync=False,
    )
    if case == "conflict" or mixed_roles:
        assert isinstance(error, ValueError)
        assert ("Conflicting result roles" if mixed_roles else "Different result sources") in str(error)
        assert not calls and not downloads
        assert first.stat().st_ino == inode
        return
    assert error is None
    assert calls == ([] if case == "published" else [(str(source),)])
    for entry in ordinary_outputs(collected.outputs):
        assert entry.availability_state == "available"
        assert entry.version.is_current(entry.local_path)
        assert Path(entry.local_path).read_text() == "result"
    if case in ("retained", "published"):
        assert not downloads
        assert first.stat().st_ino == inode
        assert compared == ([str(first)] if case == "retained" else [])
    else:
        assert downloads == ([str(first), str(second)] if case == "separate" else [str(first)])


@pytest.mark.parametrize("policy", [FileSyncPolicy.ALWAYS, FileSyncPolicy.MISSING])
def test_collection_rejects_rewrite_between_publication_and_capture(tmp_path, monkeypatch, policy):
    from kkrunner.files import availability

    local, remote = paired_directories(tmp_path)
    path, source = local / "result", remote / "result"
    path.write_text("result")
    source.write_text("result")
    files = FileManifest(mapping=FileMapping(local, remote), output_sync=policy,
        outputs=OutputFiles(declarations=None, members=(FileEntry(path, source),)))
    capture = availability.snapshot_result_files

    def rewrite(files, **kwargs):
        path.write_text("another producer")
        return capture(files, **kwargs)

    monkeypatch.setattr(availability, "snapshot_result_files", rewrite)
    collected, error = file_session_module.collect_results(LoopbackFileTransfer(), files, sync=False)
    assert isinstance(error, OSError) and "File identity changed before capture" in str(error)
    assert collected.outputs.captured_at is None
