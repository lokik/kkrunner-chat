"""The concrete result observation is selected once, independently of discovery."""

from tests._helpers import paired_directories
from tests._helpers import ordinary_outputs
import pytest

from ._helpers import file_fixture
import kkrunner.client.file_session as file_session_module
from kkrunner.client.file_session import _compare_file_pair
from kkrunner.files.availability import materialize_inputs
from kkrunner.files import transport
from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping, FileSyncPolicy
from kkrunner.files.queries import query_files
from kkrunner.files.transport import query_target_files
from kkrunner.targets import LocalTarget, SshTarget


@pytest.mark.parametrize("role", ["output", "cache"])
@pytest.mark.parametrize("policy", list(FileSyncPolicy))
def test_regular_result_observation_respects_role_and_policy(tmp_path, monkeypatch, role, policy):
    local, remote = paired_directories(tmp_path)
    (local / "present").write_text("same")
    (remote / "present").write_text("same")
    (remote / "absent").write_text("data")
    entries = [FileEntry(local / name, remote / name) for name in ("present", "absent")]
    present, absent = (entry.remote_path for entry in entries)
    calls = []

    def observe(target, paths, *, digest=False):
        calls.append((list(paths), digest))
        return query_target_files(LocalTarget(), paths, digest=digest)

    monkeypatch.setattr(transport, "query_target_files", observe)
    from dataclasses import replace
    from unittest.mock import Mock
    from kkrunner.files.manifest import OutputFiles
    from .transfer_helpers import LoopbackFileTransfer as _OperationLoopbackTransport

    local_stat = Mock(wraps=file_session_module._local_stat)
    monkeypatch.setattr(file_session_module, "_local_stat", local_stat)
    directory = FileEntry(local / "dir", remote / "dir", kind="directory")
    (remote / "dir").mkdir()
    published = FileEntry(local / "done", remote / "done", availability_state="available")
    (local / "done").write_text("published")
    skipped = FileEntry(local / "skipped", remote / "skipped", availability_state="skipped")
    members = (entries[0], directory, published, skipped, entries[1],
               replace(entries[0], optional=True))
    files = FileManifest(
        mapping=FileMapping(local, remote), output_sync=policy,
        outputs=OutputFiles(declarations=None,members=members) if role == "output" else OutputFiles(declarations=None,caches=members))
    result, error = file_session_module.collect_results(
        _OperationLoopbackTransport(), files, sync=False,
    )
    assert error is None
    paths = ([present] if policy == FileSyncPolicy.NEVER else
             [absent] if role == "cache" and policy == FileSyncPolicy.MISSING else
             [present, absent])
    compare = (role == "output" or policy == FileSyncPolicy.NEVER) and policy != FileSyncPolicy.ALWAYS
    assert calls == [(paths, {present: 4} if compare else False)]
    assert [call.args[0] for call in local_stat.call_args_list] == [
        str(local / name) for name in (("present", "done", "absent") if compare or
                                       role == "cache" and policy == FileSyncPolicy.MISSING else ("done",))]
    selected = ordinary_outputs(result.outputs) if role == "output" else result.outputs.caches
    assert [entry.availability_state for entry in selected] == [
        "skipped" if role == "cache" and policy == FileSyncPolicy.MISSING else "available",
        "skipped" if policy == FileSyncPolicy.NEVER else "available",
        "available", "skipped",
        "skipped" if policy == FileSyncPolicy.NEVER else "available",
        "skipped" if role == "cache" and policy == FileSyncPolicy.MISSING else "available",
    ]
    assert (local / "done").read_text() == "published"
    assert not (local / "skipped").exists()
    assert (local / "absent").exists() == (policy != FileSyncPolicy.NEVER)
    assert (local / "dir").exists() == (policy != FileSyncPolicy.NEVER)


@pytest.mark.parametrize("case", ["missing-source", "missing-destination", "unequal-size",
                                  "unequal-content", "equal-content", "disappeared", "replaced", "resized"])
def test_file_comparison_reports_only_current_matching_content(tmp_path, case):
    local, remote = tmp_path / "local", tmp_path / "remote"
    if case != "missing-source":
        remote.write_text("data")
    if case != "missing-destination":
        local.write_text("longer" if case == "unequal-size" else
                         "diff" if case == "unequal-content" else "data")
    info = local.stat() if local.exists() else None
    observation = query_target_files(LocalTarget(), [str(remote)], digest=(
        info is not None and info.st_size == 4
    ))[str(remote)]
    if case == "disappeared":
        local.unlink()
    elif case == "replaced":
        replacement = tmp_path / "replacement"
        replacement.write_text("diff")
        replacement.replace(local)
    elif case == "resized":
        local.write_text("longer")

    local_exists, remote_exists, version = _compare_file_pair(str(local), observation, info)
    assert remote_exists == (case != "missing-source")
    assert local_exists == (case not in ("missing-destination", "disappeared"))
    assert (version is not None) == (case == "equal-content")
    if version is not None:
        assert version.is_current(local)


@pytest.mark.parametrize("request_digests, shared_source, disappear", [(False, False, False), (True, True, False), (False, False, True)])
def test_changed_inputs_do_not_reopen_comparison(tmp_path, monkeypatch, request_digests, shared_source, disappear):
    from .transfer_helpers import LoopbackFileTransfer
    from kkrunner.files.queries import file_digest
    from pathlib import Path

    local, remote = paired_directories(tmp_path)
    entries = {}
    for name in ("one", "two"):
        source, target = local / ("shared" if shared_source else name), remote / name
        source.write_text("different size")
        target.write_text("same")
        entries[str(target)] = FileEntry(source, target)
    calls, local_reads, uploads = [], [], []
    sources = dict.fromkeys(entry.local_path for entry in entries.values())
    local_stat, put_files = file_session_module._local_stat, transport.put_files

    def observe_local(path, **kwargs):
        local_reads.append(path)
        return local_stat(path, **kwargs)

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
    assert local_reads == list(sources)
    assert uploads == [(entry.local_path, path, request_digests) for path, entry in entries.items()]
    assert digests == ({path: file_digest(path) for path in entries} if request_digests else {})
    if disappear:
        assert all(Path(path).read_text() == "same" for path in entries)


def test_input_comparison_does_not_retry_unstable_local_content(tmp_path, monkeypatch):
    from pathlib import Path
    from kkrunner.files import queries

    local, remote = tmp_path / "source", tmp_path / "target"
    local.write_text("same")
    remote.write_text("same")
    entry = FileEntry(local, remote)
    original = queries.file_digest
    open_file = queries.open_regular_file
    reads = []

    def rewrite(path, **kwargs):
        opened = open_file(path, **kwargs)
        if Path(path) == local:
            reads.append(path)
            if len(reads) == 1:
                local.write_text("different")
        return opened

    def observe(target, paths, *, digest=False):
        return query_target_files(LocalTarget(), paths, digest=digest)

    def upload(target, pairs, *, source_directory, destination_directory, overwrite):
        assert list(pairs) == [(str(local), str(remote), True)]
        remote.write_bytes(local.read_bytes())
        return {str(remote): original(remote)}

    monkeypatch.setattr(queries, "open_regular_file", rewrite)
    monkeypatch.setattr(transport, "query_target_files", observe)
    monkeypatch.setattr(transport, "put_files", upload)
    session = file_fixture(SshTarget("cluster"),
                          FileManifest(mapping=FileMapping(tmp_path, tmp_path)))
    digests = {str(remote): None}
    plan = {str(remote): entry}
    file_session_module._stage_regular_inputs(session.target, session.files, plan, digests)
    assert plan == {str(remote): entry}
    assert len(reads) == 1
    assert remote.read_text() == "different"
    assert digests == {str(remote): original(remote)}


def test_always_inputs_observe_only_unavailable_optional_sources(tmp_path, monkeypatch):
    local, remote = paired_directories(tmp_path)
    (local / "one").write_text("new")
    (local / "two").write_text("new")
    (remote / "retained").write_text("old")
    names = ("one", "retained", "two", "missing")
    group = {str(remote / name): FileEntry(local / name, remote / name,
                                         optional=name in ("retained", "missing"))
             for name in names}
    calls = []

    def observe(target, paths, *, digest=False):
        calls.append(("query", list(paths), digest))
        return query_target_files(LocalTarget(), paths, digest=digest)

    def upload(target, pairs, *, source_directory, destination_directory, overwrite):
        pairs = list(pairs)
        calls.append(("upload", pairs))
        return {destination: "new-digest" for _, destination, _ in pairs}

    monkeypatch.setattr(transport, "query_target_files", observe)
    monkeypatch.setattr(transport, "put_files", upload)
    session = file_fixture(SshTarget("cluster"),
                          FileManifest(mapping=FileMapping(local, remote), input_sync=FileSyncPolicy.ALWAYS))
    digests = dict.fromkeys(group)
    original_group = group.copy()
    file_session_module._stage_regular_inputs(session.target, session.files, group, digests)
    retained = str(remote / "retained")
    absent = str(remote / "missing")
    destinations = [str(remote / name) for name in ("one", "two")]
    assert calls == [
        ("query", [retained, absent], True),
        ("upload", [(str(local / name), str(remote / name), True) for name in ("one", "two")]),
    ]
    assert group == {path: entry for path, entry in original_group.items() if path != absent}
    assert digests == {retained: query_target_files(LocalTarget(), [retained], digest=True)[retained]["digest"],
                       **dict.fromkeys(destinations, "new-digest")}


@pytest.mark.parametrize("policy, remote_kind", [
    (FileSyncPolicy.ALWAYS, "empty"), (FileSyncPolicy.CHANGED, "directory"),
    (FileSyncPolicy.MISSING, "missing"), (FileSyncPolicy.MISSING, "empty"),
])
def test_input_comparison_distinguishes_empty_file_from_absent_regular_file(tmp_path, monkeypatch, policy, remote_kind):
    local, remote = tmp_path / "source", tmp_path / "target"
    if remote_kind == "directory":
        remote.mkdir()
    elif remote_kind == "empty":
        remote.touch()
    entry = FileEntry(local, remote, optional=True)
    path = str(remote)

    def observe(target, paths, *, digest=False):
        return query_target_files(LocalTarget(), paths, digest=digest)

    def unexpected_upload(*args, **kwargs):
        pytest.fail("An absent local source must not be uploaded")

    monkeypatch.setattr(transport, "query_target_files", observe)
    monkeypatch.setattr(transport, "put_files", unexpected_upload)
    session = file_fixture(SshTarget("cluster"),
                          FileManifest(mapping=FileMapping(tmp_path, tmp_path), input_sync=policy))
    digests = {path: None}
    plan = {path: entry}
    file_session_module._stage_regular_inputs(session.target, session.files, plan, digests)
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
    from kkrunner.files.manifest import FileMapping
    from kkrunner.runs.model import WorkingDirectory
    from .transfer_helpers import LoopbackFileTransfer as _OperationLoopbackTransport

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
    session = file_fixture(_OperationLoopbackTransport(), files)
    plan, inputs = materialize_inputs(files, remote_target=session.target, separate=True)

    assert set(plan) == inputs == {str(remote / "tree"), str(remote / "tree" / "common"),
                                   str(remote / "tree" / "remote-only")}
    assert not plan[str(remote / "tree")].optional
    assert not plan[str(remote / "tree" / "common")].optional
    retained = plan[explicit.remote_path]
    assert retained.optional == (policy == FileSyncPolicy.ALWAYS and not explicit_required)
    assert retained.write
    assert retained.kind == "file"


def test_input_pattern_uses_recorded_target_namespace(tmp_path):
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    member = local / "part-one.dat"
    member.write_text("input")
    target_pattern = remote / "part-*.dat"
    # The target namespace is authoritative even when a declaration's local
    # spelling differs from its mapped source.
    declarations = (
        FileEntry(local / "other-*.dat", target_pattern, kind="pattern", optional=True),
        FileEntry(local / "another-*.dat", target_pattern, kind="pattern", write=True),
    )
    files = FileManifest(input_declarations=declarations, mapping=FileMapping(local, remote))
    session = file_fixture(SshTarget("cluster"), files)
    plan, inputs = materialize_inputs(files, remote_target=session.target, separate=True)
    target = str(remote / member.name)
    assert list(plan) == [target]
    assert inputs == {target}
    assert plan[target].local_path == str(member)
    assert not plan[target].optional
    assert plan[target].write


def test_remote_input_capture_uses_each_target_receipt(tmp_path):
    from .transfer_helpers import LoopbackFileTransfer as _OperationLoopbackTransport

    local, remote = paired_directories(tmp_path)
    source = local / "source"
    first, second, cache = (str(remote / name) for name in ("first", "second", "cache"))
    for name in ("first", "second", "cache"):
        (remote / name).write_text(name)
    plan = {first: FileEntry(source, first),
            second: FileEntry(source, second),
            cache: FileEntry(local / "cache", cache)}
    files = FileManifest(input_declarations=(plan[first], plan[second]), mapping=FileMapping(local, remote),
                         input_sync=FileSyncPolicy.MISSING)
    calls = []

    class Target(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            calls.append(operation.function)
            return super().call(operation, *args, **kwargs)

    session = file_fixture(Target(), files)
    captured = file_session_module._stage_inputs(session.target, files, plan, {first, second}, sync=False)
    assert calls == [query_files]
    assert [entry.remote_path for entry in captured.inputs] == [first, second]
    assert [entry.version.digest for entry in captured.inputs] == [
        item["digest"] for item in query_target_files(LocalTarget(), [first, second], digest=True).values()
    ]
    assert all(entry.availability_state == "available" for entry in captured.inputs)
    assert list(plan) == [first, second, cache]


@pytest.mark.parametrize("error_type", [OSError, KeyboardInterrupt])
def test_collection_returns_verified_receipts_after_partial_transfer(tmp_path, monkeypatch, error_type):
    from kkrunner.files.manifest import OutputFiles
    from kkrunner.files.versions import FileVersion
    from .transfer_helpers import LoopbackFileTransfer as _OperationLoopbackTransport

    local, remote = paired_directories(tmp_path)
    entries = tuple(FileEntry(local / name, remote / name, availability_state="pending")
                    for name in ("first", "second"))
    from pathlib import Path

    for entry in entries:
        Path(entry.remote_path).write_text(entry.remote_path)
    files = FileManifest(outputs=OutputFiles(declarations=None,members=entries), mapping=FileMapping(local, remote),
                         output_sync=FileSyncPolicy.ALWAYS)
    failure = error_type("partial transfer")

    def get_files(target, pairs, *, results, **kwargs):
        source, destination, _ = next(iter(pairs))
        Path(destination).write_bytes(Path(source).read_bytes())
        results[destination] = FileVersion.capture(destination, strict=True)
        raise failure

    monkeypatch.setattr(transport, "get_files", get_files)
    result, error = file_session_module.collect_results(
        _OperationLoopbackTransport(), files, sync=False,
    )
    assert error is failure
    assert result.outputs.captured_at is None
    first, second = ordinary_outputs(result.outputs)
    assert first.availability_state == "available"
    assert first.version.is_current(first.local_path)
    assert second.availability_state == ("failed" if error_type is OSError else "pending")
    assert second.version is None
    assert ordinary_outputs(files.outputs)[0].availability_state == "pending"


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("case", ["same", "changed", "interrupted"])
def test_shared_download_checks_alias_digest_and_partial_receipts(tmp_path, monkeypatch, overwrite, case):
    from contextlib import nullcontext
    from kkrunner.client.file_access import download_result_files, plan_result_downloads
    from kkrunner.files.versions import FileVersion
    from .transfer_helpers import LoopbackFileTransfer as _OperationLoopbackTransport

    local, remote = tmp_path / "local", tmp_path / "remote"
    (local / "actual").mkdir(parents=True)
    (local / "alias").symlink_to(local / "actual", target_is_directory=True)
    remote.mkdir()
    first = local / "actual" / "result[1]"
    alias = local / "alias" / first.name
    second = local / "second"
    alias.write_text("original")
    version = FileVersion.capture(alias, strict=True)
    alias.unlink()
    source = remote / first.name
    source.write_text("changed" if case == "changed" else "original")
    (remote / second.name).write_text("independent")
    transfers, errors = plan_result_downloads(
        FileMapping(local, remote), [(FileEntry(path, target), False) for path, target in
                                     ((first, source), (alias, source), (second, remote / second.name))],
        {str(alias): version}.get, overwrite=overwrite,
    )
    assert not errors

    failure = OSError("interrupted batch")
    if case == "interrupted":
        def get_files(target, pairs, *, results, **kwargs):
            assert list(pairs) == [(str(source), str(first), version.digest),
                                   (str(remote / "second"), str(second), True)]
            assert kwargs["overwrite"] is overwrite
            assert kwargs["best_effort"] is not overwrite
            results[str(first)] = version
            raise failure

        monkeypatch.setattr(transport, "get_files", get_files)
    results = {}

    def mark(path, state, message=None, *, version=None):
        results[path] = state, message, version

    message = str(failure) if case == "interrupted" else "expected digest"
    with (pytest.raises(OSError, match=message) if overwrite and case != "same" else nullcontext()) as exc:
        download_result_files(
            _OperationLoopbackTransport(), transfers,
            source_directory=remote, destination_directory=local,
            overwrite=overwrite, best_effort=not overwrite, mark=mark,
            digest=case == "interrupted",
        )

    if case == "interrupted":
        if overwrite:
            assert exc.value is failure
            assert str(second) not in results
        else:
            assert results.pop(str(second)) == ("failed", str(failure), None)
        assert results == {str(first): ("available", None, version), str(alias): ("available", None, version)}
        return

    assert results[str(second)][0] == "available"
    if case == "changed":
        assert not first.exists() and not alias.exists()
        if overwrite:
            assert str(first) not in results and str(alias) not in results
        else:
            assert results[str(first)] == results[str(alias)]
            assert results[str(alias)][0] == "failed"
            assert "expected digest" in results[str(alias)][1]
    else:
        assert first.read_text() == "original"
        assert results[str(first)] == results[str(alias)]
        assert results[str(alias)][2].digest == version.digest


@pytest.mark.parametrize("case", ["separate", "aliases", "retained", "published", "conflict", "role-conflict", "role-alias"])
def test_collection_observes_one_source_and_publishes_all_destinations(tmp_path, monkeypatch, case):
    from pathlib import Path
    from kkrunner.files.manifest import OutputFiles
    from kkrunner.files.versions import FileVersion
    from .transfer_helpers import LoopbackFileTransfer as _OperationLoopbackTransport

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
        _OperationLoopbackTransport(), files, sync=False,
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
    from kkrunner.files.manifest import OutputFiles
    from .transfer_helpers import LoopbackFileTransfer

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
