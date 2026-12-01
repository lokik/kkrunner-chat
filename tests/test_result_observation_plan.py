"""The concrete result observation is selected once, independently of discovery."""

import pytest

from ._helpers import file_fixture
import kkrunner.client.file_session as file_session_module
from kkrunner.client.file_session import _file_pair_evidence
from kkrunner.files import InputFiles, transport
from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping, FileSyncPolicy
from kkrunner.files.queries import query_files
from kkrunner.files.transport import query_target_files
from kkrunner.targets import LocalTarget, SshTarget


@pytest.mark.parametrize("role", ["output", "cache"])
@pytest.mark.parametrize("policy", list(FileSyncPolicy))
def test_regular_result_observation_respects_role_and_policy(tmp_path, monkeypatch, role, policy):
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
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
    from kkrunner.execution import ExecutionStatus, RunState
    from kkrunner.files.manifest import OutputFiles
    from .test_remote import _OperationLoopbackTransport

    directory = FileEntry(local / "dir", remote / "dir", kind="directory")
    (remote / "dir").mkdir()
    published = FileEntry(local / "done", remote / "done", availability_state="available")
    (local / "done").write_text("published")
    skipped = FileEntry(local / "skipped", remote / "skipped", availability_state="skipped")
    members = (entries[0], directory, published, skipped, entries[1],
               replace(entries[0], optional=True))
    files = FileManifest(
        mapping=FileMapping(local, remote), output_sync=policy,
        outputs=OutputFiles(members, materialized=True) if role == "output" else OutputFiles(caches=members, materialized=True),
    )
    result, error = file_session_module.collect_results(
        _OperationLoopbackTransport(), files, ExecutionStatus(RunState.FINISHED, return_code=0),
        sync=False,
    )
    assert error is None
    paths = ([present] if policy == FileSyncPolicy.NEVER else
             [absent] if role == "cache" and policy == FileSyncPolicy.MISSING else
             [present, absent])
    compare = (role == "output" or policy == FileSyncPolicy.NEVER) and policy != FileSyncPolicy.ALWAYS
    assert calls == [(paths, {present: 4} if compare else False)]
    selected = result.outputs.entries if role == "output" else result.outputs.caches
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


@pytest.mark.parametrize("policy", list(FileSyncPolicy))
@pytest.mark.parametrize("case", ["missing-source", "missing-destination", "unequal-size",
                                  "unequal-content", "equal-content", "disappeared", "replaced", "resized"])
def test_output_action_uses_shared_transfer_policy(tmp_path, monkeypatch, policy, case):
    import os

    local, remote = tmp_path / "local", tmp_path / "remote"
    if case != "missing-source":
        remote.write_text("data")
    if case != "missing-destination":
        local.write_text("longer" if case == "unequal-size" else
                         "diff" if case == "unequal-content" else "data")
    info = local.stat() if local.exists() and policy != FileSyncPolicy.ALWAYS else None
    observation, = query_target_files(LocalTarget(), [str(remote)], digest=(
        info is not None and info.st_size == 4
    ))
    if case == "disappeared":
        local.unlink()
    elif case == "replaced":
        replacement = tmp_path / "replacement"
        replacement.write_text("diff")
        replacement.replace(local)
    elif case == "resized":
        local.write_text("longer")

    opens, stats = [], []
    original_open, original_stat = os.open, os.stat

    def open_file(path, *args, **kwargs):
        if os.fspath(path) == str(local):
            opens.append(path)
        return original_open(path, *args, **kwargs)

    def stat_file(path, *args, **kwargs):
        if os.fspath(path) == str(local):
            stats.append(path)
        return original_stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", open_file)
        patch.setattr(os, "stat", stat_file)
        local_value, remote_value, version = _file_pair_evidence(str(local), observation, info)
    transfer = policy.should_transfer(remote_value, local_value)

    compare = policy != FileSyncPolicy.ALWAYS and case in (
        "unequal-content", "equal-content", "disappeared", "replaced", "resized",
    )
    attempts = (2 if case in ("replaced", "resized") else 1) if compare else 0
    assert len(opens) == attempts
    assert len(stats) == (0 if case == "disappeared" else attempts)
    if version is not None:
        assert version.is_current()
    source = None if case == "missing-source" else "source"
    destination = (None if case in ("missing-destination", "disappeared") else
                   "source" if case == "equal-content" else "different")
    assert transfer == policy.should_transfer(source, destination)
    assert (version is not None and local_value == remote_value) == (
        case == "equal-content" and policy != FileSyncPolicy.ALWAYS
    )


@pytest.mark.parametrize("request_digests", [False, True])
@pytest.mark.parametrize("shared_source", [False, True])
def test_changed_inputs_recheck_new_content_matches_in_one_batch(
        tmp_path, monkeypatch, request_digests, shared_source):
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    entries = {}
    for name in ("one", "two"):
        source, target = local / ("shared" if shared_source else name), remote / name
        source.write_text("different size")
        target.write_text("same")
        entries[str(target)] = FileEntry(source, target)
    calls = []
    local_reads = []
    local_stat = file_session_module._local_stat
    sources = dict.fromkeys(entry.local_path for entry in entries.values())

    def observe_local(path, **kwargs):
        local_reads.append(path)
        return local_stat(path, **kwargs)

    def observe(target, paths, *, digest=False):
        calls.append((list(paths), digest))
        result = query_target_files(LocalTarget(), paths, digest=digest)
        if len(calls) == 1:
            for path in sources:
                from pathlib import Path
                Path(path).write_text("same")
        return result

    def unexpected_upload(*args, **kwargs):
        pytest.fail("Identical inputs must be retained")

    monkeypatch.setattr(transport, "query_target_files", observe)
    monkeypatch.setattr(transport, "put_files", unexpected_upload)
    monkeypatch.setattr(file_session_module, "_local_stat", observe_local)
    session = file_fixture(SshTarget("cluster"),
                          FileManifest(mapping=FileMapping(tmp_path, tmp_path)))
    digests = dict.fromkeys(entries) if request_digests else {}
    original_entries = entries.copy()
    file_session_module._stage_regular_inputs(session.target, session.files, entries, digests)
    assert entries == original_entries
    assert calls == [(list(entries), dict.fromkeys(entries, len("different size"))),
                     (list(entries), True)]
    assert local_reads == list(sources) * 3
    assert digests == {item["path"]: item["digest"] for item in query_target_files(LocalTarget(), list(entries), digest=True)}


@pytest.mark.parametrize("required", [False, True])
def test_changed_input_disappearing_during_query_is_not_uploaded(tmp_path, monkeypatch, required):
    source, remote = tmp_path / "source", tmp_path / "remote"
    source.write_text("local")
    entry = FileEntry(source, remote, optional=not required)

    def observe(target, paths, *, digest=False):
        result = query_target_files(LocalTarget(), paths, digest=digest)
        source.unlink()
        return result

    def unexpected_upload(*args, **kwargs):
        pytest.fail("A disappeared input cannot be uploaded")

    monkeypatch.setattr(transport, "query_target_files", observe)
    monkeypatch.setattr(transport, "put_files", unexpected_upload)
    session = file_fixture(SshTarget("cluster"),
                          FileManifest(mapping=FileMapping(tmp_path, tmp_path)))
    plan = {str(remote): entry}
    if required:
        with pytest.raises(FileNotFoundError, match="neither locally nor remotely"):
            file_session_module._stage_regular_inputs(session.target, session.files, plan, {})
        assert plan == {str(remote): entry}
    else:
        digests = {str(remote): None}
        file_session_module._stage_regular_inputs(session.target, session.files, plan, digests)
        assert not plan
        assert not digests


def test_input_comparison_retries_unstable_local_content(tmp_path, monkeypatch):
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

    def upload(target, pairs, *, source_directory, destination_directory, digest):
        assert pairs == [(str(local), str(remote))]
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
    assert len(reads) == 2
    assert remote.read_text() == "different"
    assert digests == {str(remote): original(remote)}


def test_always_inputs_observe_only_unavailable_optional_sources(tmp_path, monkeypatch):
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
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

    def upload(target, pairs, *, source_directory, destination_directory, digest):
        calls.append(("upload", pairs, digest))
        return {destination: "new-digest" for _, destination in pairs}

    monkeypatch.setattr(transport, "query_target_files", observe)
    monkeypatch.setattr(transport, "put_files", upload)
    session = file_fixture(SshTarget("cluster"),
                          FileManifest(mapping=FileMapping(local, remote), input_sync="always"))
    digests = dict.fromkeys(group)
    original_group = group.copy()
    file_session_module._stage_regular_inputs(session.target, session.files, group, digests)
    retained = str(remote / "retained")
    absent = str(remote / "missing")
    destinations = [str(remote / name) for name in ("one", "two")]
    assert calls == [
        ("query", [retained, absent], True),
        ("upload", [(str(local / name), str(remote / name)) for name in ("one", "two")],
         destinations),
    ]
    assert group == {path: entry for path, entry in original_group.items() if path != absent}
    assert digests == {retained: query_target_files(LocalTarget(), [retained], digest=True)[0]["digest"],
                       **dict.fromkeys(destinations, "new-digest")}


@pytest.mark.parametrize("policy", [FileSyncPolicy.ALWAYS, FileSyncPolicy.CHANGED, FileSyncPolicy.MISSING])
@pytest.mark.parametrize("remote_kind", ["missing", "directory", "empty"])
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
        assert digests == {path: query_target_files(LocalTarget(), [path], digest=True)[0]["digest"]}
    else:
        assert not plan
        assert not digests


@pytest.mark.parametrize("policy", [FileSyncPolicy.ALWAYS, FileSyncPolicy.CHANGED, FileSyncPolicy.MISSING])
@pytest.mark.parametrize("explicit_required", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_input_materialization_combines_member_requiredness(tmp_path, policy, explicit_required, reverse):
    from kkrunner.files.manifest import FileMapping
    from kkrunner.runs.model import WorkingDirectory
    from .test_remote import _OperationLoopbackTransport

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
    files = FileManifest(inputs=InputFiles(declarations), mapping=mapping, input_sync=policy)
    session = file_fixture(_OperationLoopbackTransport(), files)
    plan, inputs = file_session_module._resolve_inputs(session.target, files)

    assert set(plan) == inputs == {str(remote / "tree"), str(remote / "tree" / "common"),
                                   str(remote / "tree" / "remote-only")}
    assert not plan[str(remote / "tree")].optional
    assert not plan[str(remote / "tree" / "common")].optional
    retained = plan[explicit.remote_path]
    assert retained.optional == (policy == FileSyncPolicy.ALWAYS and not explicit_required)
    assert retained.write
    assert retained.kind == "file"


def test_input_pattern_uses_recorded_target_namespace_once(tmp_path, monkeypatch):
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
    files = FileManifest(inputs=InputFiles(declarations), mapping=FileMapping(local, remote))
    session = file_fixture(SshTarget("cluster"), files)
    mapped = []
    original = FileMapping.map_remote

    def observe(mapping, path):
        mapped.append(path)
        return original(mapping, path)

    monkeypatch.setattr(FileMapping, "map_remote", observe)
    plan, inputs = file_session_module._resolve_inputs(session.target, files)
    target = str(remote / member.name)
    assert mapped == [str(target_pattern)]
    assert list(plan) == [target]
    assert inputs == {target}
    assert plan[target].local_path == str(member)
    assert not plan[target].optional
    assert plan[target].write


def test_remote_input_capture_uses_each_target_receipt(tmp_path):
    from .test_remote import _OperationLoopbackTransport

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    source = local / "source"
    first, second, cache = (str(remote / name) for name in ("first", "second", "cache"))
    for name in ("first", "second", "cache"):
        (remote / name).write_text(name)
    plan = {first: FileEntry(source, first),
            second: FileEntry(source, second),
            cache: FileEntry(local / "cache", cache)}
    files = FileManifest(inputs=InputFiles((plan[first], plan[second])), mapping=FileMapping(local, remote),
                         input_sync="missing")
    calls = []

    class Target(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            calls.append(operation.function)
            return super().call(operation, *args, **kwargs)

    session = file_fixture(Target(), files)
    captured = file_session_module._materialize_inputs(session.target, files, plan, {first, second}, sync=False)
    assert calls == [query_files]
    assert [entry.remote_path for entry in captured.inputs.entries] == [first, second]
    assert [entry.version.digest for entry in captured.inputs.entries] == [
        item["digest"] for item in query_target_files(LocalTarget(), [first, second], digest=True)
    ]
    assert all(entry.availability_state == "available" for entry in captured.inputs.entries)
    assert list(plan) == [first, second, cache]


@pytest.mark.parametrize("with_cache", [False, True])
@pytest.mark.parametrize("digest_inputs", [False, True])
def test_remote_input_capture_with_never_removes_absent_members_from_the_plan(tmp_path, with_cache, digest_inputs):
    from kkrunner.files.manifest import OutputFiles
    from .test_remote import _OperationLoopbackTransport

    local, remote = tmp_path / "local", tmp_path / "remote"

    remote.mkdir()
    (remote / "present").write_text("data")
    (remote / "cache").write_text("cache data")
    plan = {str(remote / name): FileEntry(local / name, remote / name)
            for name in ("present", "missing", "cache")}
    present, missing, cache = plan
    files = FileManifest(inputs=InputFiles((plan[present], plan[missing])),
                         outputs=OutputFiles(caches=(plan[cache],) if with_cache else ()),
                         mapping=FileMapping(local, remote), input_sync="never")
    calls = []

    class Target(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            calls.append((args, kwargs))
            return super().call(operation, *args, **kwargs)

    session = file_fixture(Target(), files)
    captured = file_session_module._materialize_inputs(session.target,
        files, plan, {present, missing}, sync=False, digest_inputs=digest_inputs,
    )
    assert len(calls) == 1
    assert list(plan) == [present, cache]
    member, = captured.inputs.entries
    assert member.remote_path == present
    if digest_inputs:
        assert member.version.digest == query_target_files(LocalTarget(), [present], digest=True)[0]["digest"]
    else:
        assert member.version is None
    if with_cache:
        assert dict(captured.outputs.cache_baselines) == {cache: tuple(query_target_files(LocalTarget(), [cache])[0]["fingerprint"])}
    else:
        assert captured.outputs.caches == ()


@pytest.mark.parametrize("error_type", [OSError, KeyboardInterrupt])
def test_collection_returns_verified_receipts_after_partial_transfer(tmp_path, monkeypatch, error_type):
    from kkrunner.execution import ExecutionStatus, RunState
    from kkrunner.files.manifest import OutputFiles
    from kkrunner.files.versions import FileVersion
    from .test_remote import _OperationLoopbackTransport

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    entries = tuple(FileEntry(local / name, remote / name, availability_state="pending")
                    for name in ("first", "second"))
    from pathlib import Path

    for entry in entries:
        Path(entry.remote_path).write_text(entry.remote_path)
    files = FileManifest(outputs=OutputFiles(entries, materialized=True), mapping=FileMapping(local, remote),
                         output_sync="always")
    failure = error_type("partial transfer")

    def get_files(target, pairs, *, results, **kwargs):
        source, destination = pairs[0]
        Path(destination).write_bytes(Path(source).read_bytes())
        results[destination] = FileVersion.capture(destination, require_digest=True)
        raise failure

    monkeypatch.setattr(transport, "get_files", get_files)
    result, error = file_session_module.collect_results(
        _OperationLoopbackTransport(), files, ExecutionStatus(RunState.FINISHED, return_code=0),
        sync=False,
    )
    assert error is failure
    assert result.outputs.captured_at is None
    assert result.outputs.entries[0].availability_state == "available"
    assert result.outputs.entries[0].version.is_current()
    assert result.outputs.entries[1].availability_state == (
        "failed" if error_type is OSError else "pending"
    )
    assert result.outputs.entries[1].version is None
    assert files.outputs.entries[0].availability_state == "pending"


@pytest.mark.parametrize("overwrite", [False, True])
def test_materialized_download_shares_aliases_and_partial_receipts(
        tmp_path, monkeypatch, overwrite):
    from kkrunner.client.file_access import (
        download_result_files, plan_result_downloads,
    )
    from kkrunner.files.versions import FileVersion

    local, remote = tmp_path / "local", tmp_path / "remote"
    (local / "actual").mkdir(parents=True)
    (local / "alias").symlink_to(local / "actual", target_is_directory=True)
    remote.mkdir()
    first = str(local / "actual" / "result[1]")
    alias = str(local / "alias" / "result[1]")
    second = str(local / "second")
    source = str(remote / "result[1]")
    requests = {first: source, alias: source, second: str(remote / "second")}
    mapping = FileMapping(local, remote)
    version = FileVersion(first, None, "a" * 64)
    transfers, errors = plan_result_downloads(
        mapping, requests, {alias: FileVersion(alias, None, version.digest)}, overwrite=overwrite,
    )
    assert not errors
    failure = OSError("interrupted batch")

    def get_files(target, pairs, *, results, expected_digests, digest, **kwargs):
        assert pairs == [(source, first), (str(remote / "second"), second)]
        assert expected_digests == {first: version.digest}
        assert kwargs["overwrite"] is overwrite
        assert kwargs["best_effort"] is not overwrite
        results[first] = version
        raise failure

    monkeypatch.setattr(transport, "get_files", get_files)
    results = {}

    def mark(path, state, message=None, *, version=None):
        results[path] = state, message, version

    from contextlib import nullcontext

    with (pytest.raises(OSError) if overwrite else nullcontext()) as exc:
        download_result_files(
            object(), transfers, source_directory=remote, destination_directory=local,
            overwrite=overwrite, best_effort=not overwrite, mark=mark,
        )
    if overwrite:
        assert exc.value is failure
        assert second not in results
    else:
        assert results.pop(second) == ("failed", str(failure), None)
    assert results == {first: ("available", None, version), alias: ("available", None, version)}


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("changed", [False, True])
def test_shared_download_checks_alias_digest_before_publication(tmp_path, overwrite, changed):
    from contextlib import nullcontext
    from kkrunner.client.file_access import download_result_files, plan_result_downloads
    from kkrunner.files.versions import FileVersion
    from .test_remote import _OperationLoopbackTransport

    local, remote = tmp_path / "local", tmp_path / "remote"
    (local / "actual").mkdir(parents=True)
    (local / "alias").symlink_to(local / "actual", target_is_directory=True)
    remote.mkdir()
    first = local / "actual" / "result[1]"
    alias = local / "alias" / first.name
    second = local / "second"
    alias.write_text("original")
    version = FileVersion.capture(alias, require_digest=True)
    alias.unlink()
    source = remote / first.name
    source.write_text("changed" if changed else "original")
    (remote / second.name).write_text("independent")
    requests = {str(first): str(source), str(alias): str(source),
                str(second): str(remote / second.name)}
    mapping = FileMapping(local, remote)
    transfers, errors = plan_result_downloads(
        mapping, requests, {str(alias): version}, overwrite=overwrite,
    )
    assert not errors
    results = {}

    def mark(path, state, message=None, *, version=None):
        results[path] = state, message, version

    with (pytest.raises(OSError, match="overwritten") if overwrite and changed else nullcontext()):
        download_result_files(
            _OperationLoopbackTransport(), transfers,
            source_directory=remote, destination_directory=local,
            overwrite=overwrite, best_effort=not overwrite, mark=mark,
            digest=False,
        )

    assert second.read_text() == "independent"
    assert results[str(second)][0] == "available"
    assert results[str(second)][2].digest is None
    if changed:
        assert not first.exists() and not alias.exists()
        if overwrite:
            assert str(first) not in results and str(alias) not in results
        else:
            assert results[str(first)] == results[str(alias)]
            assert results[str(alias)][0] == "failed"
            assert "overwritten" in results[str(alias)][1]
    else:
        assert first.read_text() == "original"
        assert results[str(first)] == results[str(alias)]
        assert results[str(alias)][2].digest == version.digest


@pytest.mark.parametrize("aliases", [False, True])
def test_collection_observes_one_source_and_publishes_all_destinations(tmp_path, monkeypatch, aliases):
    from pathlib import Path
    from kkrunner.execution import ExecutionStatus, RunState
    from kkrunner.files.manifest import OutputFiles
    from .test_remote import _OperationLoopbackTransport

    local, remote = tmp_path / "local", tmp_path / "remote"
    (local / "actual").mkdir(parents=True)
    remote.mkdir()
    second_dir = local / "alias"
    if aliases:
        second_dir.symlink_to(local / "actual", target_is_directory=True)
    else:
        second_dir.mkdir()
    source = remote / "file[1]"
    source.write_text("result")
    first = local / "actual" / source.name
    second = second_dir / source.name
    files = FileManifest(
        outputs=OutputFiles(tuple(FileEntry(path, source) for path in (first, second)), materialized=True),
        mapping=FileMapping(local, remote), output_sync="always",
    )
    original = transport.query_target_files
    calls = []

    def observe(target, paths, **kwargs):
        calls.append(tuple(paths))
        return original(target, paths, **kwargs)

    receipts = {}
    original_download = transport.get_files

    def download(*args, **kwargs):
        result = original_download(*args, **kwargs)
        receipts.update(result)
        return result

    monkeypatch.setattr(transport, "query_target_files", observe)
    monkeypatch.setattr(transport, "get_files", download)
    collected, error = file_session_module.collect_results(
        _OperationLoopbackTransport(), files, ExecutionStatus(RunState.FINISHED, return_code=0),
        sync=False,
    )
    assert error is None
    assert calls == [(str(source),)]
    for entry in collected.outputs.entries:
        assert entry.availability_state == "available"
        assert entry.version.is_current()
        assert entry.version.path == Path(entry.local_path)
        assert Path(entry.local_path).read_text() == "result"
        if entry.local_path in receipts:
            assert entry.version is receipts[entry.local_path]
    assert set(receipts) == ({str(first)} if aliases else {str(first), str(second)})
