"""Portable file service contracts and real CLI round trips."""

from tests._helpers import execution_configuration

import kkrunner.client.file_session as file_session_module
from ._helpers import attached_file_fixture
from ._helpers import mapped_file_session, discover_and_collect

import asyncio
import errno
import hashlib
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from kkrunner.files import FileFingerprint, queries
from kkrunner.files.transport import query_target_files
from kkrunner.targets import LocalTarget

from .test_transport import _LoopbackSshTransport


def _matching_paths(target, sources, root):
    from kkrunner.targets.contracts import Operation

    sources = (sources,) if isinstance(sources, str) else sources
    groups = target.call(Operation.standalone(queries.discover_members),
                         [(source, "pattern") for source in sources], root=str(root))
    return tuple(sorted({path for group in groups for path, _ in group}))


def test_directory_members_covers_dotfiles_and_empty_directories(tmp_path):
    root = tmp_path / "tree"
    (root / "nested" / "empty").mkdir(parents=True)
    (root / "nested" / ".hidden").write_bytes(b"secret")
    (root / "plain").write_bytes(b"visible")
    assert set(map(tuple, queries.directory_members([str(root)])[str(root)])) == {
        (str(root), "directory"),
        (str(root / "nested"), "directory"),
        (str(root / "nested" / "empty"), "directory"),
        (str(root / "nested" / ".hidden"), "file"),
        (str(root / "plain"), "file"),
    }
    (root / "nested" / "alias").symlink_to(root / "plain")
    with pytest.raises(ValueError, match="Invalid directory member"):
        queries.directory_members([str(root)])


def test_directory_members_rejects_non_directory_roots(tmp_path):
    directory = tmp_path / "tree"
    directory.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(directory, target_is_directory=True)
    file = tmp_path / "file"
    file.touch()
    missing = tmp_path / "missing"
    broken = tmp_path / "broken"
    broken.symlink_to(missing)
    assert queries.directory_members([str(missing)]) == {str(missing): []}
    for root in (alias, file, broken):
        with pytest.raises(ValueError, match="not a directory"):
            queries.directory_members([str(root)])


@pytest.mark.parametrize("error_number", [errno.EACCES, errno.EIO])
@pytest.mark.parametrize("at_root", [True, False])
def test_directory_members_propagates_read_failure(tmp_path, monkeypatch, error_number, at_root):
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "data").write_bytes(b"content")
    scandir = os.scandir

    def failing_scandir(path):
        if os.fspath(path) == str(nested):
            raise OSError(error_number, "cannot read nested directory", str(nested))
        return scandir(path)

    if at_root:
        from pathlib import Path

        lstat = Path.lstat

        def failing_lstat(path, *args, **kwargs):
            if path == tmp_path:
                raise OSError(error_number, "cannot inspect directory", str(tmp_path))
            return lstat(path, *args, **kwargs)

        monkeypatch.setattr(Path, "lstat", failing_lstat)
    else:
        monkeypatch.setattr(os, "scandir", failing_scandir)
    with pytest.raises(OSError) as error:
        queries.directory_members([str(tmp_path)])
    assert error.value.errno == error_number


def test_directory_members_observe_each_exact_path_once(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    missing = tmp_path / "missing"
    paths = (str(first), str(missing), str(second))
    observed = []
    original = queries.directory_entries

    def observe(path):
        observed.append(str(path))
        return original(path)

    monkeypatch.setattr(queries, "directory_entries", observe)
    result = queries.directory_members(iter((*paths, paths[0], paths[1])))
    assert list(result) == list(paths)
    assert observed == [str(first), str(second)]


@pytest.mark.parametrize("inner_first", [False, True])
def test_overlapping_directory_members_walk_outer_tree_once(tmp_path, monkeypatch, inner_first):
    outer = tmp_path / "outer"
    inner = outer / "nested"
    empty = inner / "empty"
    empty.mkdir(parents=True)
    (inner / ".hidden").write_text("data")
    (outer / "other").write_text("outside inner")
    missing = inner / "missing"
    walks = []
    original = queries.directory_entries

    def observe(path):
        walks.append(path)
        yield from original(path)

    monkeypatch.setattr(queries, "directory_entries", observe)
    paths = [inner, outer] if inner_first else [outer, inner]
    paths.extend([empty, missing, inner])
    result = queries.directory_members(map(str, paths), root=tmp_path)
    assert list(result) == list(dict.fromkeys(map(str, paths)))
    assert walks == [outer]
    assert result[str(inner)] == [
        (str(member), kind) for member, kind in (
            (inner, "directory"), (inner / ".hidden", "file"), (empty, "directory")
        )
    ]
    assert result[str(empty)] == [(str(empty), "directory")]
    assert result[str(missing)] == []
    assert (str(outer / "other"), "file") in result[str(outer)]


def test_overlapping_directory_members_reject_wrong_kind(tmp_path):
    outer = tmp_path / "outer"
    outer.mkdir()
    member = outer / "file"
    member.write_text("data")
    with pytest.raises(ValueError, match="not a directory"):
        queries.directory_members([str(member), str(outer)])
    with pytest.raises(NotADirectoryError):
        queries.directory_members([str(member / "nested"), str(outer)])


def test_directory_members_portable_over_ssh(tmp_path):
    from kkrunner.targets.contracts import Operation

    directory = tmp_path / "tree"
    directory.mkdir()
    (directory / ".hidden").write_bytes(b"data")
    paths = [str(directory)]
    observed = asyncio.run(
        _LoopbackSshTransport().call_async(Operation.standalone(queries.directory_members), paths)
    )
    native = queries.directory_members(paths)
    assert {path: list(map(tuple, members)) for path, members in observed.items()} == native


@pytest.mark.parametrize("change", ("resize", "replace", "disappear"))
def test_digest_query_does_not_publish_mixed_file_observations(tmp_path, monkeypatch, change):
    path = tmp_path / "input.dat"
    path.write_bytes(b"old")
    original = queries.open_regular_file

    def changed_during_hash(source, **kwargs):
        opened = original(source, **kwargs)
        if change == "resize":
            path.write_bytes(b"new contents")
        elif change == "replace":
            info = path.stat()
            replacement = tmp_path / "replacement"
            replacement.write_bytes(b"new")
            os.utime(replacement, ns=(info.st_atime_ns, info.st_mtime_ns))
            replacement.replace(path)
        else:
            path.unlink()
        return opened

    monkeypatch.setattr(queries, "open_regular_file", changed_during_hash)
    reply, = queries.query_files([str(path)], digest=True)
    assert "digest" not in reply
    if change == "disappear":
        assert reply["status"] == "missing"
    else:
        assert reply["status"] == "error"
        with pytest.raises(OSError, match="changed while observing") as error:
            queries.checked_files([reply])
        assert error.value.errno == errno.EAGAIN


@pytest.mark.parametrize("operation", ["capture", "state", "query", "digest"])
def test_digest_cannot_describe_an_unrelated_opened_file(tmp_path, monkeypatch, operation):
    from kkrunner.files.versions import FileState, FileVersion, FileVersionCaptureError
    from dataclasses import replace

    path, other = tmp_path / "original", tmp_path / "other"
    path.write_bytes(b"old")
    other.write_bytes(b"new")
    captured = FileVersion.capture(path, require_digest=True)
    original_open = os.open

    def substituted(name, flags, *args, **kwargs):
        if os.fspath(name) == str(path):
            name = other
        return original_open(name, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", substituted)
    if operation == "capture":
        with pytest.raises(FileVersionCaptureError, match="stable contents"):
            FileVersion.capture(path, require_digest=True)
        assert not FileVersion.capture(path).available
    elif operation == "state":
        assert replace(captured, fingerprint=None).state(path) is FileState.OVERWRITTEN
    elif operation == "query":
        reply, = queries.query_files([str(path)], digest=True)
        assert reply["status"] == "error"
        assert reply["error"]["errno"] == errno.EAGAIN
        assert "digest" not in reply
    else:
        with pytest.raises(OSError) as exc:
            queries.file_digest(path)
        assert exc.value.errno == errno.EAGAIN


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX FIFOs")
@pytest.mark.parametrize("operation", ["query", "archive", "snapshot"])
def test_open_regular_file_rejects_fifo_substitution_without_blocking(tmp_path, monkeypatch, operation):
    from io import BytesIO
    from kkrunner.files.snapshots import stream_snapshot
    from kkrunner.files.transfer import send_archive

    path = tmp_path / "source"
    path.write_bytes(b"regular")
    original_open = os.open

    def replace_before_open(name, flags, *args, **kwargs):
        if os.fsdecode(name) == str(path):
            assert flags & os.O_NONBLOCK
            path.unlink()
            os.mkfifo(path)
        return original_open(name, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", replace_before_open)
    if operation == "query":
        reply, = queries.query_files([str(path)], digest=True)
        assert reply["status"] == "error" and "digest" not in reply
        assert reply["error"]["errno"] == errno.EINVAL
    else:
        with pytest.raises(ValueError, match="not a regular file"):
            if operation == "archive":
                send_archive(tmp_path, stream=BytesIO(), files={"source": "source"})
            else:
                stream_snapshot(path, stream=BytesIO())


def test_literal_query_observes_repeated_paths_once(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "[literal]*"
    missing, denied = tmp_path / "missing", tmp_path / "denied"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    paths = tuple(map(str, (first, missing, second, first, missing, denied, denied)))
    open_file, stat_file = queries.open_regular_file, os.stat
    calls, stats = [], []

    def observe(path, **kwargs):
        calls.append(path)
        return open_file(path, **kwargs)

    def inspect(path, *args, **kwargs):
        path = os.fspath(path)
        if path in paths:
            stats.append(path)
        if path == str(denied):
            raise PermissionError(errno.EACCES, "denied", path)
        return stat_file(path, *args, **kwargs)

    monkeypatch.setattr(queries, "open_regular_file", observe)
    monkeypatch.setattr(queries.os, "stat", inspect)
    def sources():
        yield paths[0]
        # Literal requests do not need a separate materialized path list.
        assert calls == [str(first)]
        yield from paths[1:]

    results = queries.query_files(sources(), digest=True)
    assert [item["path"] for item in results] == list(dict.fromkeys(paths))
    assert calls == [str(first), str(second)]
    assert stats == list(map(str, (first, first, missing, second, second, denied)))
    assert results[1] == {"path": str(missing), "status": "missing"}
    assert results[3]["status"] == "error"
    assert results[3]["error"]["errno"] == errno.EACCES
    assert results[2]["digest"] == queries.file_digest(second)


def test_batch_metadata_missing_types_and_nanoseconds(tmp_path):
    regular = tmp_path / "file"
    regular.write_bytes(b"contents")
    os.utime(regular, ns=(1729000000123456789, 1729000000123456789))
    alias = tmp_path / "alias"
    alias.symlink_to(regular)
    broken = tmp_path / "broken"
    broken.symlink_to(tmp_path / "missing")
    paths = [regular, tmp_path, alias, broken, tmp_path / "missing"]
    results = queries.query_files(paths, digest=True)
    assert [item["path"] for item in results] == list(map(str, paths))
    assert results[0] == {
        "path": str(regular),
        "status": "ok",
        "fingerprint": list(queries.stat_identity(regular.stat())),
        "digest": hashlib.sha256(b"contents").hexdigest(),
    }
    assert results[0]["fingerprint"][3:5] == [8, regular.stat().st_mtime_ns]
    assert stat.S_ISDIR(results[1]["fingerprint"][2])
    assert stat.S_ISREG(results[2]["fingerprint"][2])  # stat follows links
    assert results[3:] == [{"path": str(path), "status": "missing"} for path in paths[3:]]
    assert queries.query_files([]) == []


@pytest.mark.parametrize("error_number", [errno.EACCES, errno.EIO, errno.ENOTDIR])
def test_batch_keeps_errors_separate_from_missing(tmp_path, monkeypatch, error_number):
    original = os.stat
    bad = str(tmp_path / "bad")

    def failing_stat(path, *args, **kwargs):
        if path == bad:
            raise OSError(error_number, "query failed", path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(queries.os, "stat", failing_stat)
    results = queries.query_files([bad, str(tmp_path / "missing")])
    assert results[0]["status"] == "error"
    assert results[0]["error"]["errno"] == error_number
    assert results[1]["status"] == "missing"
    with pytest.raises(OSError) as error:
        queries.checked_files(results)
    assert error.value.errno == error_number


@pytest.mark.parametrize("factory", [LocalTarget, _LoopbackSshTransport])
def test_query_batch_and_discovery_unusual_names(tmp_path, factory):
    names = ["a b.dat", "tab\tline\nquote'\".dat", "-option.dat", "žluťoučký.dat", "[literal]*.dat"]
    paths = [tmp_path / name for name in names]
    for path in paths:
        path.write_bytes(b"data")
    (tmp_path / ".hidden.dat").write_bytes(b"hidden")
    (tmp_path / "directory.dat").mkdir()
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "deep.dat").write_bytes(b"deep")

    def check():
        transport = factory()
        results = query_target_files(transport, paths)
        assert [item["path"] for item in results] == list(map(str, paths))
        assert all(item["status"] == "ok" and item["fingerprint"].size == 4 for item in results)
        for source in (paths[0], str(paths[0]), os.fsencode(paths[0])):
            assert query_target_files(transport, source) == results[:1]
        assert query_target_files(transport, iter(paths)) == results
        matches = _matching_paths(transport, ["**/*.dat", "a b.dat", "absent*.dat"], tmp_path)
        assert matches == tuple(sorted(map(str, [*paths, tmp_path / "nested" / "deep.dat"])))
        assert _matching_paths(transport, ["missing", "empty*.dat"], tmp_path) == ()
        missing, directory, regular = query_target_files(
            transport, [tmp_path / "missing", tmp_path / "directory.dat", paths[0]], digest=True,
        )
        assert missing["status"] == "missing" and "digest" not in missing
        assert stat.S_ISDIR(directory["fingerprint"].mode) and "digest" not in directory
        assert isinstance(regular["fingerprint"], FileFingerprint)
        assert regular["fingerprint"] == FileFingerprint.from_stat(paths[0].stat())
        assert regular["digest"] == hashlib.sha256(b"data").hexdigest()

    check()


def test_ssh_combines_globs_and_metadata_in_one_request(tmp_path):
    for name in ("one.dat", "two.dat", "third.txt"):
        (tmp_path / name).write_text(name)
    calls = []

    class Observed(_LoopbackSshTransport):
        def _command(self, argv, cwd=None):
            calls.append(tuple(argv))
            return super()._command(argv, cwd)

    from kkrunner.targets.contracts import Operation

    groups, evidence = Observed().call(Operation.standalone(queries.discover_members),
                                      [("*.dat", "pattern"), ("*.txt", "pattern")],
                                      root=str(tmp_path), digest={})
    assert {path for group in groups for path, _ in group} == set(evidence)
    assert len(evidence) == 3
    assert all(tuple(signature) == queries.stat_identity(os.stat(path))
               for path, (signature, digest) in evidence.items() if digest is None)
    assert len(calls) == 1
    assert calls[0][1] == "-c"
    from kkrunner.targets.implementations.ssh.source import portable_bundle
    symbol, _ = portable_bundle(queries.discover_members)
    assert f"def {symbol}(" in calls[0][2]


@pytest.mark.parametrize("factory", [LocalTarget, _LoopbackSshTransport])
def test_discovery_confines_paths_and_symlinks(tmp_path, factory):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_bytes(b"secret")
    (root / "alias").symlink_to(outside)
    for pattern in ("../outside", str(outside), "a/../../outside", "alias", "ali*"):
        with pytest.raises((ValueError, subprocess.CalledProcessError)):
            _matching_paths(factory(), pattern, root)


def test_ssh_single_file_transfer_preserves_nanoseconds_and_atomic_publication(tmp_path):
    source = tmp_path / "-source\nwith ' quotes"
    source.write_bytes(b"payload")
    os.utime(source, ns=(1729000000123456789, 1729000000123456789))
    remote = tmp_path / "remote" / "target"
    destination = tmp_path / "downloaded"

    def check():
        transport = _LoopbackSshTransport()
        from kkrunner.files.transport import get_files, put_files
        put_files(transport, [(source.name, remote.name)], source.parent, remote.parent)
        assert remote.read_bytes() == source.read_bytes()
        assert remote.stat().st_mtime_ns == source.stat().st_mtime_ns
        get_files(transport, [(remote.name, destination.name)], remote.parent, destination.parent)
        assert destination.read_bytes() == source.read_bytes()
        assert destination.stat().st_mtime_ns == source.stat().st_mtime_ns
        received, = query_target_files(transport, [remote], digest=True)
        assert received["digest"] == hashlib.sha256(b"payload").hexdigest()
        assert not list(remote.parent.glob(".*.tmp"))

    check()


def test_special_file_metadata_does_not_open_fifo(tmp_path):
    if not hasattr(os, "mkfifo"):
        pytest.skip("FIFOs unavailable")
    path = tmp_path / "fifo"
    os.mkfifo(path)
    assert stat.S_ISFIFO(path.stat().st_mode)
    item, = queries.query_files([path], digest=True)
    assert stat.S_ISFIFO(item["fingerprint"][2]) and "digest" not in item


def test_remote_discovery_preserves_symlinked_root_namespace(tmp_path):
    """macOS /tmp and /var aliases must stay inside the client's mapping."""
    real = tmp_path / "real"
    real.mkdir()
    (real / "file.dat").write_bytes(b"payload")
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    destination = tmp_path / "downloaded"

    def check():
        transport = _LoopbackSshTransport()
        assert _matching_paths(transport, "*.dat", alias) == (str(alias / "file.dat"),)
        from kkrunner.files.transport import get_files
        transfers = get_files(transport, "file.dat", alias, destination)
        version = transfers[str(destination / "file.dat")]
        assert version.digest == hashlib.sha256(b"payload").hexdigest()
        assert version.is_current(destination / "file.dat")
        assert (destination / "file.dat").read_bytes() == b"payload"

    check()


def test_cache_preparation_batches_patterns_and_exact_metadata(tmp_path):
    from kkrunner import ExecutionSpec

    from kkrunner.files import FileMapping

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    for name in ("one.pot", "two.pot", "three.cache", "exact"):
        (remote / name).write_bytes(b"cache")
    calls = []

    class Observed(LocalTarget):
        is_local = False
        supports_file_transfer = True

        def call(self, operation, *args, **kwargs):
            if operation.resolve() is queries.discover_members:
                calls.append((tuple(map(tuple, args[0])), kwargs["root"]))
                assert kwargs["digest"] == {}
            return super().call(operation, *args, **kwargs)

    client = execution_configuration(target=Observed())
    spec = ExecutionSpec.from_declarations(
        argv=("unused",),
        directory=local,
        cache_files=("*.pot", "*.cache", "exact", "missing"),
        mapping=FileMapping(local_root=local, remote_root=remote),
        input_sync="never",
    )
    staging_directory, files = mapped_file_session(client, spec)
    # Patterns need local candidates for input staging even under NEVER.
    for name in ("one.pot", "two.pot", "three.cache"):
        (local / name).write_bytes(b"cache")
    _, staged_files = file_session_module.prepare_submission(files.target, files.files, staging_directory, spec=spec)
    caches = dict(staged_files.outputs.cache_baselines)
    assert calls == [
        (tuple((str(remote / name), kind) for name, kind in
               (("*.pot", "pattern"), ("*.cache", "pattern"), ("exact", "file"), ("missing", "file"))),
         str(remote)),
    ]
    assert caches == {
        str(remote / "exact"): queries.stat_identity((remote / "exact").stat()),
        **{str(remote / name): queries.stat_identity((remote / name).stat())
           for name in ("one.pot", "two.pot", "three.cache")},
    }


def test_final_cache_discovery_does_not_hash_contents(tmp_path):
    from pathlib import Path
    from kkrunner import ExecutionSpec, RunState, FileSpec

    from kkrunner.files import FileMapping
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    names = ("one.pot", "two.pot", "three.cache", "exact")
    for name in names:
        (remote / name).write_text(name)
    (remote / "tree").mkdir()
    (remote / "tree" / "data").write_text("directory")
    calls = []

    class Observed(LocalTarget):
        is_local = False
        supports_file_transfer = True

        def call(self, operation, *args, **kwargs):
            if operation.resolve() is queries.query_files:
                calls.append((tuple(args[0]), kwargs.get("root"), kwargs.get("digest", False)))
            elif operation.resolve() is queries.discover_members:
                calls.append((tuple(args[0]), kwargs["root"], False))
            return super().call(operation, *args, **kwargs)

    client = execution_configuration(target=Observed())
    spec = ExecutionSpec.from_declarations(
        argv=("unused",),
        directory=local,
        cache_files=("*.pot", "*.cache", "exact", "missing", FileSpec("tree", kind="directory")),
        mapping=FileMapping(local_root=local, remote_root=remote),
        input_sync="never",
        output_sync="never",
    )
    staging_directory, session = mapped_file_session(client, spec)
    _, staged_files = file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec)
    session = attached_file_fixture(session.target, staged_files)
    calls.clear()
    files = discover_and_collect(session, ExecutionStatus(RunState.FINISHED, return_code=0))
    assert set(names) <= {Path(cache.remote_path).name
                          for cache in files.outputs.caches if cache.remote_path is not None}
    # Discovery freezes membership without historical cache hashing.
    assert [(sources, root, digest) for sources, root, digest in calls if root is not None] == [
        (((str(remote / "*.pot"), "pattern"), (str(remote / "*.cache"), "pattern"),
          (str(remote / "tree"), "tree")), str(remote), False),
    ]
    assert not any(digest for _, _, digest in calls)



@pytest.mark.parametrize("replace_remote_tree", [False, True])
def test_missing_cache_policy_preserves_local_copies_without_remote_comparison(tmp_path, replace_remote_tree):
    from kkrunner import ExecutionSpec, RunState, FileSpec

    from kkrunner.files import FileMapping
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    names = ("exact", "member.cache")
    for root, content in ((local, "local"), (remote, "remote")):
        for name in names:
            (root / name).write_text(content)
        (root / "tree").mkdir()
        (root / "tree" / "data").write_text(content)
    calls = []

    class Observed(LocalTarget):
        is_local = False
        supports_file_transfer = True

        def call(self, operation, *args, **kwargs):
            if operation.resolve() is not queries.query_files:
                return super().call(operation, *args, **kwargs)
            sources = args[0]
            root = kwargs.get("root")
            digest = kwargs.get("digest", False)
            calls.append((tuple(sources), root, digest))
            return super().call(operation, *args, **kwargs)

    spec = ExecutionSpec.from_declarations(
        ("unused",),
        directory=local,
        cache_files=("exact", "*.cache", FileSpec("tree", kind="directory")),
        mapping=FileMapping(local_root=local, remote_root=remote),
        input_sync="never",
        output_sync="missing",
    )
    staging_directory, session = mapped_file_session(execution_configuration(target=Observed()), spec)
    _, staged_files = file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec)
    session = attached_file_fixture(session.target, staged_files)
    if replace_remote_tree:
        # A wrong-type remote directory declaration is now rejected during discovery.
        (remote / "tree" / "data").unlink()
        (remote / "tree").rmdir()
        (remote / "tree").write_text("not a directory")
    calls.clear()
    if replace_remote_tree:
        with pytest.raises(ValueError, match="not a directory"):
            discover_and_collect(session, ExecutionStatus(RunState.FINISHED, return_code=0))
        assert (local / "tree" / "data").read_text() == "local"
        return
    files = discover_and_collect(session, ExecutionStatus(RunState.FINISHED, return_code=0))
    assert all(entry.availability_state == "skipped" for _, entries in files.outputs.result_groups() for entry in entries
               if entry.kind == "file" and not entry.is_pattern())
    assert not [sources for sources, root, digest in calls if root is None and not digest]
    assert not any(digest for _, _, digest in calls)
    assert all((local / name).read_text() == "local" for name in names)
    assert (local / "tree" / "data").read_text() == "local"



@pytest.mark.parametrize("factory", [LocalTarget, _LoopbackSshTransport])
def test_discovery_treats_root_as_literal_directory(tmp_path, factory):
    import glob

    root = tmp_path / "work[1]"
    root.mkdir()
    other = tmp_path / "work1"
    other.mkdir()
    literal = root / "file[1].dat"
    literal.write_text("literal")
    (other / "file1.dat").write_text("unrelated")
    (root / "alias").symlink_to(other / "file1.dat")

    def check():
        target = factory()
        assert _matching_paths(target, str(root / "*.dat"), root) == (str(literal),)
        escaped = str(root / glob.escape(literal.name))
        assert _matching_paths(target, escaped, root) == (str(literal),)
        assert _matching_paths(target, "file1.dat", root) == ()
        with pytest.raises((ValueError, subprocess.CalledProcessError)):
            _matching_paths(target, "alias", root)

    check()


def test_local_stat_observes_regular_files_and_propagates_io_errors(tmp_path, monkeypatch):
    from kkrunner.client.file_session import _local_stat

    file = tmp_path / "file"
    file.write_bytes(b"data")
    assert _local_stat(file, regular_only=True) == file.stat()
    assert _local_stat(tmp_path, regular_only=True) is None
    assert _local_stat(tmp_path / "missing", regular_only=True) is None
    with pytest.raises(NotADirectoryError):
        _local_stat(file / "child", regular_only=True)
    assert _local_stat(file / "child") is None
    assert _local_stat(tmp_path) == tmp_path.stat()
    original = os.stat

    def stat_with_error(path, *args, **kwargs):
        if os.fspath(path) == str(file):
            raise PermissionError(errno.EACCES, "cannot inspect file", str(file))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat_with_error)
    with pytest.raises(PermissionError) as error:
        _local_stat(file, regular_only=True)
    assert error.value.errno == errno.EACCES


def test_discovery_expands_each_normalized_pattern_once(tmp_path, monkeypatch):
    import glob

    for name in ("one.dat", "two.dat", "other.txt"):
        (tmp_path / name).write_text(name)
    original = glob.glob
    expansions = []

    def observe(pattern, **kwargs):
        expansions.append(pattern)
        return original(pattern, **kwargs)

    monkeypatch.setattr(glob, "glob", observe)
    groups = queries.discover_members(
        [(path, "pattern") for path in ("two.dat", "*.dat", str(tmp_path / "*.dat"),
                                        "./*.dat", "one.*", "*.txt", "one.dat")],
        root=tmp_path,
    )
    assert list(dict.fromkeys(path for group in groups for path, _ in group)) == [
        str(tmp_path / name) for name in ("two.dat", "one.dat", "other.txt")
    ]
    assert len(expansions) == 3

    # Exact unrooted queries use the same unique membership contract.
    exact = str(tmp_path / "one.dat")
    assert [item["path"] for item in queries.query_files([exact, exact])] == [exact]


@pytest.mark.parametrize("factory", [LocalTarget, _LoopbackSshTransport])
def test_exact_query_preserves_distinct_lexical_names_in_first_seen_order(tmp_path, factory):
    source, alias, missing = (tmp_path / name for name in ("source", "alias", "missing"))
    source.write_text("data")
    alias.symlink_to(source)
    entries = query_target_files(factory(), [alias, missing, source, alias, missing], digest=True)
    assert [(item["path"], item["status"]) for item in entries] == [
        (str(alias), "ok"), (str(missing), "missing"), (str(source), "ok"),
    ]
    assert entries[0]["digest"] == entries[2]["digest"]


def test_remote_input_versions_capture_only_regular_members(tmp_path):
    from kkrunner import ExecutionSpec

    from kkrunner.files.manifest import FileEntry, FileMapping

    remote = tmp_path / "remote"
    remote.mkdir()
    for name in ("first", "second"):
        (remote / name).mkdir()
        (remote / name / "data").write_text(name)
    (remote / "input.dat").write_text("input")
    calls = []

    class Observed(_LoopbackSshTransport):
        def call(self, operation, *args, **kwargs):
            calls.append((operation.function, args))
            return super().call(operation, *args, **kwargs)

    client = execution_configuration(target=Observed())
    staging_directory, session = mapped_file_session(client, ExecutionSpec.from_declarations(
        ("unused",),directory=tmp_path, mapping=FileMapping(tmp_path, remote),
                                        input_sync="never"))
    paths = {
        str(remote / name): (str(tmp_path / name), kind)
        for name, kind in (("first", "directory"), ("first/data", "file"), ("input.dat", "file"),
                           ("missing", "directory"), ("second", "directory"), ("second/data", "file"))
    }
    plan = {remote: FileEntry(local_path=local, remote_path=remote, kind=kind)
            for remote, (local, kind) in paths.items()}
    calls.clear()
    captured = file_session_module._stage_inputs(session.target,
        session.files, plan, set(plan), sync=False,
    )
    assert [operation for operation, _ in calls] == [queries.query_files]
    assert calls[0][1] == ([str(remote / name) for name in ("first/data", "input.dat", "second/data")],)
    assert {entry.local_path for entry in captured.inputs} == {local for local, _ in paths.values()}
    assert {Path(entry.local_path): entry.version.digest for entry in captured.inputs
            if entry.version is not None} == {
        tmp_path / name: queries.file_digest(remote / name)
        for name in ("first/data", "input.dat", "second/data")
    }
    assert all(entry.version is None for entry in captured.inputs if entry.kind == "directory")


@pytest.mark.parametrize("directory_alias", [False, True])
def test_local_input_wildcard_rejects_in_root_alias(tmp_path, directory_alias):
    root = tmp_path.resolve()
    actual = root / "actual"
    actual.mkdir()
    (actual / "one.dat").write_text("data")
    if directory_alias:
        (root / "alias").symlink_to(actual, target_is_directory=True)
        pattern = "alias*/*.dat"
    else:
        (root / "alias.dat").symlink_to(actual / "one.dat")
        pattern = "alias*.dat"

    # Generic rooted discovery still permits aliases inside the root.
    members, = queries.discover_members([(pattern, "pattern")], root=root)
    assert len(members) == 1 and members[0][1] == "file"

    with pytest.raises(ValueError, match="symbolic-link alias"):
        queries.discover_members([(pattern, "pattern")], root=root, reject_file_aliases=True)
    assert queries.discover_members(
        [("actual/*.dat", "pattern")], root=root, reject_file_aliases=True,
    ) == [[(str(actual / "one.dat"), "file")]]


@pytest.mark.parametrize("factory", [LocalTarget, _LoopbackSshTransport])
def test_query_accepts_single_pass_sources(tmp_path, factory):
    first, second = tmp_path / "first.dat", tmp_path / "second.dat"
    first.write_text("first")
    second.write_text("second")

    def sources():
        yield first
        yield second
        yield first

    items = query_target_files(factory(), sources())
    assert [item["path"] for item in items] == [str(first), str(second)]
    assert all(item["status"] == "ok" for item in items)


def test_directory_cleanup_reuses_nonfollowing_member_kinds_over_ssh(tmp_path):
    from kkrunner.targets.contracts import Operation

    root = tmp_path.resolve() / "tree"
    root.mkdir()
    (root / "nested").mkdir()
    (root / "plain").write_text("data")
    (root / "alias").symlink_to(root / "plain")
    (root / "broken").symlink_to(root / "missing")
    expected = {"nested": "directory", "plain": "file",
                "alias": "symlink", "broken": "symlink"}
    if hasattr(os, "mkfifo"):
        os.mkfifo(root / "fifo")
        expected["fifo"] = "other"
    assert {name: kind for name, kind, _ in queries.directory_entries(root)} == expected
    with pytest.raises(ValueError, match="Invalid directory member"):
        queries.directory_members([str(root)])
    kwargs = {"kinds": {str(root): "directory"}}
    native = queries.remote_file_cleanup([str(root)], **kwargs)
    observed = asyncio.run(_LoopbackSshTransport().call_async(
        Operation.standalone(queries.remote_file_cleanup), [str(root)], **kwargs,
    ))
    assert observed == native
    assert observed[0]["status"] == "ok"
    assert {os.path.basename(item["path"]): item["kind"]
            for item in observed[0]["contents"]} == expected


@pytest.mark.parametrize("factory", [LocalTarget, _LoopbackSshTransport])
def test_query_hashes_only_matching_sizes_and_unconditional_paths(tmp_path, factory):
    names = ("equal", "different", "remote-only", "metadata-only", "missing")
    paths = [str(tmp_path / name) for name in names]
    for path in paths[:-1]:
        from pathlib import Path
        Path(path).write_bytes(b"data")
    result = query_target_files(factory(),
        paths, digest={paths[0]: 4, paths[1]: 5, paths[2]: None, paths[4]: None},
    )
    assert [item["path"] for item in result] == paths
    assert {item["path"] for item in result if "digest" in item} == {paths[0], paths[2]}
    assert result[-1]["status"] == "missing"
    assert result[0]["digest"] == result[2]["digest"] == hashlib.sha256(b"data").hexdigest()



@pytest.mark.parametrize("factory", [LocalTarget, _LoopbackSshTransport])
def test_discovery_evidence_uses_same_membership_for_tree_pattern_and_literal(tmp_path, factory):
    from kkrunner.targets.contracts import Operation

    root = tmp_path / "work[1]"
    tree = root / "cache"
    (tree / "empty").mkdir(parents=True)
    file = tree / "literal[1].dat"
    file.write_text("data")
    (tree / ".hidden").touch()
    requests = [("cache", "tree"), ("cache/*.dat", "pattern"),
                ("cache/literal[1].dat", "file"), ("missing", "file")]
    groups, evidence = factory().call(Operation.standalone(queries.discover_members),
                                      requests, root=str(root), digest={str(file): None})
    assert [list(map(tuple, group)) for group in groups] == [
        [(str(tree), "directory"), (str(tree / ".hidden"), "file"),
         (str(tree / "empty"), "directory"), (str(file), "file")],
        [(str(file), "file")], [(str(file), "file")], [],
    ]
    assert set(evidence) == {str(tree), str(tree / ".hidden"), str(tree / "empty"), str(file)}
    assert tuple(evidence[str(tree)][0]) == ("directory",)
    assert tuple(evidence[str(file)][0]) == queries.stat_identity(file.stat())
    assert evidence[str(file)][1] == hashlib.sha256(b"data").hexdigest()
    assert all(digest is None for path, (_, digest) in evidence.items() if path != str(file))


def test_discovery_evidence_does_not_repeat_tree_member_observations(tmp_path, monkeypatch):
    (tmp_path / "a.dat").touch()
    (tmp_path / "b.dat").touch()
    original = queries.stat_identity
    observations = []

    def observe(info):
        observations.append(info.st_ino)
        return original(info)

    monkeypatch.setattr(queries, "stat_identity", observe)
    groups, evidence = queries.discover_members(
        [(str(tmp_path), "tree"), ("*.dat", "pattern"), ("a.dat", "file")],
        root=tmp_path, digest={},
    )
    assert len(evidence) == 3 and len(observations) == 2
    assert groups[-1] == [(str(tmp_path / "a.dat"), "file")]


def test_discovery_observes_overlapping_patterns_once(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    for name in ("part-a.dat", "part-b.dat"):
        (root / name).write_bytes(b"input")
    observed = []
    original = queries._file_kind

    def observe(mode):
        observed.append(mode)
        return original(mode)

    monkeypatch.setattr(queries, "_file_kind", observe)
    requests = [(pattern, "pattern") for pattern in ("part-*.dat", "part-a*.dat", "missing-*")]
    groups = queries.discover_members(requests, root=root, reject_file_aliases=True)
    assert len(observed) == 2
    assert groups == [
        [(str(root / name), "file") for name in ("part-a.dat", "part-b.dat")],
        [(str(root / "part-a.dat"), "file")],
        [],
    ]


@pytest.mark.parametrize("factory", [LocalTarget, _LoopbackSshTransport])
def test_mixed_discovery_keeps_literal_names_and_membership(tmp_path, factory):
    from kkrunner.targets.contracts import Operation

    root = tmp_path / "work[1]"
    tree = root / "TAU[1]"
    (tree / "empty").mkdir(parents=True)
    (tree / ".hidden.dat").write_text("hidden")
    (tree / "a.dat").write_text("data")
    (root / "literal[1].dat").write_text("literal")
    (root / "literal1.dat").write_text("other")
    requests = [
        ("literal[1].dat", "file"), ("literal[1].dat", "pattern"),
        ("TAU[1]", "tree"), ("TAU*/**/*.dat", "pattern"),
        ("TAU[1]/empty", "tree"), ("absent", "tree"),
        ("TAU[1]", "tree"),
    ]
    reply = asyncio.run(factory().call_async(Operation.standalone(queries.discover_members),
                                       requests, root=str(root)))
    groups = [list(map(tuple, members)) for members in reply]
    assert groups == [
        [(str(root / "literal[1].dat"), "file")],
        [(str(root / "literal1.dat"), "file")],
        [(str(tree), "directory"), (str(tree / ".hidden.dat"), "file"),
         (str(tree / "a.dat"), "file"), (str(tree / "empty"), "directory")],
        [(str(tree / "a.dat"), "file")],
        [(str(tree / "empty"), "directory")],
        [],
        [(str(tree), "directory"), (str(tree / ".hidden.dat"), "file"),
         (str(tree / "a.dat"), "file"), (str(tree / "empty"), "directory")],
    ]


def test_mixed_discovery_reuses_tree_member_observations(tmp_path, monkeypatch):
    tree = tmp_path / "tree"
    directory = tree / "empty"
    directory.mkdir(parents=True)
    member = tree / "a.dat"
    member.touch()
    calls = []
    original = os.lstat

    def observe(path, *args, **kwargs):
        if os.fspath(path) in (str(member), str(directory)):
            calls.append(os.fspath(path))
        return original(path, *args, **kwargs)

    original_stat = os.stat

    def stat_member(path, *args, **kwargs):
        if os.fspath(path) == str(member):
            pytest.fail("A known tree member does not require another stat")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat_member)
    monkeypatch.setattr(os, "lstat", observe)
    requests = [
        (str(tree), "tree"), (str(tree / "*.dat"), "pattern"), (str(member), "file"),
    ]
    baseline = queries.discover_members(requests)
    # os.walk may itself lstat a child directory before descending into it.
    # Adding literal declarations must cause no extra observations.
    baseline_calls = calls[:]
    assert str(member) in baseline_calls and str(directory) in baseline_calls
    calls.clear()
    groups = queries.discover_members([
        *requests, (str(directory), "directory"), (str(member), "directory"),
    ])
    assert groups[:3] == baseline
    assert groups[1] == groups[2] == [(str(member), "file")]
    assert groups[3] == [(str(directory), "directory")]
    assert groups[4] == []
    assert calls == baseline_calls


@pytest.mark.parametrize("directory_first", [False, True])
def test_mixed_discovery_preserves_link_following_semantics(tmp_path, monkeypatch, directory_first):
    directory = tmp_path / "dir"
    directory.mkdir()
    source = tmp_path / "source"
    source.touch()
    (tmp_path / "file-link").symlink_to(source)
    (tmp_path / "dir-link").symlink_to(directory, target_is_directory=True)
    (tmp_path / "missing-link").symlink_to(tmp_path / "missing")
    names = ("source", "dir", "file-link", "dir-link", "missing-link")
    paths = {str(tmp_path / name) for name in names}
    calls = []
    original = os.stat

    def observe(path, *args, **kwargs):
        if os.fspath(path) in paths:
            calls.append(os.path.basename(os.fspath(path)))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", observe)
    kinds = ("directory", "file") if directory_first else ("file", "directory")
    declarations = [(str(tmp_path / name), kind) for kind in kinds for name in names]
    groups = dict(zip(declarations, queries.discover_members(declarations)))
    for path, kind in declarations:
        name = os.path.basename(path)
        expected = ((kind == "file" and name in ("source", "file-link"))
                    or (kind == "directory" and name == "dir"))
        assert groups[path, kind] == ([(path, kind)] if expected else [])
    assert calls == (list(names[2:]) if directory_first else list(names))


@pytest.mark.parametrize("directory_first", [False, True])
def test_discovery_evidence_uses_followed_file_identity(tmp_path, directory_first):
    source = tmp_path / "source"
    source.write_text("data")
    alias = tmp_path / "alias"
    alias.symlink_to(source)
    kinds = ("directory", "file") if directory_first else ("file", "directory")
    groups, evidence = queries.discover_members(
        [(str(alias), kind) for kind in kinds], root=tmp_path, digest={str(alias): None},
    )
    assert groups[kinds.index("file")] == [(str(alias), "file")]
    assert not groups[kinds.index("directory")]
    assert tuple(evidence[str(alias)][0]) == queries.stat_identity(source.stat())
    assert evidence[str(alias)][1] == hashlib.sha256(b"data").hexdigest()


def test_ensure_directories_validates_all_paths_before_selective_creation(tmp_path):
    selected, retained, invalid = (tmp_path / name for name in ("selected", "retained", "invalid"))
    invalid.write_bytes(b"not a directory")
    with pytest.raises(ValueError, match="not a directory"):
        queries.ensure_directories([selected, retained, invalid], root=tmp_path, create=[selected])
    assert not selected.exists()
    assert not retained.exists()
    invalid.unlink()
    assert queries.ensure_directories([selected, retained], root=tmp_path, create=[selected]) == {
        selected: True, retained: False,
    }
    assert selected.is_dir()
    assert not retained.exists()
