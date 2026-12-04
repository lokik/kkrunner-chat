from kkrunner import FileSpec
from kkrunner.execution import ExecutionStatus
from kkrunner.files import queries
from tests._helpers import paired_directories
from tests._helpers import ordinary_outputs
from ._helpers import input_version
from tests._helpers import execution_configuration, configured_run

import kkrunner.client.file_session as file_session_module
from kkrunner.files import OutputFiles
from ._helpers import file_fixture
from ._helpers import mapped_file_session, discover_and_collect

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


from kkrunner.files.manifest import FileSyncPolicy
from kkrunner.backends import SupervisedBackend
from kkrunner.files import FileMapping
from kkrunner.runs.base import ExecutionSpec, FailurePhase, RunState

from .transfer_helpers import LoopbackFileTransfer


@pytest.fixture
def transfer_log(monkeypatch):
    """Record actual file-layer requests without replacing their execution."""
    from kkrunner.files import transport

    log = SimpleNamespace(uploads=[], downloads=[], batches=[])

    def observe(operation, direction, entries):
        def transfer(target, files, source_directory, destination_directory, **kwargs):
            files = tuple(files)
            pairs = observed_pairs(files, source_directory, destination_directory)
            entries.extend(pairs)
            log.batches.append((direction, tuple(pairs), kwargs))
            return operation(target, files, source_directory, destination_directory, **kwargs)
        return transfer

    monkeypatch.setattr(transport, "put_files", observe(transport.put_files, "put", log.uploads))
    monkeypatch.setattr(transport, "get_files", observe(transport.get_files, "get", log.downloads))
    return log


def observed_pairs(files, source_directory, destination_directory):
    from kkrunner.files.transfer import archive_members

    source, destination = Path(source_directory), Path(destination_directory)
    members = archive_members(files, source, destination)
    return [(source / first, destination / second) for second, (first, _) in members.items()]


def _executor(target=None, **kwargs):
    backend = kwargs.pop("backend", SupervisedBackend)
    return execution_configuration(backend, target=target or LoopbackFileTransfer(), **kwargs)


def _launch(local_root, remote_root, *, input_files=FileSyncPolicy.CHANGED, output_files=FileSyncPolicy.CHANGED):
    return dict(mapping=FileMapping(local_root, remote_root),
                input_sync=input_files, output_sync=output_files)


@pytest.mark.parametrize("direct, detached, failure", [
    (False, None, None), (True, False, None), (True, True, None),
    (True, False, "cancel"),
])
def test_execution_stages_declared_inputs_streams_and_collects(tmp_path, transfer_log, monkeypatch, direct, detached, failure):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from kkrunner import RunFileState
    from kkrunner.backends import DirectBackend
    from .transfer_helpers import LoopbackSshTransport

    local, remote = paired_directories(tmp_path, ("calculation", "remote"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    target_dir = remote / local.name
    home_queries = []

    class Target(LoopbackFileTransfer):
        def home_directory(self):
            assert not home_queries, "The run already has a resolved mapping"
            home_queries.append(True)
            return str(remote)

    input_path, potential = local / "input.txt", local / "start.pot"
    input_path.write_bytes(b"hello")
    potential.write_text("potential")
    output_path, error_path = local / "output[1].txt", local / "error[1].txt"
    result_path = local / "result-one.dat"
    for name in ("output1.txt", "error1.txt"):
        (local / name).write_text("unrelated")
    if direct:
        target_dir.mkdir()
        for folder in (local, target_dir):
            for path in (output_path, error_path, result_path):
                (folder / path.name).write_text("stale")
    # Keep both the combined primary/stdin handle and distinct primary/stdin paths.
    input_file = potential if direct else input_path.open("r+b")
    output_file = output_path if direct else output_path.open("wb")
    stdin = input_path if direct else input_file
    client = execution_configuration(DirectBackend, target=LoopbackSshTransport()) if direct else _executor(Target())
    spec = ExecutionSpec.from_declarations(
        argv=(sys.executable, "-c",
              "import pathlib, sys, time; print(sys.stdin.buffer.read().decode().upper() + ':' + pathlib.Path('start.pot').read_text(), flush=True); "
              "print('diagnostic', file=sys.stderr, flush=True); "
              + ("time.sleep(30); " if failure == "cancel" else "")
              + "pathlib.Path('result-one.dat').write_text('result'); "
              + ("pathlib.Path('cache-one.dat').write_text('cache'); " if not direct else "")),
        directory=local, input_file=input_file, output_file=output_file, error_file=error_path, stdin=stdin,
        input_files=(potential, input_file),
        output_files=(FileSpec(result_path, optional=failure == "cancel"),) if direct else ("result-*.dat",),
        cache_files=() if direct else ("cache-*.dat",),
        mapping=FileMapping(tmp_path, remote) if direct else FileMapping(),
        output_sync="changed" if direct else "always",
    )
    seen, submitted, processed = [], [], []
    ready = Event()

    def receive(text, kind):
        seen.append((text, kind))
        if "HELLO:potential" in "".join(text for text, channel in seen if channel == "out"):
            ready.set()

    def process(outcome):
        assert output_path.read_bytes() == b"HELLO:potential\n"
        assert result_path.read_text() == "result"
        assert run.file_state == RunFileState.POSTPROCESSING and run.result is None
        processed.append(outcome)
        return outcome

    run = configured_run(client, spec, tracked=False, detached=detached, process_result=process, output_listener=receive)
    if direct:
        assert output_path.read_text() == "stale"
    if failure == "cancel":
        with ThreadPoolExecutor(max_workers=1) as pool:
            observation = pool.submit(run.run)
            try:
                assert ready.wait(8)
            finally:
                run.cancel()
            observation.result(timeout=10)
        assert run.state == RunState.CANCELLED and not processed
        assert not (target_dir / result_path.name).exists()
        assert run.backend_id is not None
        return
    result = run.run(on_submitted=lambda _: submitted.append(output_file.closed) if not direct else None)
    if not direct:
        assert submitted == [True]
    assert processed == [result] and result.return_code == 0
    assert run.state == RunState.FINISHED and run.file_state == RunFileState.POSTPROCESSED
    for folder in {local, target_dir}:
        assert (folder / output_path.name).read_bytes() == b"HELLO:potential\n"
        assert (folder / error_path.name).read_bytes() == b"diagnostic\n"
        assert (folder / result_path.name).read_text() == "result"
    assert {kind: "".join(text for text, channel in seen if kind == channel) for kind in ("out", "err")} == {
        "out": "HELLO:potential\n", "err": "diagnostic\n"}
    files = run.record.files.outputs
    assert files.stdout.local_path == str(output_path) and files.stderr.local_path == str(error_path)
    assert set(map(Path, files.versions_by_path())) == {output_path, error_path, result_path}
    if not direct:
        assert (local / "cache-one.dat").read_text() == "cache"
        assert files.caches[0].local_path == str(local / "cache-one.dat")
        assert files.caches[0].availability_state == "available"
        assert run.record.files.mapping.remote_root == str(remote)
    for name in ("output1.txt", "error1.txt"):
        assert (local / name).read_text() == "unrelated"
    assert run.backend_id is not None and run.record.execution.target is client.target
    assert Path(run.record.execution.directory.remote) == target_dir
    assert (target_dir / "start.pot").read_text() == "potential"
    assert transfer_log.uploads.count((input_path, target_dir / input_path.name)) == 1
    assert len(home_queries) == int(not direct)


@pytest.mark.parametrize("policy, all_digests", [
    *((policy, False) for policy in FileSyncPolicy), (FileSyncPolicy.NEVER, True),
])
def test_remote_input_tree_policies(tmp_path, policy, all_digests, transfer_log, monkeypatch):
    from kkrunner.files import FileEntry, FileVersion
    from kkrunner.files.fingerprints import file_fingerprint

    local, remote = paired_directories(tmp_path)
    for root, content in ((local, "new"), (remote, "old")):
        (root / "tree").mkdir()
        (root / "tree/data").write_text(content)
        (root / "tree/common").write_text("same")
        (root / "tree/resized").write_text("longer input" if root == local else "old")
        (root / "cache-tree").mkdir()
        (root / "cache-tree/member").write_text(content)
        (root / "cache-tree/nested").mkdir()
        (root / "cache-tree/nested/data").write_text("same nested cache")
        (root / "cache.dat").write_text(content)
    (local / "tree/empty").mkdir()
    (local / "tree/new").write_text("new member")
    mirrored = policy in (FileSyncPolicy.ALWAYS, FileSyncPolicy.CHANGED)
    if mirrored:
        (local / "tree/to-directory").mkdir()
        (local / "tree/to-directory/child").write_text("child")
        (remote / "tree/to-directory").write_text("old file")
        (local / "tree/to-file").write_text("new file")
        (remote / "tree/to-file").mkdir()
        (remote / "tree/to-file/stale").write_text("stale")
    (remote / "tree/obsolete").write_text("retained")
    (remote / "cache-tree/remote-only").write_text("retained")
    (remote / "tree/obsolete-dir").mkdir()
    (remote / "tree/obsolete-dir/member").write_text("stale")
    (remote / "cache-absent").write_text("stale")
    (remote / "optional-absent").write_text("stale")
    (remote / "wild-old.dat").write_text("stale")
    (remote / "empty-old.dat").write_text("stale")
    (remote / "absent-tree").mkdir()
    (remote / "absent-tree/member").write_text("stale")
    (local / "wild-new.dat").write_text("new")
    (remote / "remote-only.dat").write_text("existing")
    (local / "literal").write_text("new")
    (remote / "literal").write_text("old")
    (local / "new-literal").write_text("new")
    observations, queries_seen, digests, discoveries = [], [], [], []
    observation = queries.file_observation
    discover = file_session_module.discover
    in_destination = False
    removed = []
    unlink = os.unlink

    def discover_once(*args, **kwargs):
        source = kwargs.get("source")
        discoveries.append(source)
        before = None if source is None else tuple(source)
        result = discover(*args, **kwargs)
        if source is not None:
            assert tuple(source) == before and result[0] is not source
        return result

    def observe(path, fingerprint, **kwargs):
        observations.append(path)
        item = observation(path, fingerprint, **kwargs)
        if "digest" in item and Path(path).is_relative_to(remote):
            digests.append(path)
        return item

    def remove_one(path, *args, **kwargs):
        if Path(path).is_relative_to(remote) and Path(path).name in (
                "obsolete", "remote-only", "remote-only.dat", "optional-absent", "wild-old.dat",
                "empty-old.dat", "cache-absent", "stale", "to-directory"):
            assert in_destination, "Remote deletion belongs to remote discovery"
            removed.append(str(path))
        return unlink(path, *args, **kwargs)

    class Target(LoopbackFileTransfer):
        def call(self, operation, *args, **kwargs):
            nonlocal in_destination
            if operation.function is queries.discover_manifest:
                queries_seen.append(tuple(args[0]))
                assert kwargs["source"] is not None
                in_destination = True
                try:
                    return super().call(operation, *args, **kwargs)
                finally:
                    in_destination = False
            return super().call(operation, *args, **kwargs)

    monkeypatch.setattr(queries, "file_observation", observe)
    monkeypatch.setattr(file_session_module, "discover", discover_once)
    monkeypatch.setattr(os, "unlink", remove_one)
    target = Target()
    primary = local / "tree/common"
    declarations = (FileSpec("tree", kind="directory"), "tree/data", "tree/d*", "literal", "new-literal",
                    FileSpec("remote-only.dat", optional=True), FileSpec("optional-absent", optional=True),
                    FileSpec("wild-*.dat", kind="pattern", optional=True),
                    FileSpec("empty-*.dat", kind="pattern", optional=True),
                    FileSpec("absent-tree", kind="directory", optional=True))
    caches = ("cache.dat", "cache-absent", FileSpec("cache-tree", kind="directory"), FileSpec("cache-tree/nested", kind="directory"))
    spec = ExecutionSpec.from_declarations(("unused", str(primary)), directory=local, input_file=primary,
        input_files=declarations, cache_files=caches, **_launch(local, remote, input_files=policy))
    _, session = mapped_file_session(_executor(target), spec)
    request, files = file_session_module.prepare_submission(session.record, spec=spec, sync=False,
                                                           digest_inputs=all_digests)
    assert files.input_declarations is None
    assert request["argv"][-1] == str(remote / "tree/common")
    members = {entry.remote_path: entry for entry in files.input_members}
    remote_only = {str(remote / name) for name in ("tree/obsolete", "remote-only.dat", "cache-tree/remote-only")}
    assert remote_only & members.keys() == (set() if mirrored else remote_only)
    assert bool(removed) == mirrored
    assert len(queries_seen) == 1
    assert len(discoveries) == 2 and discoveries[0] is None and discoveries[1] is not None
    assert len(observations) == len(set(observations))
    requested = {entry["remote_path"]: entry["kind"] for _, entry, _ in queries_seen[0]}
    if mirrored:
        assert requested[str(remote / "tree")] == "tree"
        assert str(remote / "tree/new") not in requested and str(remote / "tree/empty") not in requested
    if mirrored:
        assert not any(Path(path).name in ("obsolete", "remote-only", "wild-old.dat", "empty-old.dat")
                       for path in digests)
    if policy == FileSyncPolicy.ALWAYS:
        assert not digests
    if policy == FileSyncPolicy.CHANGED:
        assert set(digests) == {str(remote / name) for name in (
            "tree/common", "tree/data", "literal", "cache.dat", "cache-tree/member", "cache-tree/nested/data")}
    assert not members[str(remote / "tree")].optional
    assert not members[str(remote / "tree/common")].optional
    uploaded = policy in (FileSyncPolicy.ALWAYS, FileSyncPolicy.CHANGED)
    for name in ("tree/data", "literal", "cache.dat", "cache-tree/member"):
        assert (remote / name).read_text() == ("new" if uploaded else "old")
        assert transfer_log.uploads.count((local / name, remote / name)) == int(uploaded)
    assert transfer_log.uploads.count((primary, remote / "tree/common")) == int(policy == FileSyncPolicy.ALWAYS)
    assert transfer_log.uploads.count((local / "tree/resized", remote / "tree/resized")) == int(uploaded)
    for name in ("tree/new", "new-literal", "tree/empty"):
        assert (remote / name).exists() == (policy != FileSyncPolicy.NEVER)
        assert (str(remote / name) in members) == (policy != FileSyncPolicy.NEVER)
    for path, entry in members.items():
        assert entry.cache_only == (Path(path).name in ("cache.dat", "cache-absent") or Path(path).is_relative_to(remote / "cache-tree"))
        if entry.kind == "file":
            assert entry.version.fingerprint == file_fingerprint(path)
            if not entry.cache_only and (all_digests or entry.local_path == str(primary)):
                assert entry.version == FileVersion.capture(path)
            else:
                assert entry.version.digest is None
    for name in ("tree/obsolete", "tree/obsolete-dir", "cache-tree/remote-only", "cache-absent",
                 "optional-absent", "remote-only.dat", "wild-old.dat", "empty-old.dat", "absent-tree"):
        assert (remote / name).exists() == (not uploaded)
    assert (remote / "wild-new.dat").exists() == (policy != FileSyncPolicy.NEVER)
    if mirrored:
        assert (remote / "tree/to-directory/child").read_text() == "child"
        assert (remote / "tree/to-file").read_text() == "new file"
    if policy == FileSyncPolicy.CHANGED:
        stale = remote / "wild-old.dat"
        stale.write_text("must not be deleted on incomplete source discovery")
        scan = os.scandir
        for blocked_path in (local / "tree", local):
            def blocked(path):
                if Path(path) == blocked_path:
                    raise PermissionError("cannot enumerate source")
                return scan(path)
            _, blocked_session = mapped_file_session(_executor(target), spec)
            with monkeypatch.context() as patch:
                patch.setattr(os, "scandir", blocked)
                with pytest.raises(PermissionError, match="cannot enumerate source"):
                    file_session_module.prepare_submission(blocked_session.record, spec=spec, sync=False)
            assert stale.read_text() == "must not be deleted on incomplete source discovery"
        (local / "optional-absent").mkdir()
        (remote / "optional-absent").write_text("wrong source type must not delete")
        _, invalid_session = mapped_file_session(_executor(target), spec)
        with pytest.raises(ValueError, match="wrong type"):
            file_session_module.prepare_submission(invalid_session.record, spec=spec, sync=False)
        assert (remote / "optional-absent").read_text() == "wrong source type must not delete"
    if policy != FileSyncPolicy.NEVER:
        invalid_spec = ExecutionSpec.from_declarations(("unused",), directory=local,
            input_files=("remote-only.dat",), **_launch(local, remote, input_files=policy))
        _, invalid_session = mapped_file_session(_executor(target), invalid_spec)
        with pytest.raises(FileNotFoundError, match="Local input file does not exist"):
            file_session_module.prepare_submission(invalid_session.record, spec=invalid_spec, sync=False)


@pytest.mark.parametrize("policy", list(FileSyncPolicy))
@pytest.mark.parametrize("cache", [False, True])
def test_remote_cache_and_output_use_same_policy(tmp_path, transfer_log, policy, cache, monkeypatch):
    from kkrunner.files import FileEntry, FileManifest
    from ._helpers import collect_fixture

    local, remote = paired_directories(tmp_path)
    for root in (local, remote):
        (root / "tree").mkdir()
        (root / "tree/same").write_text("same")
        (root / "tree/changed").write_text("old" if root == local else "new")
        (root / "tree/resized").write_text("old" if root == local else "longer result")
    (remote / "tree/new").write_text("new member")
    (remote / "tree/empty").mkdir()
    mirrored = policy in (FileSyncPolicy.ALWAYS, FileSyncPolicy.CHANGED)
    if mirrored:
        (remote / "tree/to-directory").mkdir()
        (remote / "tree/to-directory/child").write_text("child")
        (local / "tree/to-directory").write_text("old file")
        (remote / "tree/to-file").write_text("new file")
        (local / "tree/to-file").mkdir()
        (local / "tree/to-file/stale").write_text("stale")
    (local / "tree/extra").write_text("stale")
    (local / "tree/protected").write_text("protected")
    (local / "tree/protected-dir").mkdir()
    (local / "tree/protected-dir/member").write_text("protected")
    (local / "optional-absent").write_text("stale")
    (local / "wild-old.dat").write_text("stale")
    (local / "empty-old.dat").write_text("stale")
    (local / "absent-tree").mkdir()
    (local / "absent-tree/member").write_text("stale")
    (remote / "wild-new.dat").write_text("new")
    declarations = (FileEntry(local / "tree", remote / "tree", kind="tree"),
                    FileEntry(local / "optional-absent", remote / "optional-absent", optional=True),
                    FileEntry(local / "wild-*.dat", remote / "wild-*.dat", kind="pattern", optional=True),
                    FileEntry(local / "empty-*.dat", remote / "empty-*.dat", kind="pattern", optional=True),
                    FileEntry(local / "absent-tree", remote / "absent-tree", kind="tree", optional=True))
    protected = FileEntry(local / "tree/protected", remote / "tree/protected")
    files = FileManifest(mapping=FileMapping(local, remote), output_sync=policy, outputs=OutputFiles(
        declarations=() if cache else declarations, caches=declarations if cache else (),
        uncollected=(protected, FileEntry(local / "tree/protected-dir/member", remote / "tree/protected-dir/member"))))

    source_manifest = None
    discovery = file_session_module.discover

    def discover(*args, **kwargs):
        nonlocal source_manifest
        source = kwargs.get("source")
        if source is not None:
            assert source is source_manifest
            before = tuple(source)
        result = discovery(*args, **kwargs)
        if source is None:
            source_manifest = result[0]
        else:
            assert result[0] is not source
            assert tuple(source) == before
        return result

    monkeypatch.setattr(file_session_module, "discover", discover)

    def checkpoint(frozen):
        assert frozen.outputs.captured_at is not None
        (remote / "tree/late").write_text("not selected")
        return frozen

    hashed = []
    observe = queries.file_observation
    def observation(path, fingerprint, **kwargs):
        item = observe(path, fingerprint, **kwargs)
        if "digest" in item and Path(path).is_relative_to(local):
            hashed.append(Path(path).name)
        return item
    monkeypatch.setattr(queries, "file_observation", observation)
    result = collect_fixture(file_fixture(LoopbackFileTransfer(), files), sync=False, checkpoint=checkpoint)
    assert set(hashed) == ({"same", "changed"} if policy == FileSyncPolicy.CHANGED else set())
    members = result.outputs.caches if cache else result.outputs.members
    assert {Path(entry.local_path).relative_to(local).as_posix() for entry in members} == {
        "tree", "tree/same", "tree/changed", "tree/resized", "tree/new", "tree/empty", "optional-absent", "wild-new.dat"
    } | (set() if cache else {"absent-tree"}) | (
        {"tree/to-directory", "tree/to-directory/child", "tree/to-file"} if mirrored else set())
    selected = ({"same", "changed", "resized", "new"} if policy == FileSyncPolicy.ALWAYS else
                {"changed", "resized", "new"} if policy == FileSyncPolicy.CHANGED else
                {"new"} if policy == FileSyncPolicy.MISSING else set())
    if policy != FileSyncPolicy.NEVER:
        selected.add("wild-new.dat")
    if mirrored:
        selected.update(("child", "to-file"))
        assert (local / "tree/to-directory/child").read_text() == "child"
        assert (local / "tree/to-file").read_text() == "new file"
    assert {destination.name for _, destination in transfer_log.downloads} == selected
    assert (local / "tree/changed").read_text() == ("new" if "changed" in selected else "old")
    assert (local / "tree/empty").is_dir() == (policy != FileSyncPolicy.NEVER)
    assert (local / "tree/new").exists() == ("new" in selected)
    assert not (local / "tree/late").exists()
    for name in ("tree/extra", "optional-absent", "wild-old.dat", "empty-old.dat", "absent-tree"):
        assert (local / name).exists() == (policy in (FileSyncPolicy.MISSING, FileSyncPolicy.NEVER))
    assert (local / "tree/protected").read_text() == "protected"
    assert (local / "tree/protected-dir/member").read_text() == "protected"


@pytest.mark.parametrize("inside", [False, True])
@pytest.mark.parametrize("tree", [False, True])
def test_mapped_result_download_respects_source_root(tmp_path, inside, tree):
    from kkrunner.files import FileEntry, FileManifest, FileMapping

    local, remote = paired_directories(tmp_path)
    actual_root = remote if inside else tmp_path
    if tree:
        parent = actual_root / "actual"
        (parent / "tree").mkdir(parents=True)
        source = parent / "tree/data"
        alias = remote / "alias"
        alias.symlink_to(parent, target_is_directory=True)
        destination, mapped = local / "tree", alias / "tree"
    else:
        source = actual_root / "actual.dat"
        mapped = remote / "result.dat"
        mapped.symlink_to(source)
        destination = local / mapped.name
    source.write_bytes(b"payload")
    if tree and inside:
        entry = FileEntry(destination, source.parent, kind="tree")
        mapping = FileMapping(local, remote)
        other = local / "other"
        for kind in ("file", "dangling", "symlink"):
            if kind == "file":
                destination.write_text("local")
            else:
                if kind == "symlink":
                    other.mkdir()
                    (other / "data").write_text("local")
                destination.symlink_to(other, target_is_directory=True)
            manifest = FileManifest(input_declarations=(entry,), mapping=mapping, input_sync=FileSyncPolicy.ALWAYS)
            with pytest.raises((OSError, ValueError), match="directory"):
                file_session_module.collect_files(LoopbackFileTransfer(), manifest, phase="input", sync=False)
            assert destination.read_text() == "local" if kind == "file" else destination.is_symlink()
            manifest = FileManifest(outputs=OutputFiles(declarations=(entry,)), mapping=mapping,
                                    output_sync=FileSyncPolicy.ALWAYS)
            discover_and_collect(file_fixture(LoopbackFileTransfer(), manifest),
                                 ExecutionStatus(RunState.FINISHED, return_code=0))
            assert not destination.is_symlink() and (destination / "data").read_bytes() == b"payload"
            assert source.read_bytes() == b"payload"
            if kind == "symlink":
                assert (other / "data").read_text() == "local"
            (destination / "data").unlink()
            destination.rmdir()
    files = FileManifest(
        outputs=OutputFiles(declarations=(FileEntry(destination, mapped, kind="tree" if tree else "file"),)),
        mapping=FileMapping(local, remote), output_sync=FileSyncPolicy.ALWAYS)
    from kkrunner.runs.records import RunRecord
    from kkrunner.runs.processing import finish_files

    record = RunRecord.new(directory=local, remote_directory=remote, target=LoopbackFileTransfer(),
                           files=files).update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    completed, error = finish_files(record)
    outputs = completed.files.outputs
    if inside:
        assert error is None
        assert (destination / "data" if tree else destination).read_bytes() == b"payload"
        assert ordinary_outputs(outputs)[0].availability_state == "available"
    else:
        assert isinstance(error, ValueError)
        assert not destination.exists()
        assert not outputs.pending_downloads and not outputs.versions_by_path()
        failed = outputs.first_failure(role="output")
        assert failed is not None and failed.local_path == str(destination)
    assert source.read_bytes() == b"payload"


@pytest.mark.parametrize("remote, policy", [(False, "always"), (True, "changed")])
def test_output_globs_exclude_protected_and_uncollected_members(tmp_path, transfer_log, remote, policy, monkeypatch):
    from kkrunner.files.snapshots import matching_file

    local, target = paired_directories(tmp_path, ("local[1]", "remote[1]"))
    decoy = tmp_path / "remote1"
    decoy.mkdir()
    (decoy / "result-stale.dat").write_text("decoy")
    (decoy / "restart-a.dat").write_text("decoy cache")
    for name in ("file[1].pot", "restart-a.dat", "restart-base.dat", "ignored.txt"):
        (local / name).write_text(name)
    producer = target if remote else local
    (producer / "scratch.dat").write_text("stale scratch")
    (producer / "result-stale.dat").write_text("stale result")
    spec = ExecutionSpec.from_declarations(
        (sys.executable, "-c",
         "from pathlib import Path; import sys; "
         "assert Path('file[1].pot').read_text() == 'file[1].pot'; "
         "assert not Path('scratch.dat').exists() and not Path('result-stale.dat').exists(); "
         "assert not Path('file-late.pot').exists(); assert Path('restart-late.dat').read_text() == 'late cache'; "
         "Path('file-late.pot').write_text('new result'); "
         "Path('restart-a.dat').write_text('new cache'); "
         "Path('scratch.dat').write_text('temporary'); "
         "Path('result.dat').write_text('result'); "
         "print('out'); print('err', file=sys.stderr)"),
        directory=local, input_files=("file*.pot",), cache_files=("restart-*.dat",),
        output_files=("*.dat", "file*.po[t]", FileSpec("scratch.dat", collect=False)),
        mapping=FileMapping(local if remote else tmp_path / "unrelated", target), output_sync=policy)
    seen = []
    run = configured_run(_executor() if remote else execution_configuration(), spec, tracked=False,
        output_listener=lambda text, kind: seen.append((kind, text)))
    def validate(files):
        member, = files.inputs
        assert files.input_declarations is None
        assert member.local_path == str(local / "file[1].pot") and member.kind == "file"
        assert member.availability_state == "available"
        # Not a frozen input member: it is covered by output cleanup.
        (producer / "file-late.pot").write_text("stale output")
        (producer / "restart-late.dat").write_text("late cache")

    outcome = run.run(validate_inputs=validate)
    assert outcome.return_code == 0
    assert outcome.output_file is outcome.error_file is None
    assert {kind: "".join(text for channel, text in seen if channel == kind)
            for kind in ("out", "err")} == {"out": "out\n", "err": "err\n"}
    files = run.record.files
    assert (files.mapping is not None) is remote
    assert input_version(files, local / "file[1].pot").is_current(local / "file[1].pot")
    assert set(files.outputs.versions_by_path()) == {str(local / name) for name in ("result.dat", "file-late.pot")}
    assert (local / "file-late.pot").read_text() == "new result"
    assert (producer / "restart-late.dat").read_text() == "late cache"
    assert (local / "result.dat").read_text() == "result"
    assert (producer / "scratch.dat").read_text() == "temporary"
    assert (local / "scratch.dat").exists() is not remote
    assert (local / "restart-a.dat").read_text() == "new cache"
    assert matching_file(files, local / "scratch.dat") is None
    assert (decoy / "result-stale.dat").read_text() == "decoy"
    assert (decoy / "restart-a.dat").read_text() == "decoy cache"
    if remote:
        for entry in (*ordinary_outputs(files.outputs), *files.outputs.caches):
            assert entry.remote_path == str(target / Path(entry.local_path).name)
        assert not (target / "ignored.txt").exists()
        assert not list(target.rglob("stdout")) and not list(target.rglob("stderr"))
        if policy == "changed":
            assert (target / "restart-base.dat", local / "restart-base.dat") not in transfer_log.downloads

    else:
        from dataclasses import replace
        from kkrunner.files import FileEntry, FileManifest, versions
        from kkrunner.files.availability import capture_local_manifest, materialize_local_manifest
        from kkrunner.targets import LocalTarget
        from kkrunner.files.versions import FileVersion, FileVersionCaptureError
        from tests._helpers import named_outputs

        stream, skipped = local / "stdout[1].log", local / "skipped.dat"
        stream.write_text("stream")
        skipped.write_text("skipped")
        output = local / "result.dat"
        literal = (local / "file-late.pot").rename(local / "literal[1].pot")
        (local / "literal1.pot").write_text("decoy")
        (local / "stdout1.log").write_text("decoy")
        ignored, source, cache = (local / name for name in ("ignored.txt", "file[1].pot", "restart-a.dat"))
        directory, input_tree = local / "tree", local / "data"
        directory.mkdir()
        (directory / "later.dat").write_text("unselected")
        input_tree.mkdir()
        (input_tree / "member").write_text("input")
        input_alias, cache_alias, cache_link = (local / name for name in
            ("result-input.dat", "result-cache.dat", "result-cache-link.dat"))
        input_alias.symlink_to(source)
        cache_alias.symlink_to(cache)
        cache_link.symlink_to(local / "restart-base.dat")
        primary = local / "result-primary.dat"
        primary.write_text("primary")
        scratch = (local / "scratch.dat").rename(local / "result-scratch.dat")
        named = FileEntry(stream)
        files = FileManifest(input_path=str(source), input_declarations=(
            FileEntry(source), FileEntry(primary), FileEntry(input_tree, kind="tree")), outputs=named_outputs(
            (FileEntry(local / "result*.dat", kind="pattern"), FileEntry(skipped, availability_state="skipped"),
             FileEntry(literal), FileEntry(directory, kind="directory")),
            uncollected=(FileEntry(ignored), FileEntry(scratch)),
            caches=(FileEntry(cache), FileEntry(local / "result-cache-link*.dat", kind="pattern")),
            stdout=named, stderr=named))
        def assert_selection(discovered):
            assert {entry.local_path for entry in ordinary_outputs(discovered.outputs)
                    if entry.availability_state == "available"} == set(map(str, (output, literal, directory)))
            assert discovered.outputs.uncollected[0].availability_state == "pending"
            assert discovered.outputs.caches[0].availability_state == "available"
            assert not discovered.outputs.failed_declarations
            assert {entry.local_path for entry in discovered.outputs.caches if entry.kind == "file"} == {str(cache), str(cache_link)}
            assert matching_file(discovered, input_alias) is None
            assert matching_file(discovered, cache_alias) is None
            assert input_alias.read_text() == "file[1].pot" and primary.read_text() == "primary" and scratch.read_text() == "temporary"

        def assert_capture(captured):
            assert_selection(captured)
            assert captured.outputs.captured_at is not None
            assert all(version.is_current(path) for path, version in captured.outputs.versions_by_path().items())
            assert set(map(Path, captured.outputs.versions_by_path())) == {stream, output, literal}
            assert captured.outputs.uncollected == files.outputs.uncollected

        def no_stat(path):
            pytest.fail(f"Repeated stat: {path}")

        materialized = materialize_local_manifest(files, directory=local)
        assert materialized.input.version is materialized.outputs.stdout.version is None
        observed = FileVersion.capture(stream, digest=False)
        with monkeypatch.context() as patch:
            patch.setattr(versions, "file_fingerprint", no_stat)
            fresh = capture_local_manifest(files, versions={str(stream): observed}, directory=local)
        discover = file_session_module.discover_manifest
        def add_late_member(*args, **kwargs):
            result = discover(*args, **kwargs)
            (local / "result-later.dat").write_text("appeared after discovery")
            return result
        with monkeypatch.context() as patch:
            patch.setattr(versions, "file_fingerprint", no_stat)
            patch.setattr(file_session_module, "discover_manifest", add_late_member)
            observed_capture, error = file_session_module.collect_results(LocalTarget(), files, sync=False, directory=local)
        assert error is None
        assert_capture(observed_capture)
        frozen = capture_local_manifest(materialized, versions={str(stream): observed})
        for captured in (fresh, frozen):
            assert_capture(captured)
            assert captured.input_declarations is captured.outputs.declarations is None
            assert {entry.local_path for entry in captured.inputs} == set(map(str, (source, primary, input_tree, input_tree / "member")))
            assert captured.input.version.is_current(source)
            assert captured.outputs.stdout.version.fingerprint == observed.fingerprint
            assert capture_local_manifest(captured) is captured
        for changes in ({"input_members": (fresh.input,)},
                        {"outputs": OutputFiles(declarations=None, members=(fresh.outputs.stdout,))}):
            with pytest.raises(FileVersionCaptureError, match="new manifest without recorded identities"):
                capture_local_manifest(replace(FileManifest(input_declarations=None), **changes))
        stream.write_text("changed after parsing")
        with pytest.raises(FileVersionCaptureError, match="File identity changed before capture"):
            capture_local_manifest(materialized, versions={str(stream): observed})
