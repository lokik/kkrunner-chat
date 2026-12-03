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

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


from kkrunner.files.manifest import FileSyncPolicy
from kkrunner.files.queries import query_files as _query_files
from kkrunner.backends import SupervisedBackend
from kkrunner.files import FileMapping
from kkrunner.runs.base import ExecutionSpec, FailurePhase, RunState

from .transfer_helpers import LoopbackFileTransfer, LoopbackFileTransfer as _OperationLoopbackTransport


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
    return execution_configuration(backend, target=target or _OperationLoopbackTransport(), **kwargs)


def _launch(local_root, remote_root, *, input_files=FileSyncPolicy.CHANGED, output_files=FileSyncPolicy.CHANGED):
    return dict(mapping=FileMapping(local_root, remote_root),
                input_sync=input_files, output_sync=output_files)


@pytest.mark.parametrize("direct, root_mode, detached, failure", [
    *((False, root, None, None) for root in ("default", "remote-only", "both")),
    (True, "remote-only", False, None), (True, "remote-only", True, None),
    (True, "local", False, None), (True, "remote-only", False, "cancel"),
    (True, "remote-only", False, "download"),
])
def test_execution_stages_declared_inputs_streams_and_collects(tmp_path, transfer_log, monkeypatch, direct, root_mode, detached, failure):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from kkrunner import RunFileState
    from kkrunner.backends import DirectBackend
    from kkrunner.targets import LocalTarget
    from kkrunner.files import transport
    from .transfer_helpers import LoopbackSshTransport

    local, remote = tmp_path / "calculation", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    separate = root_mode != "local"
    target_dir = (remote if root_mode == "both" else remote / local.name) if separate else local
    home_queries = []

    class Target(_OperationLoopbackTransport):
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
    if direct and separate:
        target_dir.mkdir()
        for folder in (local, target_dir):
            for path in (output_path, error_path, result_path):
                (folder / path.name).write_text("stale")
    # Keep both the combined primary/stdin handle and distinct primary/stdin paths.
    input_file = potential if direct else input_path.open("r+b")
    output_file = output_path if direct else output_path.open("wb")
    stdin = input_path if direct else input_file
    client = execution_configuration(DirectBackend, target=LoopbackSshTransport() if separate else LocalTarget()) if direct else _executor(Target())
    spec = ExecutionSpec.from_declarations(
        argv=(sys.executable, "-c",
              "import pathlib, sys, time; print(sys.stdin.buffer.read().decode().upper() + ':' + pathlib.Path('start.pot').read_text(), flush=True); "
              "print('diagnostic', file=sys.stderr, flush=True); "
              + ("time.sleep(30); " if failure == "cancel" else "")
              + "pathlib.Path('result-one.dat').write_text('result'); "
              + ("pathlib.Path('cache-one.dat').write_text('cache'); " if not direct else "")
              + f"raise SystemExit({17 if failure == 'download' else 0})"),
        directory=local, input_file=input_file, output_file=output_file, error_file=error_path, stdin=stdin,
        input_files=(potential, input_file),
        output_files=(FileSpec(result_path, optional=failure == "cancel"),) if direct else ("result-*.dat",),
        cache_files=() if direct else ("cache-*.dat",),
        mapping=(FileMapping(tmp_path, remote) if direct and separate else FileMapping()
                 if not separate else FileMapping(local if root_mode == "both" else None,
                                                  remote if root_mode != "default" else None)),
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
        assert output_path.exists() == separate
        if separate:
            assert output_path.read_text() == "stale"
    if failure == "download":
        def fail_transfer(*args, **kwargs):
            assert (target_dir / output_path.name).read_bytes() == b"HELLO:potential\n"
            raise OSError("download unavailable")
        monkeypatch.setattr(transport, "get_files", fail_transfer)
        with pytest.raises(OSError, match="download unavailable"):
            run.run()
        assert (run.state, run.record.return_code, run.record.failure_phase) == (RunState.FAILED, 17, FailurePhase.EXECUTION)
        assert run.file_state == RunFileState.FAILED and run.record.file_failure_phase == FailurePhase.DOWNLOAD
        assert run.record.files.outputs.stdout.availability_state == "failed"
        assert run.record.files.outputs.stdout.availability_message == "download unavailable"
        assert not processed
        return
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
    if separate:
        assert Path(run.record.execution.directory.remote) == target_dir
        assert (target_dir / "start.pot").read_text() == "potential"
        assert transfer_log.uploads.count((input_path, target_dir / input_path.name)) == 1
    assert len(home_queries) == int(root_mode == "default")


@pytest.mark.parametrize("policy, required, reverse, missing_pattern", [
    (FileSyncPolicy.ALWAYS, False, False, False), (FileSyncPolicy.ALWAYS, True, True, False),
    (FileSyncPolicy.ALWAYS, False, False, True),
    (FileSyncPolicy.CHANGED, False, True, False), (FileSyncPolicy.MISSING, True, False, False),
    (FileSyncPolicy.NEVER, False, False, False),
])
def test_remote_input_tree_policies(tmp_path, policy, required, reverse, missing_pattern, transfer_log, monkeypatch):
    from kkrunner.files.queries import file_digest

    local, remote = paired_directories(tmp_path)
    for root, content in ((local, "new"), (remote, "old")):
        (root / "tree").mkdir()
        (root / "tree/data").write_text(content)
        (root / "tree/common").write_text("same")
    (local / "tree/empty").mkdir()
    (local / "tree/new").write_text("new member")
    (remote / "tree/obsolete").write_text("retained")
    (local / "literal").write_text("new")
    (remote / "literal").write_text("old")
    (local / "new-literal").write_text("new")
    observations = []
    original = file_session_module._local_stat

    def observe(path, **kwargs):
        observations.append(Path(path))
        return original(path, **kwargs)

    monkeypatch.setattr(file_session_module, "_local_stat", observe)
    declarations = (FileSpec("tree", kind="directory"), "tree/data", "literal",
                    FileSpec("new-literal", optional=policy == FileSyncPolicy.NEVER),
                    FileSpec("tree/obsolete", optional=not required, write=True))
    if missing_pattern:
        (local / "alias").symlink_to(local, target_is_directory=True)
        declarations += ("new-*", FileSpec("missing-*.dat", kind="pattern", optional=True), "alias/missing-*.dat")
    caches, calls, hashes = (), [], []
    target = _OperationLoopbackTransport()
    if policy == FileSyncPolicy.NEVER:
        extra = ("part-one.dat", "input[1].dat", "part-two.dat", "cache-only.dat")
        cache_names = (extra[0], *extra[2:], "cache-tree", "cache-tree/data",
                       "cache-tree/nested", "cache-tree/nested/data")
        for name in (*extra, "input1.dat", "cache-tree/data", "cache-tree/nested/data"):
            path = remote / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        (local / extra[0]).write_text(extra[0])
        declarations += (FileSpec("other-*.dat", kind="pattern"), FileSpec(extra[1]))
        caches = (FileSpec("part-*.dat", kind="pattern", write=True), *extra[2:], FileSpec("cache-tree", kind="directory"),
                  FileSpec("cache-tree/nested", kind="directory"))

        def observe_digest(path, **kwargs):
            hashes.append(str(path))
            return file_digest(path, **kwargs)

        monkeypatch.setattr(queries, "file_digest", observe_digest)

        class Target(_OperationLoopbackTransport):
            def call(self, operation, *args, **kwargs):
                if operation.function is queries.discover_members and "digest" in kwargs:
                    calls.append(args[0])
                return super().call(operation, *args, **kwargs)

        target = Target()
    spec = ExecutionSpec.from_declarations(("unused",), directory=local,
        input_files=declarations[::-1] if reverse else declarations, cache_files=caches,
        **_launch(local, remote, input_files=policy))
    if policy == FileSyncPolicy.ALWAYS and (required or missing_pattern):
        from kkrunner import RunFileState
        run = configured_run(_executor(), spec, tracked=False)
        with pytest.raises(FileNotFoundError, match="input pattern did not match" if missing_pattern else
                           "Local input file does not exist: .*tree/obsolete") as caught:
            (run.run if missing_pattern else run.submit)()
        assert not transfer_log.uploads
        assert (run.state, run.file_state) == (RunState.NEW, RunFileState.FAILED)
        assert run.record.file_failure_phase == FailurePhase.PREPROCESSING
        assert run.backend_id is None and run.exception is caught.value
        assert run.record.execution.directory.remote == str(remote)
        assert run.record.files.mapping == FileMapping(local, remote)
        return
    _, session = mapped_file_session(_executor(target), spec)
    if policy == FileSyncPolicy.NEVER:
        from dataclasses import replace

        # The committed target spelling, not the original local pattern,
        # determines membership; the overlapping cache adds write access.
        declarations = tuple(replace(entry, remote_path=str(remote / "part-*.dat"))
                             if entry.local_path == str(local / "other-*.dat") else entry
                             for entry in session.files.inputs)
        session.record = replace(session.record, files=replace(session.files, input_declarations=declarations))
    _, files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    members = {entry.remote_path: entry for entry in files.inputs}
    assert not members[str(remote / "tree")].optional
    assert not members[str(remote / "tree/common")].optional
    retained = members[str(remote / "tree/obsolete")]
    assert retained.write and retained.optional == (policy == FileSyncPolicy.ALWAYS)
    uploaded = policy in (FileSyncPolicy.ALWAYS, FileSyncPolicy.CHANGED)
    assert (remote / "tree/data").read_text() == ("new" if uploaded else "old")
    assert transfer_log.uploads.count((local / "tree/data", remote / "tree/data")) == int(uploaded)
    assert transfer_log.uploads.count((local / "tree/common", remote / "tree/common")) == int(policy == FileSyncPolicy.ALWAYS)
    assert (remote / "tree/empty").is_dir() == (policy != FileSyncPolicy.NEVER)
    assert (remote / "tree/new").exists() == (policy != FileSyncPolicy.NEVER)
    assert (remote / "literal").read_text() == ("new" if uploaded else "old")
    assert (remote / "new-literal").exists() == (policy != FileSyncPolicy.NEVER)
    regular_inputs = ("tree/data", "tree/obsolete", "tree/common", "literal")
    if policy == FileSyncPolicy.NEVER:
        from kkrunner.files.fingerprints import file_fingerprint

        regular_inputs += extra[:2]
        selected = members[str(remote / extra[0])]
        assert selected.local_path == str(local / extra[0]) and selected.write and not selected.optional
        assert str(remote / extra[2]) not in members
        assert len(calls) == 1
        assert sorted(hashes) == sorted(str(remote / name) for name in regular_inputs)
        assert dict(files.outputs.cache_baselines) == {
            str(remote / name): file_fingerprint(remote / name) for name in cache_names}
    for name in regular_inputs:
        assert input_version(files, local / name).digest == file_digest(remote / name)
    if policy == FileSyncPolicy.MISSING:
        assert sorted(observations) == sorted((local / "tree/new", local / "new-literal"))
        for name in ("tree/new", "new-literal"):
            assert input_version(files, local / name).digest == file_digest(remote / name)


@pytest.mark.parametrize("input_policy, output_policy, invalid_tree", [
    ("changed", "changed", False), ("never", "changed", False),
    ("changed", "never", False), ("never", "missing", False),
    ("never", "always", False), ("never", "missing", True),
])
def test_remote_cache_transfers_only_changed_members_and_needed_directories(
    tmp_path, transfer_log, input_policy, output_policy, invalid_tree,
):
    import os
    from ._helpers import discover_fixture, collect_fixture
    from kkrunner.client.file_access import deletion_candidates

    local, remote = paired_directories(tmp_path)
    names = ("unchanged-cache.dat", "mtime-cache.dat", "replaced-cache.dat")
    for name in names:
        (local / name).write_text("old" if name == names[2] else "same")
        if input_policy == "never":
            (remote / name).write_text((local / name).read_text())
    trees = ("unchanged-tree", "changed-tree", "new-tree")
    for name in trees[:2]:
        (remote / name).mkdir()
        (remote / name / "data").write_text("cache")
    changed_tree = remote / trees[1]
    gone, changed_kind = changed_tree / "gone", changed_tree / "changed-kind"
    gone.write_text("obsolete")
    changed_kind.write_text("old file")
    output_tree = output_policy == "changed"
    output_declarations = ()
    if output_tree:
        (local / "results").mkdir()
        for name, value in ((".hidden", "same"), ("changed", "old"), ("extra", "preserve")):
            (local / "results" / name).write_text(value)
        required = input_policy == "changed"
        output_declarations = (FileSpec("results/changed", optional=True),
            FileSpec("results/empty", kind="directory", optional=True),
            FileSpec("results", kind="directory", optional=not required),
            FileSpec("results/chang*", kind="pattern", optional=not required))
    if invalid_tree:
        (local / trees[0]).mkdir()
        (local / trees[0] / "data").write_text("local")
        (local / "extra.cache").write_text("local")
        (remote / "extra.cache").write_text("remote")
    spec = ExecutionSpec.from_declarations(("unused",), directory=local,
        output_files=output_declarations,
        cache_files=(*names, *(FileSpec(name, kind="directory") for name in trees),
                     *(("*.cache",) if invalid_tree else ())),
        **_launch(local, remote, input_files=input_policy, output_files=output_policy))
    _, session = mapped_file_session(_executor(), spec)
    _, session.files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    staged = session.files.outputs
    if output_tree:
        (remote / "results/empty").mkdir(parents=True)
        (remote / "results/.hidden").write_text("same")
        (remote / "results/changed").write_text("new")
    gone.unlink()
    if input_policy == "never":
        changed_kind.unlink()
        changed_kind.mkdir()
        (changed_kind / "new").write_text("directory member")
    touched, old = remote / names[1], remote / names[2]
    info = touched.stat()
    os.utime(touched, ns=(info.st_atime_ns, info.st_mtime_ns + 1000000000))
    info = old.stat()
    new = remote / "replacement.tmp"
    new.write_text("new")
    os.utime(new, ns=(info.st_atime_ns, info.st_mtime_ns))
    new.replace(old)
    (remote / trees[1] / "data").write_text("changed cache")
    (remote / trees[2]).mkdir()
    (remote / trees[2] / "data").write_text("new cache")
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    if invalid_tree:
        broken = remote / trees[0]
        (broken / "data").unlink()
        broken.rmdir()
        broken.write_text("not a directory")
        with pytest.raises(ValueError, match="not a directory"):
            discover_and_collect(session, status, sync=False)
        assert not transfer_log.downloads
        assert (local / trees[0] / "data").read_text() == (local / "extra.cache").read_text() == "local"
        assert (local / names[2]).read_text() == "old"
        return
    frozen = discover_fixture(session, status).outputs
    assert frozen.cache_baselines is staged.cache_baselines
    by_path = {entry.remote_path: entry for entry in frozen.caches}
    assert str(gone) not in by_path
    assert str(gone) not in deletion_candidates(session.files, remote=True)
    assert by_path[str(changed_kind)].kind == ("directory" if input_policy == "never" else "file")
    assert str(changed_kind) in dict(staged.cache_baselines) or output_policy == "never"
    assert all(by_path[entry.remote_path] == entry for entry in staged.caches if entry.kind == "file")
    if output_tree:
        assert {entry.local_path for entry in frozen.members} == {
            str(local / "results" / name) for name in ("", "empty", ".hidden", "changed")}
        assert len(frozen.members) == 4
        (remote / "results/changed-later").write_text("not selected")
    result = collect_fixture(session, sync=False)
    if output_tree:
        assert set(map(Path, result.outputs.versions_by_path())) == {local / "results/.hidden", local / "results/changed"}
        assert (local / "results/empty").is_dir()
        assert (local / "results/extra").read_text() == "preserve"
        assert not (local / "results/changed-later").exists()
        assert [pair for pair in transfer_log.downloads if pair[1].is_relative_to(local / "results")] == [
            (remote / "results/changed", local / "results/changed")]
    download_changed = output_policy in ("changed", "always")
    assert [(local / name).read_text() for name in names] == ["same", "same", "new" if download_changed else "old"]
    for name in names:
        assert transfer_log.uploads.count((local / name, remote / name)) == int(input_policy != "never")
        assert transfer_log.downloads.count((remote / name, local / name)) == int(download_changed and name != names[0])
    assert not (local / trees[0]).exists()
    for name in trees[1:]:
        assert (local / name).exists() == (output_policy != "never")
        if output_policy != "never":
            assert (local / name / "data").read_bytes() == (remote / name / "data").read_bytes()


@pytest.mark.parametrize("role, initial", [("input", None), ("output", None), ("output", "different length")])
def test_missing_policy_never_overwrites_a_late_destination(tmp_path, role, initial, transfer_log):
    from kkrunner.files import FileEntry, FileManifest

    local, remote = paired_directories(tmp_path)
    local_file, remote_file = local / "result.dat", remote / "result.dat"
    source, destination = (local_file, remote_file) if role == "input" else (remote_file, local_file)
    source.write_text("remote" if role == "output" else "local")
    replacement = "local!" if role == "output" else "another producer"
    if initial is not None:
        destination.write_text(initial)
    observed = []

    class Target(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            result = super().call(operation, *args, **kwargs)
            if operation.function is _query_files and str(remote_file) in args[0]:
                observed.append(kwargs.get("digest", False))
                if len(observed) == 1:
                    destination.write_text(replacement)
            return result

    if role == "input":
        spec = ExecutionSpec.from_declarations(("unused",), directory=local,
            input_files=(local_file.name,), **_launch(local, remote, input_files=FileSyncPolicy.MISSING))
        _, session = mapped_file_session(_executor(Target()), spec)
        with pytest.raises(FileExistsError, match="exist"):
            file_session_module.prepare_submission(session.record, spec=spec, sync=False)
        assert list(remote.iterdir()) == [destination]
    else:
        files = FileManifest(outputs=OutputFiles(declarations=(FileEntry(local_file, remote_file),)),
            mapping=FileMapping(local, remote), output_sync=FileSyncPolicy.MISSING)
        session = file_fixture(Target(), files)
        status = ExecutionStatus(RunState.FINISHED, return_code=0)
        if initial is None:
            with pytest.raises(FileExistsError):
                discover_and_collect(session, status, sync=False)
        else:
            discover_and_collect(session, status, sync=False)
        assert observed == [False if initial is None else {str(remote_file): len(initial)}]
        assert any(path == destination for _, path in transfer_log.downloads) == (initial is None)
        entry, = ordinary_outputs(session.files.outputs)
        assert entry.availability_state == ("failed" if initial is None else "skipped")
        assert entry.version is None
    assert destination.read_text() == replacement


@pytest.mark.parametrize("kind", ("file", "symlink", "dangling"))
def test_directory_transfer_rejects_non_directory_local_path(tmp_path, kind):
    from kkrunner.files.manifest import FileEntry, FileManifest
    from kkrunner.files.availability import materialize_inputs

    local, remote = tmp_path / "local", tmp_path / "remote"
    remote.mkdir()
    (remote / "data").write_text("remote")
    if kind == "file":
        local.write_text("local")
    else:
        destination = tmp_path / "other"
        if kind == "symlink":
            destination.mkdir()
            (destination / "data").write_text("local")
        local.symlink_to(destination, target_is_directory=True)

    mapping = FileMapping(tmp_path, tmp_path)
    entry = FileEntry(local, remote, kind="tree")
    target = LoopbackFileTransfer()
    for role in ("input", "output"):
        files = FileManifest(input_declarations=(entry,) if role == "input" else (),
                             outputs=OutputFiles(declarations=(entry,) if role == "output" else ()),
                             mapping=mapping, input_sync=FileSyncPolicy.ALWAYS, output_sync=FileSyncPolicy.ALWAYS)
        with pytest.raises(ValueError, match="directory"):
            if role == "input":
                materialize_inputs(files, remote_target=target, separate=True)
            else:
                discover_and_collect(file_fixture(target, files), ExecutionStatus(RunState.FINISHED, return_code=0))
        assert (remote / "data").read_text() == "remote"
        if kind == "file":
            assert local.read_text() == "local"
        else:
            assert local.is_symlink()
            if kind == "symlink":
                assert (destination / "data").read_text() == "local"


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
    files = FileManifest(
        outputs=OutputFiles(declarations=(FileEntry(destination, mapped, kind="tree" if tree else "file"),)),
        mapping=FileMapping(local, remote), output_sync=FileSyncPolicy.ALWAYS)
    from kkrunner.runs.records import RunRecord
    from kkrunner.runs.processing import finish_files

    record = RunRecord.new(directory=local, remote_directory=remote, target=_OperationLoopbackTransport(),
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
        if tree:
            assert not ordinary_outputs(outputs)
            failed, = outputs.failed_declarations
        else:
            failed, = ordinary_outputs(outputs)
        assert failed.local_path == str(destination) and failed.availability_state == "failed"
    assert source.read_bytes() == b"payload"


@pytest.mark.parametrize("policy, processed", [
    *((policy, False) for policy in FileSyncPolicy),
    (FileSyncPolicy.NEVER, True),
])
def test_remote_run_preserves_target_input_identity_and_hashes_only_requested_files(tmp_path, monkeypatch, transfer_log, policy, processed):
    local, remote = paired_directories(tmp_path)
    primary, auxiliary, remote_only = "main.dat", "aux.dat", "remote-only.dat"
    (local / primary).write_text("local input" if processed else "same")
    (remote / primary).write_text("already on target" if processed else "same")
    expected = queries.file_digest(remote / primary)
    if processed:
        (remote / "cache.dat").write_text("old cache")
    (local / auxiliary).write_text("new")
    (remote / auxiliary).write_text("old")
    (remote / remote_only).write_text("existing")
    original = queries.file_digest
    hashed = []

    def observe(path, **kwargs):
        hashed.append(Path(path).name)
        return original(path, **kwargs)

    monkeypatch.setattr(queries, "file_digest", observe)
    run = configured_run(_executor(), ExecutionSpec.from_declarations(
        (sys.executable, "-c", "from pathlib import Path; "
         "assert Path('remote-only.dat').read_text() == 'existing'; "
         "import sys; assert sys.argv[1:] == " + repr([str(remote / primary), str(remote / auxiliary), "absent.dat"])
         + ("; Path('main.dat').write_text('changed'); Path('cache.dat').write_text('new cache')" if processed else ""),
         primary, auxiliary, "absent.dat"),
        directory=local,
        input_file=primary,
        input_files=("aux*.dat", FileSpec(remote_only, optional=policy == FileSyncPolicy.ALWAYS),
                     FileSpec("absent.dat", optional=policy != FileSyncPolicy.NEVER),
                     *((FileSpec("missing-input-tree", kind="directory"),) if processed else ())),
        output_files=("missing-output.dat", FileSpec("missing-output-tree", kind="directory")) if processed else (),
        cache_files=("cache.dat",) if processed else (),
        **_launch(local, remote, input_files=policy, output_files="never" if processed else "changed"),
    ), tracked=False, process_result=(lambda outcome: outcome) if processed else None)
    outcome = run.run()
    assert outcome.return_code == 0
    assert outcome.input_file == (None if processed else str(local / primary))
    assert run.record.files.input_declarations is None
    assert {Path(entry.local_path).name for entry in run.record.files.inputs} == {primary, auxiliary, remote_only}
    version = input_version(run.record.files, local / primary)
    assert version.digest == expected
    if processed:
        assert not version.is_current(local / primary)
        assert (remote / primary).read_text() == "changed"
        assert (remote / "cache.dat").read_text() == "new cache"
        assert run.record.files.outputs.caches[0].local_path == str(local / "cache.dat")
        assert not list(local.glob("missing-*"))
        assert not transfer_log.uploads and not transfer_log.downloads
        return
    assert input_version(run.record.files, local / remote_only) is None
    assert not (local / remote_only).exists()
    assert (remote / remote_only).read_text() == "existing"
    if policy in (FileSyncPolicy.CHANGED, FileSyncPolicy.ALWAYS):
        assert (remote / auxiliary).read_text() == "new"
    else:
        assert (remote / auxiliary).read_text() == "old"
    assert input_version(run.record.files, local / auxiliary) is None
    assert all(entry.kind == "file" for entry in run.record.files.inputs)
    assert sorted(hashed) == sorted({
        FileSyncPolicy.ALWAYS: [],
        FileSyncPolicy.CHANGED: [primary, auxiliary],
        FileSyncPolicy.MISSING: [primary],
        FileSyncPolicy.NEVER: [primary],
    }[policy])


@pytest.mark.parametrize("remote, policy", [(False, "always"), (True, "always"), (True, "changed")])
def test_output_globs_exclude_protected_and_uncollected_members(tmp_path, transfer_log, remote, policy):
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
        output_files=("*.dat", "file*.pot", FileSpec("scratch.dat", collect=False)),
        mapping=FileMapping(local if remote else tmp_path / "unrelated", target), output_sync=policy)
    seen = []
    run = configured_run(_executor() if remote else execution_configuration(), spec, tracked=False,
        output_listener=lambda text, kind: seen.append((kind, text)))
    def validate(files):
        member, = files.inputs
        assert files.input_declarations is None
        assert member.local_path == str(local / "file[1].pot") and member.kind == "file"
        assert member.availability_state == "available"
        (producer / "file-late.pot").write_text("late input")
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

