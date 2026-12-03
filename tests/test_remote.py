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
    (True, False, "cancel"), (True, False, "download"),
])
def test_execution_stages_declared_inputs_streams_and_collects(tmp_path, transfer_log, monkeypatch, direct, detached, failure):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from kkrunner import RunFileState
    from kkrunner.backends import DirectBackend
    from kkrunner.files import transport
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
              + ("pathlib.Path('cache-one.dat').write_text('cache'); " if not direct else "")
              + f"raise SystemExit({17 if failure == 'download' else 0})"),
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
    assert Path(run.record.execution.directory.remote) == target_dir
    assert (target_dir / "start.pot").read_text() == "potential"
    assert transfer_log.uploads.count((input_path, target_dir / input_path.name)) == 1
    assert len(home_queries) == int(not direct)


@pytest.mark.parametrize("policy, all_digests", [
    *((policy, False) for policy in FileSyncPolicy), (FileSyncPolicy.NEVER, True),
])
def test_remote_input_tree_policies(tmp_path, policy, all_digests, transfer_log, monkeypatch):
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
    observations = Mock(wraps=queries.file_observation)
    monkeypatch.setattr(queries, "file_observation", observations)
    declarations = (FileSpec("tree", kind="directory"), "tree/data", "literal",
                    FileSpec("new-literal", optional=policy == FileSyncPolicy.NEVER),
                    FileSpec("tree/obsolete", optional=policy != FileSyncPolicy.MISSING, write=True))
    if not all_digests:
        (remote / "remote-only.dat").write_text("existing")
        declarations += ("tree/d*", FileSpec("remote-only.dat", optional=policy == FileSyncPolicy.ALWAYS),
                         FileSpec("absent.dat", optional=policy != FileSyncPolicy.NEVER))

    caches, calls = (), []
    target = LoopbackFileTransfer()
    if all_digests:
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

        class Target(LoopbackFileTransfer):
            def call(self, operation, *args, **kwargs):
                if operation.function is queries.discover_members and "digest" in kwargs:
                    calls.append(args[0])
                return super().call(operation, *args, **kwargs)

        target = Target()
    no_sync = policy == FileSyncPolicy.NEVER and not all_digests
    primary = "tree/common"
    output_declarations = ()
    if no_sync:
        (local / primary).write_text("different local input")
        (remote / "cache.dat").write_text("old cache")
        declarations += (FileSpec("missing-input-tree", kind="directory"),)
        output_declarations = ("missing-output.dat", FileSpec("missing-output-tree", kind="directory"))
        caches = ("cache.dat",)
    original_digest = file_digest(remote / primary)
    hashes = Mock(wraps=file_digest)
    monkeypatch.setattr(queries, "file_digest", hashes)
    command = (sys.executable, "-c", "from pathlib import Path; import sys; "
        "assert Path('remote-only.dat').read_text() == 'existing'; "
        "assert sys.argv[1:] == " + repr([str(remote / primary), str(remote / "tree/data"), "absent.dat"])
        + ("; assert Path('tree/common').read_text() == 'same'; Path('tree/common').write_text('changed'); "
           "Path('cache.dat').write_text('new cache')" if no_sync else ""),
        primary, "tree/data", "absent.dat")
    spec = ExecutionSpec.from_declarations(("unused",) if all_digests else command, directory=local,
        input_file=None if all_digests else primary,
        input_files=declarations[::-1] if policy == FileSyncPolicy.CHANGED else declarations,
        output_files=output_declarations, cache_files=caches,
        **_launch(local, remote, input_files=policy, output_files="never" if no_sync else "changed"))
    if policy == FileSyncPolicy.ALWAYS:
        from kkrunner import RunFileState

        alias = local / "alias"
        alias.symlink_to(local, target_is_directory=True)
        required = (*declarations[:4], FileSpec("tree/obsolete", write=True), *declarations[5:])
        # Reuse the populated namespace, but each rejected submission gets its own Run.
        for inputs, method, diagnostic in (
            (required[::-1], "submit", "Local input file does not exist: .*tree/obsolete"),
            ((*declarations, "new-*", FileSpec("missing-*.dat", kind="pattern", optional=True), "alias/missing-*.dat"),
             "run", "input pattern did not match"),
        ):
            invalid = ExecutionSpec.from_declarations(command, directory=local, input_file="tree/common",
                input_files=inputs, **_launch(local, remote, input_files=policy))
            run = configured_run(_executor(), invalid, tracked=False)
            with pytest.raises(FileNotFoundError, match=diagnostic) as caught:
                getattr(run, method)()
            assert not transfer_log.uploads
            assert (run.state, run.file_state, run.record.file_failure_phase) == (RunState.NEW, RunFileState.FAILED, FailurePhase.FILES)
            assert run.backend_id is None and run.exception is caught.value
            assert run.record.execution.directory.remote == str(remote)
            assert run.record.files.mapping == FileMapping(local, remote)
            run.close()
        alias.unlink()
        hashes.reset_mock()
        observations.reset_mock()
    if all_digests:
        _, session = mapped_file_session(_executor(target), spec)
        from dataclasses import replace

        # The committed target spelling, not the original local pattern,
        # determines membership; the overlapping cache adds write access.
        declarations = tuple(replace(entry, remote_path=str(remote / "part-*.dat"))
                             if entry.local_path == str(local / "other-*.dat") else entry
                             for entry in session.files.inputs)
        session.record = replace(session.record, files=replace(session.files, input_declarations=declarations))
        _, files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    else:
        run = configured_run(_executor(target), spec, tracked=False,
            process_result=(lambda outcome: outcome) if no_sync else None)
        outcome = run.run()
        assert outcome.return_code == 0 and outcome.input_file == (None if no_sync else str(local / primary))
        files = run.record.files
        assert files.input_declarations is None
        version = input_version(files, local / primary)
        assert version.digest == original_digest
        if no_sync:
            assert not version.is_current(local / primary)
            assert (remote / primary).read_text() == "changed"
            assert (remote / "cache.dat").read_text() == "new cache"
            assert files.outputs.caches[0].local_path == str(local / "cache.dat")
            assert not any("missing-" in entry.local_path for entry in files.inputs)
            assert not list(local.glob("missing-*")) and not transfer_log.uploads and not transfer_log.downloads
        assert all(entry.version is None or entry.version.digest is None for entry in files.inputs if entry.local_path != str(local / "tree/common"))
        assert not (local / "remote-only.dat").exists()
        assert (remote / "remote-only.dat").read_text() == "existing"
        expected_hashes = {FileSyncPolicy.ALWAYS: [], FileSyncPolicy.CHANGED: ["literal", "data", "common"],
            FileSyncPolicy.MISSING: ["common"], FileSyncPolicy.NEVER: ["common"]}[policy]
        assert sorted(Path(c.args[0]).name for c in hashes.call_args_list) == sorted(expected_hashes)
    members = {entry.remote_path: entry for entry in files.inputs}
    if not all_digests:
        assert str(remote / "remote-only.dat") in members and str(remote / "absent.dat") not in members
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
    if all_digests:
        from kkrunner.files.fingerprints import file_fingerprint

        regular_inputs = ("tree/data", "tree/obsolete", "tree/common", "literal", *extra[:2])
        selected = members[str(remote / extra[0])]
        assert selected.local_path == str(local / extra[0]) and selected.write and not selected.optional
        assert str(remote / extra[2]) not in members
        assert len(calls) == 1
        assert sorted(str(c.args[0]) for c in hashes.call_args_list) == sorted(str(remote / name) for name in regular_inputs)
        observed = {entry.remote_path: entry for entry in files.input_members}
        for name in cache_names:
            entry = observed[str(remote / name)]
            if (remote / name).is_dir():
                assert entry.kind == "directory"
            else:
                assert entry.version.fingerprint == file_fingerprint(remote / name)
        for name in regular_inputs:
            assert input_version(files, local / name).digest == file_digest(remote / name)
    if policy == FileSyncPolicy.MISSING:
        assert all(members[str(remote / name)].version is not None
                   for name in ("tree/new", "new-literal"))


@pytest.mark.parametrize("input_policy, output_policy, invalid_tree", [
    ("changed", "changed", False), ("never", "changed", False),
    ("changed", "never", False), ("never", "missing", False),
    ("never", "always", False), ("never", "missing", True),
])
def test_remote_cache_transfers_only_changed_members_and_needed_directories(
    tmp_path, transfer_log, input_policy, output_policy, invalid_tree, monkeypatch,
):
    import os
    from ._helpers import collect_fixture
    from kkrunner.client.file_access import deletion_candidates
    from kkrunner.files import transport
    from unittest.mock import Mock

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
    output_tree = not invalid_tree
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
    staged = session.files
    from kkrunner.files.fingerprints import file_fingerprint
    from kkrunner.files.manifest import FileManifest
    from dataclasses import asdict
    import json
    session.files = FileManifest.from_dict(json.loads(json.dumps(asdict(staged))))
    before = {entry.remote_path: entry for entry in session.files.input_members}
    assert all(before[str(remote / name)].version.fingerprint == file_fingerprint(remote / name)
               for name in names)
    assert all(before[str(remote / name)].cache_only for name in names)
    assert str(remote / trees[2]) not in before
    if output_tree:
        (remote / "results/empty").mkdir(parents=True)
        (remote / "results/.hidden").write_text("same")
        (remote / "results/changed").write_text("new content")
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
        with pytest.raises(OSError, match="not a directory"):
            discover_and_collect(session, status, sync=False)
        assert (local / trees[0] / "data").read_text() == (local / "extra.cache").read_text() == "local"
        assert (local / names[2]).read_text() == "old"
        assert (local / trees[1] / "data").read_text() == "changed cache"
        assert (local / trees[2] / "data").read_text() == "new cache"
        return
    from dataclasses import replace
    from kkrunner.files import FileEntry, FileVersion
    def additional(role):
        entries = []
        for name, state, content in (("present", "pending", "same"), ("dir", "pending", None),
                                     ("done", "available", "published"), ("skipped", "skipped", None),
                                     ("absent", "pending", None)):
            path = local / f"{role}-{name}"
            source = remote / path.name
            if name == "dir":
                source.mkdir()
                if role == "output":
                    path.mkdir()
            else:
                source.write_text("same" if name == "present" else "data")
                if content is not None:
                    path.write_text(content)
            entries.append(FileEntry(path, source, kind="directory" if name == "dir" else "file",
                availability_state=state, version=FileVersion.capture(path) if name == "done" and role == "output" else None))
        return tuple(entries)

    # Additional members belong to the declaration phase, never to an
    # already frozen delivery. This replaces the separate policy matrix.
    extra_outputs, extra_caches = additional("output"), additional("cache")
    outputs = session.files.outputs
    session.files = session.files.with_outputs(replace(outputs, declarations=(*outputs.declarations, *extra_outputs),
                                                       caches=(*outputs.caches, *extra_caches)))
    query = Mock(wraps=transport.query_target_files)
    monkeypatch.setattr(transport, "query_target_files", query)

    def checkpoint(frozen_files):
        frozen = frozen_files.outputs
        assert frozen_files.input_members == staged.input_members
        assert frozen.captured_at is not None
        by_path = {entry.remote_path: entry for entry in frozen.caches}
        assert str(gone) not in by_path
        assert str(gone) not in deletion_candidates(frozen_files, remote=True)
        assert by_path[str(changed_kind)].kind == ("directory" if input_policy == "never" else "file")
        assert before[str(changed_kind)].kind == "file"
        assert all(by_path[entry.remote_path].kind == entry.kind
                   for entry in staged.outputs.caches if entry.kind == "file")
        if output_tree:
            assert {entry.local_path for entry in frozen.members if Path(entry.local_path).is_relative_to(local / "results")} == {
                str(local / "results" / name) for name in ("", "empty", ".hidden", "changed")}
            (remote / "results/changed-later").write_text("not selected")
        return frozen_files

    result = collect_fixture(session, sync=False, checkpoint=checkpoint)
    query.assert_not_called()
    for role, selected, extra in (("output", result.outputs.members, extra_outputs), ("cache", result.outputs.caches, extra_caches)):
        by_path = {entry.local_path: entry for entry in selected}
        present = "skipped" if role == "cache" and output_policy == "missing" else "available"
        absent = "skipped" if output_policy == "never" else "available"
        assert [by_path[entry.local_path].availability_state for entry in extra] == [
            present, "available" if role == "output" else absent, "available", "skipped", absent]
        assert (local / f"{role}-done").read_text() == "published"
        assert not (local / f"{role}-skipped").exists()
        assert (local / f"{role}-absent").exists() == (output_policy != "never")
        assert (local / f"{role}-dir").is_dir() == (role == "output" or output_policy != "never")
    if output_tree:
        tree_versions = {Path(path) for path in result.outputs.versions_by_path() if Path(path).is_relative_to(local / "results")}
        changed = output_policy in ("always", "changed")
        assert tree_versions == {local / "results/.hidden"} | ({local / "results/changed"} if changed else set())
        assert (local / "results/empty").is_dir() == (output_policy != "never")
        assert (local / "results/changed").read_text() == ("new content" if changed else "old")
        assert (local / "results/extra").read_text() == "preserve"
        assert not (local / "results/changed-later").exists()
        expected = [".hidden", "changed"] if output_policy == "always" else ["changed"] if changed else []
        assert {pair for pair in transfer_log.downloads if pair[1].is_relative_to(local / "results")} == {
            (remote / "results" / name, local / "results" / name) for name in expected}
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


@pytest.mark.parametrize("kind", ("file", "symlink", "dangling"))
def test_directory_transfer_rejects_non_directory_local_path(tmp_path, kind):
    from kkrunner.files.manifest import FileEntry, FileManifest
    from kkrunner.client.file_session import collect_files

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
        with pytest.raises(OSError if role == "output" and kind == "file" else ValueError, match="directory"):
            if role == "input":
                collect_files(target, files, phase="input", sync=False)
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

        materialized = materialize_local_manifest(files)
        assert materialized.input.version is materialized.outputs.stdout.version is None
        observed = FileVersion.capture(stream, digest=False)
        with monkeypatch.context() as patch:
            patch.setattr(versions, "file_fingerprint", no_stat)
            fresh = capture_local_manifest(files, versions={str(stream): observed})
        discover = file_session_module.discover_members
        def add_late_member(*args, **kwargs):
            result = discover(*args, **kwargs)
            (local / "result-later.dat").write_text("appeared after discovery")
            return result
        with monkeypatch.context() as patch:
            patch.setattr(versions, "file_fingerprint", no_stat)
            patch.setattr(file_session_module, "discover_members", add_late_member)
            observed_capture, error = file_session_module.collect_results(LocalTarget(), files, sync=False)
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
