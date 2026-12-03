from kkrunner.execution import ExecutionStatus
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from kkrunner.backends.config import BackendConfig
from kkrunner.files import transfer
from kkrunner.runs import FailurePhase
from pathlib import Path
from dataclasses import replace
from kkrunner import RunStore, RunManager

from tests._helpers import paired_directories, reserve_submitting, assert_observation_available, released_call, forbidden
from tests._helpers import named_outputs, ordinary_outputs
from tests._helpers import execution_configuration

from kkrunner.files import OutputFiles
from ._helpers import collect_fixture, discover_fixture, file_fixture

import asyncio

import pytest

from ._helpers import save_snapshot

from kkrunner import RunFileState
from kkrunner import RunState
from kkrunner.files import FileEntry, FileManifest, FileVersion
from kkrunner.files.manifest import FileMapping, FileSyncPolicy
from kkrunner.targets import SshTarget, LocalTarget
from kkrunner.runs.processing import finish_files
from kkrunner.runs import RunRecord

from .transfer_helpers import LoopbackFileTransfer, local_query_files
from kkrunner.files import transport as file_transport


@pytest.fixture(autouse=True)
def loopback_file_transport(monkeypatch):
    """Use a persistable SSH configuration with local filesystem primitives.

    This test verifies historical path mapping, not the SSH process protocol.
    """
    monkeypatch.setattr(file_transport, "query_target_files", local_query_files)

    from kkrunner.files.queries import discover_members
    from kkrunner.files.transfer import archive_compressions, send_archive

    original_sync = SshTarget.call

    def call_sync(self, operation, *args, **kwargs):
        if operation.function in (discover_members, archive_compressions):
            return LocalTarget().call(operation, *args, **kwargs)
        return original_sync(self, operation, *args, **kwargs)

    monkeypatch.setattr(SshTarget, "call", call_sync)
    original_stream = SshTarget.call_stream

    def call_stream(self, operation, *args, **kwargs):
        if operation.function is send_archive:
            return LoopbackFileTransfer().call_stream(operation, *args, **kwargs)
        return original_stream(self, operation, *args, **kwargs)

    monkeypatch.setattr(SshTarget, "call_stream", call_stream)




def _history(tmp_path, files, *, state=RunState.FINISHED, file_state=RunFileState.DONE,
             manager=None, backend=None, return_code=None, file_failure_phase=None, file_message=None, **fields):
    mapping = files.mapping
    manager = manager or RunManager(RunStore(tmp_path / "runs"))
    return manager, save_snapshot(RunRecord.new(
        directory=mapping.local_root, remote_directory=mapping.remote_root,
        target=SshTarget("loopback"), files=files, backend=backend, **fields),
        store=manager.store, state=state, file_state=file_state, return_code=return_code, backend_id="historical",
        file_failure_phase=file_failure_phase, file_message=file_message)


def _recorded(local, remote, name, *, source=None, digest=True):
    path, target = local / name, remote / (source or name)
    path.write_text(name)
    version = FileVersion.capture(path, digest=digest)
    path.unlink()
    target.write_text(name)
    return FileEntry(path, target, version=version)


@pytest.mark.parametrize("failure", [None, "collision", "transfer", "history"])
def test_historical_transfer_does_not_hold_submission_locks(tmp_path, monkeypatch, failure):
    """The same temporary reservation protects all paths without holding submission locks."""
    from kkrunner import MemoryRunStore
    from kkrunner.runs import DuplicateSubmissionError
    from kkrunner.files.transfer import send_archive

    disk, memory = RunStore(tmp_path / "runs"), MemoryRunStore()
    manager = RunManager(disk, conflict_stores=(memory,))
    other = RunManager(memory, conflict_stores=(disk,))
    work, remote = paired_directories(tmp_path)
    entry, second = (_recorded(work, remote, name) for name in ("result[1].dat", "result[2].dat"))
    files = FileManifest(mapping=FileMapping(work, remote, filesystem_id="cluster-fs"),
        outputs=named_outputs((second,), stdout=entry, concrete=True, captured_at="2026-10-13T08:00:00+00:00"))
    manager, record = _history(tmp_path, files, manager=manager, backend=BackendConfig("removed-backend"), return_code=0)
    path, source = Path(entry.local_path), Path(entry.remote_path)
    target = record.execution.target
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions",
                        forbidden("File retrieval must not reconstruct a backend"))
    if failure is None:
        directory_reader = RunRecord.new(directory=work, files=FileManifest(
            input_declarations=(FileEntry(work, kind="directory"),)))
        _, input_history = _history(tmp_path, FileManifest(
            input_declarations=(FileEntry(path, source),), mapping=record.files.mapping),
            manager=manager, state=RunState.FAILED)
        abandoned = manager.reserve(directory_reader)
        with disk.observation_lock(abandoned):
            for historical in (record, input_history):
                with pytest.raises(DuplicateSubmissionError):
                    manager.retrieve_result_files(historical)
                assert not path.exists()
            path.write_text("already available")
            assert manager.retrieve_result_files(input_history) == input_history
            assert path.read_text() == "already available"
            path.unlink()
        assert manager.refresh((abandoned,))[0].file_state == RunFileState.FAILED
        previous_history = disk.runs()
        check = manager._check_conflicts

        def interrupt(*args):
            check(*args)
            raise KeyboardInterrupt

        with monkeypatch.context() as patch:
            patch.setattr(manager, "_check_conflicts", interrupt)
            with pytest.raises(KeyboardInterrupt):
                manager.retrieve_result_files(record)
        assert disk.runs() == previous_history
        assert not path.exists()
        assert_observation_available(disk, record)
    previous_history = disk.runs()
    downloading, release = Event(), Event()
    original_stream = SshTarget.call_stream

    def download(target, operation, *args, **kwargs):
        if operation.function is not send_archive:
            return original_stream(target, operation, *args, **kwargs)
        downloading.set()
        assert release.wait(5)
        result = original_stream(target, operation, *args, **kwargs)
        if failure == "collision":
            path.write_text("another producer")
        return result

    monkeypatch.setattr(SshTarget, "call_stream", download)
    independent = RunManager(RunStore(tmp_path / "independent"))
    writer = RunRecord.new(directory=work, files=FileManifest(outputs=named_outputs(stdout=FileEntry(path))))
    reader = RunRecord.new(directory=work, files=FileManifest(input_declarations=(FileEntry(path),)))
    assert not manager.conflicts(writer)

    root = tmp_path / "remote-writer"
    remote_writer = RunRecord.new(directory=root, remote_directory=remote, target=target,
        files=FileManifest(mapping=FileMapping(root, remote, filesystem_id="cluster-fs"),
            outputs=OutputFiles(declarations=(FileEntry(root / path.name, source),)),
            input_sync=FileSyncPolicy.NEVER))

    def submit():
        # The complete namespace/read-write conflict matrix is covered by test_conflict_details.
        for proposed in (writer, remote_writer):
            with pytest.raises(DuplicateSubmissionError):
                reserve_submitting(other, proposed)
        unrelated = RunRecord.new(directory=work, files=FileManifest.from_declarations(
            directory=work, output_file="unrelated.out"))
        assert reserve_submitting(other, unrelated).state == RunState.SUBMITTING

    published = []
    publish = transfer._publish_staged_file

    def interrupt_second(temporary, destination, **kwargs):
        if published:
            raise KeyboardInterrupt
        result = publish(temporary, destination, **kwargs)
        published.append(str(destination))
        return result

    def fail_history_write(candidate, updater):
        assert all(member.availability_state == "available" for member in updater(candidate).files.outputs.entries)
        raise OSError("history is read-only")

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as pool:
        if failure == "transfer":
            patch.setattr(transfer, "_publish_staged_file", interrupt_second)
        elif failure == "history":
            patch.setattr(disk, "_update", fail_history_write)
        with released_call(pool, release.set, manager.retrieve_result_files, record) as future:
            assert downloading.wait(5)
            assert not path.exists()
            assert disk.runs() == previous_history == manager.file_reference_records()
            assert not memory.runs()
            reservation, = independent.conflicts(writer)
            if failure is None:
                assert manager.conflicts(writer) == other.conflicts(writer) == (reservation,)
                assert manager.conflicts(reader) == (reservation,)
                with pytest.raises(DuplicateSubmissionError):
                    reserve_submitting(independent, writer)
                pool.submit(submit).result(timeout=3)
        if failure in ("transfer", "history"):
            with pytest.raises(KeyboardInterrupt if failure == "transfer" else OSError,
                               match="history is read-only" if failure == "history" else None):
                future.result(timeout=5)
        else:
            assert future.result(timeout=5) == disk.get(record.id)
    restored = disk.get(record.id)
    if failure == "history":
        assert restored == record
        for member in (entry, second):
            destination = Path(member.local_path)
            assert destination.read_text() == destination.name
            destination.unlink()
    elif failure == "transfer":
        assert len(published) == 1
        for member in restored.files.outputs.entries:
            destination = Path(member.local_path)
            assert (member.availability_state == "available") == destination.exists() == (member.local_path in published)
    if failure in ("transfer", "history"):
        restored = RunManager().retrieve_result_files(restored)
    assert restored.state == RunState.FINISHED and restored == disk.get(record.id)
    assert path.read_text() == ("another producer" if failure == "collision" else path.name)
    assert Path(second.local_path).read_text() == Path(second.local_path).name
    assert restored.files.outputs.stdout.availability_state == ("failed" if failure == "collision" else "available")
    assert restored.files.outputs.entries == tuple(replace(member,
        availability_state="failed" if failure == "collision" and member == entry else "available",
        **({"availability_message": restored.files.outputs.stdout.availability_message}
           if failure == "collision" and member == entry else {})) for member in record.files.outputs.entries)
    assert restored.files.outputs.versions_by_path() == record.files.outputs.versions_by_path()
    assert not tuple(work.glob(".*.tmp"))
    assert {r.id for r in disk.runs()} == {r.id for r in previous_history}
    assert reservation not in independent.conflicts(writer)


@pytest.mark.parametrize("state, route, failure", [
    (RunState.CANCELLED, "refresh", "partial"), (RunState.FINISHED, "collect", "partial"),
    (RunState.FINISHED, "refresh", "connection"),
])
def test_ended_file_collection_persists_partial_manifest(tmp_path, monkeypatch, state, route, failure):
    from subprocess import CalledProcessError
    from kkrunner.backends import SupervisedBackend
    from kkrunner.files.queries import discover_members
    from kkrunner.files.transfer import send_archive

    local, remote = paired_directories(tmp_path)
    names = ("stdout", "stderr", "first.dat", "second.dat")
    for name in names:
        (remote / name).write_text(name)
    (remote / "empty").mkdir()
    directory = FileEntry(local / "empty", remote / "empty", kind="tree")
    optional = FileEntry(local / "optional[1].dat", remote / "optional[1].dat", optional=True)
    patterns = tuple(FileEntry(local / name, remote / name, kind="pattern", optional=name.startswith("empty"))
                     for name in ("*.dat", "first*.dat", "empty*.dat"))
    files = FileManifest(outputs=named_outputs((optional, directory, *patterns),
        stderr=FileEntry(local / "stderr", remote / "stderr"),
        stdout=FileEntry(local / "stdout", remote / "stdout")), mapping=FileMapping(local, remote),
        output_sync=FileSyncPolicy.ALWAYS)
    client = execution_configuration(SupervisedBackend, target=SshTarget("loopback"))
    processing = state == RunState.FINISHED and failure == "partial"
    manager, record = _history(tmp_path, files, state=RunState.RUNNING, file_state=RunFileState.WAITING,
        backend=client.backend, processing_required=processing)
    status = ExecutionStatus(state, return_code=0 if processing else None)
    error = (OSError("connection lost") if failure == "connection" else
             CalledProcessError(255, ["ssh", "download"]) if route == "refresh" else OSError("stdout transfer failed"))
    publish, call, stream = transfer._publish_staged_file, SshTarget.call, SshTarget.call_stream
    acknowledgements, attempts = [], []
    retry = False

    def fail_publication(temporary, destination, **kwargs):
        if failure == "partial" and not retry and destination == local / "stdout":
            raise error
        return publish(temporary, destination, **kwargs)

    def observe(target, operation, *args, **kwargs):
        if operation.method == "status":
            assert not retry
            return [{"state": state.value, "return_code": status.return_code}]
        if operation.method == "acknowledge":
            acknowledgements.append(args[0])
            return True
        assert not retry or operation.function is not discover_members
        return call(target, operation, *args, **kwargs)

    def download(target, operation, *args, **kwargs):
        if operation.function is send_archive:
            saved = manager.store.get(record.id)
            assert saved.file_state == RunFileState.FINALIZING
            assert saved.files.outputs.declarations is None
            assert {Path(entry.local_path).name for entry in saved.files.outputs.entries
                    if entry.kind == "file" and entry.availability_state != "skipped"} == set(names)
            attempts.append(set(Path(name).name for name in kwargs["files"]))
            if failure == "connection" and not retry:
                raise error
        return stream(target, operation, *args, **kwargs)

    monkeypatch.setattr(transfer, "_publish_staged_file", fail_publication)
    monkeypatch.setattr(SshTarget, "call", observe)
    monkeypatch.setattr(SshTarget, "call_stream", download)
    updated = (manager.refresh((record,), retrieve_ended=True)[0] if route == "refresh"
               else manager.collect_files(record.update_native(status)))
    manager = RunManager(RunStore(tmp_path / "runs"))
    saved = manager.store.get(record.id)
    assert saved == updated
    assert (saved.state, saved.file_state) == (state, RunFileState.FAILED)
    stdout = saved.files.outputs.stdout
    assert (stdout.version, stdout.availability_state, stdout.availability_message) == (None, "failed", str(error))
    assert saved.files.outputs.captured_at is None
    assert not (local / "stdout").exists()
    assert not manager.reconcile_acknowledgements(saved) and not acknowledgements
    if failure == "partial":
        assert saved.files.outputs.stderr.version.is_current(local / "stderr")
        (remote / "stderr").unlink()
    else:
        assert list(local.iterdir()) == [local / "empty"]
    assert next(entry.availability_state for entry in saved.files.outputs.entries if entry.kind == "directory") == "available"
    (local / "empty").rmdir()
    (remote / "first-later.dat").write_text("later")
    (remote / "empty-new.dat").write_text("later")
    (remote / "optional[1].dat").write_text("later")
    retry = True

    finished = manager.collect_files(saved)
    assert (finished.state, finished.return_code) == (state, status.return_code)
    assert finished.file_state == (RunFileState.READY if processing else RunFileState.DONE)
    assert finished.execution == saved.execution
    assert acknowledgements == ["historical"]
    assert {p.name: p.read_text() for p in local.iterdir() if p.is_file()} == {name: name for name in names}
    assert (local / "empty").is_dir()
    assert all(version.is_current(path) for path, version in finished.files.outputs.versions_by_path().items())
    assert attempts[0] == set(names)
    assert attempts[-1] == (set(names) if failure == "connection" else {"stdout"})


@pytest.mark.parametrize("scenario", ["changed", "required", "optional", "failed", "unknown_code"])
def test_frozen_collection_preserves_published_members_and_requirements(tmp_path, scenario):
    from kkrunner.files.versions import FileVersionCaptureError

    local, remote = paired_directories(tmp_path)
    first, second = local / "first-1.dat", local / "second-1.dat"
    for path in (first, second):
        (remote / path.name).write_text(path.name)
    patterns = tuple(FileEntry(local / pattern, remote / pattern, kind="pattern",
                               optional=scenario == "optional")
                     for pattern in ("*-1.dat", "second-*.dat"))
    literals = ()
    if scenario != "changed":
        optionalities = ((False, True), (True, False)) if scenario == "required" else ((scenario == "optional",),)
        for index, flags in enumerate(optionalities):
            path = local / f"previous-{index}"
            path.write_text("previous result")
            literals += tuple(FileEntry(path, remote / path.name, optional=flag) for flag in flags)
    files = FileManifest(outputs=OutputFiles(declarations=(*literals, *patterns)),
        mapping=FileMapping(local, remote), output_sync=FileSyncPolicy.ALWAYS)
    session = file_fixture(LoopbackFileTransfer(), files)
    code = {"failed": 1, "unknown_code": None}.get(scenario, 0)
    frozen = discover_fixture(session, ExecutionStatus(RunState.FAILED if code == 1 else RunState.FINISHED, return_code=code))
    assert frozen.outputs.declarations is None
    literal_paths = {entry.local_path for entry in literals}
    assert {entry.local_path: entry.optional for entry in frozen.outputs.entries if entry.local_path in literal_paths} == dict.fromkeys(literal_paths, scenario != "required")
    version = None
    if scenario != "required":
        first.write_text(first.name)
        version = FileVersion.capture(first)
        progress = {str(first): {"availability": ("available", None), "version": version}}
        if scenario == "changed":
            progress[str(second)] = {"availability": ("failed", "earlier transfer failed")}
        session.files = frozen.with_outputs(frozen.outputs.publish_results(progress).publish_results(retry_failed=True))
    else:
        (remote / first.name).unlink()
    if scenario == "changed":
        first.write_text("another producer")
    else:
        (remote / second.name).unlink()
    (remote / "second-later.dat").write_text("not selected")
    if scenario == "required":
        for retry in (False, True):
            if retry:
                session.files = session.files.with_outputs(session.files.outputs.publish_results(retry_failed=True))
            with pytest.raises(FileNotFoundError, match="disappeared"):
                collect_fixture(session, sync=False)
            assert session.files.outputs.captured_at is None
            assert all(entry.availability_state == "failed" for entry in session.files.outputs.entries)
    elif scenario == "changed":
        with pytest.raises(FileVersionCaptureError):
            collect_fixture(session, sync=False)
        assert session.files.outputs.captured_at is None
    else:
        completed = collect_fixture(session, sync=False)
        assert completed.outputs.captured_at is not None
        assert [entry.availability_state for entry in completed.outputs.entries] == ["skipped"] * len(literal_paths) + ["available", "skipped"]
    versions = session.files.outputs.versions_by_path()
    if version is not None:
        assert versions[str(first)] == version
    if scenario != "changed":
        assert versions == ({str(first): version} if version is not None else {})
    if scenario == "changed":
        assert first.read_text() == "another producer"
        assert second.read_text() == second.name
    assert not (local / "second-later.dat").exists()
    for entry in session.files.outputs.entries:
        if entry.local_path in literal_paths:
            assert Path(entry.local_path).read_text() == "previous result"
            assert entry.availability_state == ("failed" if scenario == "required" else "skipped")


@pytest.mark.parametrize("role, failure", [
    ("output", "permission"), ("cache", "permission"),
    ("directory_only", "pattern"), ("earlier_pattern", "pattern"), ("earlier_pattern", "tree"),
    ("local", "pattern"),
    *(("output", reply) for reply in ("incomplete", "excess", "outside", "wrong-kind")),
])
def test_failed_discovery_never_starts_or_retries_transfer(tmp_path, monkeypatch, role, failure):
    from kkrunner.files.queries import discover_members
    from kkrunner.files import availability
    from kkrunner.files.availability import discover_result_files
    from kkrunner.files.fingerprints import FileFingerprint

    local, remote = paired_directories(tmp_path)
    local_only = role == "local"
    root = local if local_only else remote
    mapping = None if local_only else FileMapping(local, remote)
    target = LocalTarget() if local_only else SshTarget("loopback")
    def entry(name, **options):
        return FileEntry(local / name, None if local_only else remote / name, **options)

    (root / "stdout").write_text("stdout")
    name, kind = ("missing-tree", "tree") if failure == "tree" else ("bad*.dat", "pattern")
    bad = entry(name, kind=kind)
    malformed = failure in ("incomplete", "excess", "outside", "wrong-kind")
    declarations = (bad, FileEntry(local / "other*.dat", remote / "other*.dat", kind="pattern")) if malformed else (bad,)
    if role in ("earlier_pattern", "local"):
        (root / "first-one.dat").write_text("already discovered")
        declarations = (entry("first*.dat", kind="pattern"), bad)
    retained = FileEntry(remote_path=remote / "bad-existing.dat")
    files = FileManifest(outputs=named_outputs(
        declarations if role in ("output", "earlier_pattern", "local") else (), stdout=entry("stdout"),
        caches=(bad, retained) if role == "cache" else ()), mapping=mapping)
    if role in ("earlier_pattern", "local") and failure == "pattern":
        # The same failed discovery also exposes the optional/required
        # policy, including absence of a required directory.
        missing_tree = entry("missing-tree", kind="tree")
        optional = entry("optional*.dat", kind="pattern", optional=True)
        probe = files.with_outputs(named_outputs((*declarations, missing_tree, optional), stdout=entry("stdout")))
        endpoint = None if local_only else LoopbackFileTransfer()
        for required in ((True, False) if local_only else (False,)):
            found, _ = discover_result_files(probe, remote_target=endpoint, require_outputs=required)
            outputs = found.outputs
            assert outputs.declarations is None
            member, *directories = ordinary_outputs(outputs)
            assert member.local_path == str(local / "first-one.dat")
            assert member.availability_state == ("available" if local_only else "pending")
            assert [item.kind for item in directories] == ([] if required else ["directory"])
            if required:
                assert [(item.local_path, item.kind) for item in outputs.failed_declarations] == [
                    (item.local_path, item.kind) for item in (bad, missing_tree)]
                assert outputs.first_failed_file is outputs.failed_declarations[0]
                assert all(item.availability_state == "failed" and item.availability_message for item in outputs.failed_declarations)
                assert not any(item.kind in ("pattern", "tree") for item in found.namespace_entries())
                assert outputs.publish_results(retry_failed=True) is outputs
                with monkeypatch.context() as patch:
                    patch.setattr(availability, "discover_members", lambda *_a, **_kw: pytest.fail("rediscovery"))
                    assert discover_result_files(found)[0] is found
            else:
                assert outputs.first_failed_file is None
        (root / "tree").mkdir()
        (root / "tree/member.dat").write_text("result")
        literal, tree, pattern = entry("tree/member.dat"), entry("tree", kind="tree"), entry("tree/*.dat", kind="pattern")
        conflicts = [(replace(literal, kind="directory"), tree, False),
                     (literal, pattern if local_only else tree, True)]
        if not local_only:
            conflicts.append((replace(literal, remote_path=str(remote / "other"), optional=True), pattern, False))
        for member, declaration, cache in conflicts:
            invalid = OutputFiles(declarations=(member,) if cache else (member, declaration),
                                  caches=(declaration,) if cache else ())
            with pytest.raises(ValueError, match="Conflicting result roles" if cache else "Conflicting concrete member identity"):
                discover_result_files(files.with_outputs(invalid), remote_target=endpoint)
            assert not invalid.members
        (root / "tree/member.dat").unlink()
        (root / "tree").rmdir()
    if local_only:
        return
    if role == "earlier_pattern":
        # Settlement of an unresolved declaration also consumes cache
        # baselines, preserving published files and older diagnostics.
        previous = replace(entry("old*", kind="pattern"), availability_state="failed", availability_message="previous error")
        published = replace(entry("stdout"), availability_state="available")
        literal = replace(bad, kind="file")
        remote_failed = FileEntry(remote_path="/remote/failed*", kind="pattern", availability_state="failed", availability_message="older error")
        cache = entry("cache", kind="tree")
        scratch = entry("scratch", kind=kind)
        original = OutputFiles(declarations=(literal, published, bad, remote_failed), uncollected=(scratch,),
            caches=(cache, retained), failed_declarations=(previous,),
            cache_baselines=((cache.remote_path, FileFingerprint(1, 2, 0o40755, 0, 0, 0)),
                             (retained.remote_path, FileFingerprint(1, 2, 0o100644, 0, 0, 0))))
        skipped = original.publish_results({literal.local_path: {"availability": ("available", None)}}, pending=("skipped", None))
        assert skipped.entries[0].availability_state == "available" and skipped.entries[1] is published
        for message in ("discovery error", ""):
            settled = original.publish_results(pending=("failed", message))
            assert settled.entries == (replace(literal, availability_state="failed", availability_message=message), published)
            assert settled.entries[1] is published and settled.uncollected == (scratch,)
            assert settled.caches == (retained,) and not settled.cache_baselines and settled.declarations is None
            assert settled.failed_declarations == (previous, replace(bad, availability_state="failed", availability_message=message),
                remote_failed, replace(cache, availability_state="failed", availability_message=message))
            selected = files.with_outputs(settled)
            assert discover_result_files(selected)[0] is selected
            assert FileEntry(remote_path=cache.remote_path, kind="directory") not in tuple(selected.namespace_entries())
            assert settled.publish_results(pending=("failed", "different error")) is settled
        assert original.entries[0] is literal and original.failed_declarations == (previous,)
    if role == "directory_only":
        tree = local / "tree.dat"
        tree.mkdir()
        files = files.with_outputs(OutputFiles(declarations=(
            FileEntry(tree, remote / tree.name, kind="directory", availability_state="available"), bad)))
    record = RunRecord.new(directory=local, remote_directory=None if local_only else remote, target=target, files=files)
    original_call = SshTarget.call

    def discover(self, operation, *args, **kwargs):
        if operation.function is discover_members:
            if failure == "permission":
                raise PermissionError("cannot expand source")
            if malformed:
                member = (str(remote / ("unrelated.dat" if failure == "outside" else "bad-one.dat")),
                          "directory" if failure == "wrong-kind" else "file")
                return ([[member]] if failure == "incomplete" else
                        [[member], [], []] if failure == "excess" else [[member], []])
        return original_call(self, operation, *args, **kwargs)

    monkeypatch.setattr(SshTarget, "call", discover)
    monkeypatch.setattr(file_transport, "get_files",
                        forbidden("No download before discovery succeeds"))
    failed, error = finish_files(record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)))
    expected = ValueError if malformed else PermissionError if failure == "permission" else FileNotFoundError
    assert isinstance(error, expected)
    if failure in ("incomplete", "excess"):
        assert "Discovery response does not match request count" in str(error)
    assert failed.file_failure_phase == FailurePhase.DISCOVERY
    diagnostics = failed.files.outputs.failed_declarations
    assert [(entry.local_path, entry.kind, entry.availability_state) for entry in diagnostics] == [
        (entry.local_path, entry.kind, "failed") for entry in declarations]
    assert files.outputs.declarations is not None and not files.outputs.members
    assert not any(entry.local_path == str(local / "first-one.dat") for entry in failed.files.outputs.entries)
    assert failed.files.outputs.caches == ((retained,) if role == "cache" else ())
    with pytest.raises(ValueError, match="discovery failed"):
        RunManager()._reopen_download_owned(failed)
    if role == "directory_only":
        assert ordinary_outputs(failed.files.outputs)[0].availability_state == "available"
        assert list(local.iterdir()) == [tree]
    else:
        assert not tuple(local.iterdir())


@pytest.mark.parametrize("history", ["captured", "uncaptured", "failed_discovery"])
def test_history_restores_only_recorded_members_without_discovery(tmp_path, monkeypatch, history):
    import os
    from threading import get_ident
    from kkrunner.files import queries
    from kkrunner.files.transfer import send_archive
    from kkrunner.support import durability

    local, remote = paired_directories(tmp_path)
    captured = history == "captured"
    include_outputs = history != "failed_discovery"
    source = _recorded(local, remote, "file[1].dat", source="renamed.dat")
    cache, ignored, literal, stdout, stderr = (_recorded(local, remote, name) for name in
        ("cache", "ignored", "part-*.dat", "stdout[1].dat", "stderr[1].dat"))
    alias = FileEntry(local / "alias.dat", literal.remote_path, version=literal.version)
    pending, present, missing = (FileEntry(local / name, remote / name) for name in ("pending", "present", "missing"))
    for name in ("pending", "present", "later.dat", "file1.dat", "stdout1.dat", "stderr1.dat", "part-a.dat"):
        (remote / name).write_text(name)
    (local / "present").write_text("keep local")
    tree = local / "implicit/tree[1]"
    empty, skipped, occupied = tree / "empty", tree / "skipped", local / "occupied"
    occupied.write_text("external")
    directories = tuple(FileEntry(path, remote / path.relative_to(local), kind="directory", availability_state=state)
                        for path, state in ((tree, "available"), (empty, "available"),
                                            (skipped, "skipped"), (occupied, "available")))
    if history == "failed_discovery":
        (remote / "renamed.dat").write_text("changed")
    input_pattern = FileEntry(local / "file*.dat", remote / "*.dat", kind="pattern")
    output_pattern = FileEntry(local / "part-*.dat", remote / "*.dat", kind="pattern")
    scratch = FileEntry(ignored.local_path, ignored.remote_path)
    entries = (literal, alias, missing, pending, present, *directories)
    uncollected = (scratch,)
    inputs = (source, cache, ignored)
    if history == "captured":
        # The current stdout must win over the original input at the same path.
        old = Path(stdout.local_path)
        old.write_text("before calculation")
        previous = remote / "initial-stdout"
        previous.write_text(old.read_text())
        inputs += (FileEntry(old, previous, version=FileVersion.capture(old)),)
        old.unlink()
        extras = {name: _recorded(local, remote, name, digest=name != "metadata-only")
                  for name in ("missing.dat", "denied.dos", "metadata-only", "existing.dat", "verified.dat")}
        for name in ("missing.dat", "denied.dos"):
            extras[name] = replace(extras[name], optional=True)
        existing = extras["existing.dat"]
        Path(existing.local_path).write_text("existing.dat")
        extras["existing.dat"] = replace(existing, availability_state="available",
            version=replace(existing.version, fingerprint=None))
        (remote / "missing.dat").unlink()
        (remote / "verified.dat").write_text("changed")
        (local / "alias").symlink_to(local, target_is_directory=True)
        verified_alias = replace(extras["verified.dat"], local_path=str(local / "alias/verified.dat"))
        entries += (*extras.values(), verified_alias)
    if history == "uncaptured":
        (local / "actual").mkdir()
        (local / "changed").mkdir()
        (local / "mount").symlink_to(local / "changed", target_is_directory=True)
        (remote / "actual").mkdir()
        for name in ("part-a.dat", "part-b.dat", "part-scratch.dat"):
            (remote / "actual" / name).write_text(name)
        retained = local / "actual/part-scratch.dat"
        retained.write_text("local scratch")
        uncollected += (FileEntry(retained, remote / "actual" / retained.name),)
        selection = FileManifest(mapping=FileMapping(local, remote),
            outputs=OutputFiles(declarations=(FileEntry(local / "mount/part-*.dat",
                remote / "actual/part-*.dat", kind="pattern"),), uncollected=uncollected))
        frozen = discover_fixture(file_fixture(LoopbackFileTransfer(), selection), ExecutionStatus(RunState.CANCELLED))
        entries += frozen.outputs.members
        (remote / "actual/part-later.dat").write_text("later")
    if not captured:
        entries += (output_pattern,)
    files = FileManifest(input_declarations=None, input_members=inputs,
        outputs=named_outputs(entries, stdout=stdout, stderr=stderr,
            uncollected=uncollected, caches=(FileEntry(cache.local_path, cache.remote_path),),
            concrete=captured, captured_at="2026-12-01T00:00:00+00:00" if captured else None),
        mapping=FileMapping(local, remote))
    failed_discovery = history == "failed_discovery"
    manager, record = _history(tmp_path, files, return_code=0,
        file_state=RunFileState.FAILED if failed_discovery else RunFileState.DONE,
        **(dict(file_failure_phase=FailurePhase.DISCOVERY, file_message="discovery failed") if failed_discovery else {}))

    original_call, real_sync = SshTarget.call, durability.fsync_directory
    batches, denied = [], True
    original_open, original_read, original_stream = os.open, queries.open_regular_file, SshTarget.call_stream

    def call(target, operation, *args, **kwargs):
        assert operation.function is not queries.discover_members
        return original_call(target, operation, *args, **kwargs)

    def sync(path):
        assert not Path(path).is_relative_to(local)
        return real_sync(path)

    monkeypatch.setattr(SshTarget, "call", call)
    monkeypatch.setattr(file_transport, "query_target_files", forbidden("Restore must not query or rediscover files"))
    monkeypatch.setattr(durability, "fsync_directory", sync)
    if history == "captured":
        def open_source(path, *args, **kwargs):
            if denied and os.fsdecode(path) == str(remote / "denied.dos"):
                raise PermissionError("cannot retrieve auxiliary")
            return original_open(path, *args, **kwargs)

        def read(path, **kwargs):
            assert str(path) != str(local / "existing.dat"), "Existing results must not be rehashed"
            return original_read(path, **kwargs)

        def download(target, operation, *args, **kwargs):
            if operation.function is send_archive:
                batches.append((set(Path(name).name for name in kwargs["files"]), get_ident()))
            return original_stream(target, operation, *args, **kwargs)

        monkeypatch.setattr(os, "open", open_source)
        monkeypatch.setattr(queries, "open_regular_file", read)
        monkeypatch.setattr(SshTarget, "call_stream", download)
    if captured:
        unresolved = FileManifest(input_declarations=(input_pattern,),
            outputs=OutputFiles(declarations=(output_pattern,)), mapping=files.mapping)
        _, unresolved_record = _history(tmp_path, unresolved, manager=manager, return_code=0)
        with monkeypatch.context() as patch:
            patch.setattr(SshTarget, "call", forbidden("Unresolved patterns cannot query"))
            patch.setattr(SshTarget, "call_stream", forbidden("Unresolved patterns cannot transfer"))
            assert manager.retrieve_result_files(unresolved_record) == unresolved_record
        assert not (local / "file1.dat").exists()
        input_only = FileManifest(input_declarations=None, input_members=(source,),
            outputs=OutputFiles(declarations=None, captured_at=files.outputs.captured_at), mapping=files.mapping)
        _, input_record = _history(tmp_path, input_only, manager=manager, return_code=0)
        assert manager.retrieve_result_files(input_record) == input_record
        assert source.version.is_current(source.local_path)
        Path(source.local_path).unlink()
        batches.clear()
    restored = manager.retrieve_result_files(record)
    assert restored.files.inputs == files.inputs
    assert restored.files.outputs.versions_by_path() == files.outputs.versions_by_path()
    assert manager.store.get(record.id) == restored

    expected = {"cache", "ignored", "present", "occupied"}
    if history != "failed_discovery":
        expected.add("file[1].dat")
    if include_outputs:
        expected.update(("part-*.dat", "alias.dat", "stdout[1].dat", "stderr[1].dat"))
        if not captured:
            expected.add("pending")
    if history == "captured":
        expected.update(("existing.dat", "metadata-only"))
    assert {path.name for path in local.iterdir() if path.is_file()} == expected
    for name in expected:
        assert (local / name).read_text() == {"present": "keep local", "occupied": "external", "alias.dat": "part-*.dat"}.get(name, name)
    assert tree.is_dir() == empty.is_dir() == captured
    assert not skipped.exists()
    assert restored.files.outputs.uncollected == uncollected
    if history == "uncaptured":
        assert {p.name: p.read_text() for p in (local / "actual").iterdir()} == {
            "part-a.dat": "part-a.dat", "part-b.dat": "part-b.dat", retained.name: "local scratch"}
        assert not tuple((local / "changed").iterdir())
    assert restored.files.outputs.caches[0].availability_state == "available"
    outputs = {entry.local_path: entry for entry in restored.files.outputs.entries if entry.kind == "file"}
    assert outputs[present.local_path] == present
    assert outputs[literal.local_path].availability_state == ("available" if include_outputs else "pending")
    assert outputs[pending.local_path].availability_state == ("available" if history == "uncaptured" else "pending")
    assert outputs[missing.local_path].availability_state == ("failed" if history == "uncaptured" else "pending")
    if history == "captured":
        assert len(batches) == 1 and batches[0][1] == get_ident()
        assert {"stdout[1].dat", "missing.dat", "denied.dos", "metadata-only", "verified.dat"} <= batches[0][0]
        assert "existing.dat" not in batches[0][0]
        assert outputs[extras["existing.dat"].local_path] == extras["existing.dat"]
        assert outputs[extras["metadata-only"].local_path].availability_state == "available"
        for name, message in (("missing.dat", "not retrieved"), ("denied.dos", "cannot retrieve auxiliary"),
                              ("verified.dat", "expected digest")):
            failed = outputs[extras[name].local_path]
            assert failed.availability_state == "failed" and message in failed.availability_message
            assert not (local / name).exists()
        assert outputs[verified_alias.local_path].availability_state == "failed"
        assert outputs[verified_alias.local_path].availability_message == outputs[extras["verified.dat"].local_path].availability_message
        existing = local / "verified.dat"
        existing.write_text("external")
        before = existing.stat()
        Path(stdout.local_path).unlink()
        denied = False
        (remote / "missing.dat").write_text("missing.dat")
        retried = manager.retrieve_result_files(restored)
        assert batches[-1] == ({"stdout[1].dat", "missing.dat", "denied.dos"}, get_ident()) and len(batches) == 2
        assert existing.stat().st_ino == before.st_ino and existing.read_text() == "external"
        assert Path(stdout.local_path).read_text() == "stdout[1].dat"
        assert retried.files.outputs.versions_by_path() == restored.files.outputs.versions_by_path()
        failed_paths = {str(existing), verified_alias.local_path}
        assert failed_paths <= {entry.local_path for entry in retried.files.outputs.entries if entry.availability_state == "failed"}
        existing.write_text("verified.dat")
        retried = manager.retrieve_result_files(retried)
        assert len(batches) == 2
        assert all(entry.availability_state == "available" for entry in retried.files.outputs.entries
                   if entry.local_path in {extra.local_path for extra in extras.values()} | failed_paths)
        assert retried.files.outputs.versions_by_path() == restored.files.outputs.versions_by_path()
        assert_restored_stream_replay(retried, stdout, stderr, literal, monkeypatch)


def assert_restored_stream_replay(record, stdout, stderr, literal, monkeypatch):
    from kkrunner.runs import observation
    from kkrunner.support import client_loop

    unexpected = forbidden("Captured replay must not enter the client loop")
    monkeypatch.setattr(client_loop, "run_on_client_loop_sync", unexpected)
    monkeypatch.setattr(SshTarget, "call", unexpected)
    monkeypatch.setattr(SshTarget, "call_stream", unexpected)
    out, err = Path(stdout.local_path), Path(stderr.local_path)
    Path(literal.local_path).write_bytes(b"overwritten non-stream result")
    record = replace(record, processing_required=True, execution=replace(record.execution,
        backend=BackendConfig("psij")))
    out_chunk, err_chunk = (out.read_bytes(), "out"), (err.read_bytes(), "err")

    def replay(output, error, expected, *, state=RunFileState.DONE, changed=False, receive=None):
        from contextlib import nullcontext

        saved = replace(record, file_state=state, files=FileManifest(outputs=named_outputs(
            (literal,), stdout=output, stderr=error, captured_at="captured", concrete=True)))
        seen = []
        def observe(data, kind):
            seen.append((data, kind))
            if receive:
                receive(data, kind)
        with pytest.raises(ValueError, match="Captured output has changed") if changed else nullcontext():
            facts = observation.follow_record(saved, observe, from_start=True)
            assert (facts["state"], facts["file_state"]) == ("finished", state.value)
        assert seen == expected

    metadata = replace(stderr, version=FileVersion.capture(err, digest=False))
    for output, error, expected, state in (
        (None, None, [], RunFileState.DONE),
        (stdout, stdout, [out_chunk], RunFileState.READY),
        (stdout, replace(stderr, version=None), [out_chunk], RunFileState.DONE),
        (None, stderr, [err_chunk], RunFileState.DONE),
        (stdout, metadata, [out_chunk, err_chunk], RunFileState.DONE),
    ):
        replay(output, error, expected, state=state)

    replacement = out.parent / "replacement"
    replacement.write_bytes(err_chunk[0])
    replacement.replace(err)
    replay(stdout, stderr, [out_chunk, err_chunk])
    err.write_bytes(b"overwritten stderr")
    replay(stdout, metadata, [], changed=True)
    err.write_bytes(err_chunk[0])

    original_open = observation.open_regular_file

    def open_replaced(path, **kwargs):
        if path == str(err):
            replacement.write_bytes(b"newerr")
            replacement.replace(err)
        return original_open(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(observation, "open_regular_file", open_replaced)
        replay(stdout, stderr, [], changed=True)
    err.write_bytes(err_chunk[0])

    def replace_during_replay(data, kind):
        if kind == "out":
            with out.open("ab") as stream:
                stream.write(b"later output")
            replacement.write_bytes(b"other execution")
            replacement.replace(err)

    replay(stdout, stderr, [out_chunk, err_chunk], receive=replace_during_replay)
