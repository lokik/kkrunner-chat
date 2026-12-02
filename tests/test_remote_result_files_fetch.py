from pathlib import Path
from dataclasses import replace
from kkrunner import RunStore, RunManager

from tests._helpers import reserve_submitting
from tests._helpers import named_outputs, ordinary_outputs
from tests._helpers import execution_configuration

from kkrunner.files import OutputFiles
from kkrunner.files.fingerprints import FileFingerprint
from ._helpers import attached_file_fixture, collect_fixture, discover_fixture, file_fixture

import asyncio

import pytest

from ._helpers import save_snapshot

from kkrunner import RunFileState
from kkrunner import RunState
from kkrunner.files import FileEntry, FileManifest, FileState, FileVersion
from kkrunner.files.manifest import FileMapping, FileSyncPolicy
from kkrunner.targets import SshTarget, LocalTarget
from kkrunner.runs.processing import finish_files
from kkrunner.client.file_access import plan_result_downloads
from kkrunner.runs import RunRecord

from .transfer_helpers import LoopbackFileTransfer, download_one, local_query_files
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


def _roots(tmp_path):
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    return local, remote


def _history(tmp_path, files, *, state=RunState.FINISHED, file_state=RunFileState.DONE,
             manager=None, backend=None, return_code=None, **fields):
    mapping = files.mapping
    manager = manager or RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(
        directory=mapping.local_root, remote_directory=mapping.remote_root,
        target=SshTarget("loopback"), files=files,
        **({"backend": backend} if backend is not None else {}), **fields))
    return manager, save_snapshot(record, state=state, file_state=file_state, return_code=return_code,
                                  execution=record.execution.submitted("historical"))


def _recorded(local, remote, name, *, source=None, digest=True):
    path, target = local / name, remote / (source or name)
    path.write_text(name)
    version = FileVersion.capture(path, digest=digest)
    path.unlink()
    target.write_text(name)
    return FileEntry(path, target, version=version)


def _one_result_history(tmp_path, manager=None, *, filesystem_id=None):
    local, remote = _roots(tmp_path)
    entry = _recorded(local, remote, "result.out")
    files = FileManifest(mapping=FileMapping(local, remote, filesystem_id=filesystem_id),
        outputs=named_outputs(stdout=entry, concrete=True, captured_at="2026-10-13T08:00:00+00:00"))
    return _history(tmp_path, files, manager=manager, return_code=0)


def _freeze_historical_outputs(record):
    from kkrunner.execution import ExecutionStatus

    session = attached_file_fixture(record.execution.target, record.files)
    return discover_fixture(session, ExecutionStatus(RunState.CANCELLED))


@pytest.mark.parametrize("wildcard, explicit_remote", [(False, True), (True, False)])
def test_fetch_rejects_local_symlink_escape(tmp_path, wildcard, explicit_remote):
    local, remote, outside = (tmp_path / name for name in ("local", "remote", "outside"))
    local.mkdir()
    (remote / "alias").mkdir(parents=True)
    outside.mkdir()
    (local / "alias").symlink_to(outside, target_is_directory=True)
    (remote / "alias/result.dat").write_text("remote result")
    (outside / "result.dat").write_text("preserved")
    name = "*.dat" if wildcard else "result.dat"
    mapping = FileMapping(local, remote)
    with pytest.raises(ValueError, match="outside mapped root"):
        plan_result_downloads(mapping, {local / "alias" / name: str(remote / "alias" / name) if explicit_remote else None})
    assert (outside / "result.dat").read_text() == "preserved"
    assert list(outside.iterdir()) == [outside / "result.dat"]

    # The parent entry is outside even when the final symlink points back in.
    (local / "inside").write_text("inside")
    (outside / "back").symlink_to(local / "inside")
    with pytest.raises(ValueError, match="outside mapped root"):
        plan_result_downloads(mapping, {local / "alias" / "back": str(remote / "back")})


def test_historical_batch_preserves_confirmed_versions_and_independent_member_failures(tmp_path, monkeypatch):
    import os
    from threading import get_ident
    from kkrunner.files import queries
    from kkrunner.files.transfer import send_archive

    local, remote = _roots(tmp_path)
    names = ("run.out", "missing.dat", "denied.dos", "metadata-only", "existing.dat", "verified.dat")
    entries = {}
    for name in names:
        path = local / name
        path.write_text("original")
        digest = name != "metadata-only"
        version = FileVersion.capture(path, digest=digest, require_digest=digest)
        if name == "existing.dat":
            version = replace(version, fingerprint=None)
        else:
            path.unlink()
        if name != "missing.dat":
            (remote / name).write_text("changed" if name == "verified.dat" else "original")
        entries[name] = FileEntry(path, remote / name, optional=name in ("missing.dat", "denied.dos"), version=version)
    files = FileManifest(outputs=named_outputs(tuple(entries[name] for name in names[1:]),
        stdout=entries["run.out"], captured_at="2026-10-13T08:00:00+00:00", concrete=True),
        mapping=FileMapping(local, remote))
    manager, record = _history(tmp_path, files)
    original_open, original_read, original_stream = os.open, queries.open_regular_file, SshTarget.call_stream
    batches = []

    def open_source(path, *args, **kwargs):
        if os.fsdecode(path) == str(remote / "denied.dos"):
            raise PermissionError("cannot retrieve auxiliary")
        return original_open(path, *args, **kwargs)

    def read(path, **kwargs):
        assert str(path) != str(local / "existing.dat"), "Existing results must not be rehashed"
        return original_read(path, **kwargs)

    def download(target, operation, *args, **kwargs):
        if operation.function is send_archive:
            batches.append((len(kwargs["files"]), get_ident()))
        return original_stream(target, operation, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_source)
    monkeypatch.setattr(queries, "open_regular_file", read)
    monkeypatch.setattr(SshTarget, "call_stream", download)
    monkeypatch.setattr(file_transport, "query_target_files", lambda *a, **k: pytest.fail("Restore must not query target files"))
    restored = manager.retrieve_result_files(record)
    assert batches == [(5, get_ident())]
    assert restored.files.outputs.versions_by_path() == record.files.outputs.versions_by_path()
    outputs = {Path(entry.local_path).name: entry for entry in restored.files.outputs.entries}
    assert outputs["existing.dat"] == entries["existing.dat"]
    assert (local / "existing.dat").read_text() == "original"
    for name in ("run.out", "metadata-only"):
        assert outputs[name].availability_state == "available"
        assert (local / name).read_text() == "original"
    for name, message in (("missing.dat", "not retrieved"), ("denied.dos", "cannot retrieve auxiliary"),
                          ("verified.dat", "expected digest")):
        assert outputs[name].availability_state == "failed"
        assert message in outputs[name].availability_message
        assert not (local / name).exists()
    assert manager.store.get(record.id) == restored


@pytest.mark.parametrize("collision", [False, True])
def test_historical_transfer_does_not_hold_submission_locks(tmp_path, monkeypatch, collision):
    """The same temporary reservation protects all paths without holding submission locks."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from kkrunner import MemoryRunStore
    from kkrunner.runs import DuplicateSubmissionError
    from kkrunner.files.transfer import send_archive

    disk, memory = RunStore(tmp_path / "runs"), MemoryRunStore()
    manager = RunManager(disk, conflict_stores=(memory,))
    other = RunManager(memory, conflict_stores=(disk,))
    manager, record = _one_result_history(tmp_path, manager, filesystem_id="cluster-fs")
    entry = record.files.outputs.stdout
    path, source = Path(entry.local_path), Path(entry.remote_path)
    work, remote, version = path.parent, source.parent, entry.version
    target = record.execution.target
    directory_reader = RunRecord.new(directory=work, files=FileManifest(
        input_declarations=(FileEntry(work, kind="directory"),)))
    abandoned = manager.reserve(directory_reader)
    with pytest.raises(DuplicateSubmissionError):
        manager.retrieve_result_files(record)
    assert manager.refresh((abandoned,))[0].file_state == RunFileState.FAILED
    previous_history = disk.runs()
    downloading, release = Event(), Event()
    original_stream = SshTarget.call_stream

    def download(target, operation, *args, **kwargs):
        if operation.function is not send_archive:
            return original_stream(target, operation, *args, **kwargs)
        downloading.set()
        assert release.wait(5)
        result = original_stream(target, operation, *args, **kwargs)
        if collision:
            path.write_text("another producer")
        return result

    monkeypatch.setattr(SshTarget, "call_stream", download)
    independent = RunManager(RunStore(tmp_path / "independent"))
    writer = RunRecord.new(directory=work, files=FileManifest(outputs=named_outputs(stdout=FileEntry(path))))
    reader = RunRecord.new(directory=work, files=FileManifest(input_declarations=(FileEntry(path),)))

    def remote_run(role, filesystem="cluster-fs"):
        root = tmp_path / ("remote-" + role + "-" + filesystem)
        entry = FileEntry(root / path.name, source)
        files = FileManifest(mapping=FileMapping(root, remote, filesystem_id=filesystem),
            outputs=OutputFiles(declarations=(entry,) if role == "writer" else ()),
            input_declarations=(entry,) if role == "reader" else (), input_sync=FileSyncPolicy.NEVER)
        return RunRecord.new(directory=root, remote_directory=remote, target=target, files=files)

    def submit():
        for proposed in (writer, reader, RunRecord.new(directory=work, files=directory_reader.files),
                         remote_run("writer")):
            with pytest.raises(DuplicateSubmissionError):
                reserve_submitting(other, proposed)
        for proposed in (remote_run("reader"), remote_run("writer", "other-fs"),
                         RunRecord.new(directory=work, files=FileManifest(
                             outputs=named_outputs(stdout=FileEntry(work / "unrelated.out"))))):
            assert reserve_submitting(other, proposed).state == RunState.SUBMITTING

    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(manager.retrieve_result_files, record)
        try:
            assert downloading.wait(5)
            assert not path.exists()
            assert disk.runs() == previous_history == manager.file_reference_records()
            assert not memory.runs()
            reservation, = independent.conflicts(writer)
            assert manager.conflicts(writer) == other.conflicts(writer) == (reservation,)
            assert manager.conflicts(reader) == (reservation,)
            with pytest.raises(DuplicateSubmissionError):
                reserve_submitting(independent, writer)
            pool.submit(submit).result(timeout=3)
        finally:
            release.set()
        restored = future.result(timeout=5)
    assert restored.state == RunState.FINISHED
    assert path.read_text() == ("another producer" if collision else "result.out")
    assert restored.files.outputs.stdout.availability_state == ("failed" if collision else "available")
    assert restored.files.outputs.stdout.version == version
    assert not tuple(work.glob(".*.tmp"))
    assert {r.id for r in disk.runs()} == {r.id for r in previous_history}
    assert reservation not in independent.conflicts(writer)


def test_historical_wildcard_restores_frozen_canonical_members(tmp_path):
    from kkrunner.projects import ProjectRepository

    local, remote = tmp_path / "local", tmp_path / "remote"
    actual = local / "actual"
    actual.mkdir(parents=True)
    (local / "changed").mkdir()
    (local / "alias").symlink_to(local / "changed", target_is_directory=True)
    (remote / "actual").mkdir(parents=True)
    for name in ("part-a.dat", "part-b.dat", "part-scratch.dat"):
        (remote / "actual" / name).write_text(name)
    scratch = actual / "part-scratch.dat"
    scratch.write_text("local scratch")
    projects = ProjectRepository(tmp_path / "projects")
    manager = RunManager(project_repository=projects)
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, project_id=projects.create("History").id,
        target=SshTarget("loopback"), remote_directory=remote,
        files=FileManifest(mapping=FileMapping(local, remote),
            outputs=OutputFiles(declarations=(FileEntry(local / "alias/part-*.dat",
                remote / "actual/part-*.dat", kind="pattern"),),
                uncollected=(FileEntry(scratch, remote / "actual" / scratch.name),)))))
    record = save_snapshot(record, state=RunState.FAILED, file_state=RunFileState.DONE,
        execution=record.execution.submitted("historical"), files=_freeze_historical_outputs(record))
    (remote / "actual/part-later.dat").write_text("later")
    restored = manager.retrieve_result_files(record)
    assert restored.state == RunState.FAILED
    assert {p.name: p.read_text() for p in actual.iterdir()} == {
        "part-a.dat": "part-a.dat", "part-b.dat": "part-b.dat", scratch.name: "local scratch"}
    assert not tuple((local / "changed").iterdir())


def test_restore_results_without_original_execution_backend(tmp_path, monkeypatch):
    from kkrunner.backends.config import BackendConfig

    local, remote = _roots(tmp_path)
    entry = FileEntry(local / "result.dat", remote / "result.dat")
    Path(entry.remote_path).write_text("historical result")
    manager, record = _history(tmp_path, FileManifest(outputs=named_outputs(stdout=entry),
        mapping=FileMapping(local, remote)), backend=BackendConfig("removed-backend"), return_code=0)
    assert not record.execution.available
    reader = RunManager()
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions",
                        lambda *args: pytest.fail("File retrieval must not reconstruct a backend"))

    def fail_history_write(candidate, updater):
        assert updater(candidate).files.outputs.stdout.availability_state == "available"
        raise OSError("history is read-only")

    with monkeypatch.context() as patch:
        patch.setattr(manager.store, "_update", fail_history_write)
        with pytest.raises(OSError, match="history is read-only"):
            reader.retrieve_result_files(record)
    path = Path(entry.local_path)
    assert path.read_text() == "historical result"
    assert manager.store.get(record.id) == record
    path.unlink()
    restored = reader.retrieve_result_files(record)
    assert manager.store.get(record.id) == restored
    assert path.read_text() == "historical result"
    assert restored.files.outputs.stdout.availability_state == "available"


@pytest.mark.parametrize("remote_content,external_change", [
    ("original", False), ("changed", True), ("missing", False),
])
def test_historical_aliases_share_transfer_and_retry_without_replacing_existing_file(tmp_path, monkeypatch, remote_content, external_change):
    from kkrunner.files.transfer import send_archive

    local, remote = tmp_path / "local", tmp_path / "remote"
    actual = local / "actual"
    actual.mkdir(parents=True)
    remote.mkdir()
    (local / "alias").symlink_to(actual, target_is_directory=True)
    path, alias = actual / "result[1].dat", local / "alias" / "result[1].dat"
    path.write_text("original")
    version = FileVersion.capture(alias, require_digest=True)
    path.unlink()
    source = remote / path.name
    if remote_content != "missing":
        source.write_text(remote_content)
    second = actual / "second.dat"
    second.write_text("second result")
    second_version = FileVersion.capture(second, require_digest=True)
    second.unlink()
    (remote / second.name).write_text("second result")
    files = FileManifest(outputs=OutputFiles(declarations=None, members=(
        FileEntry(path, source, version=version, availability_state="available"),
        FileEntry(alias, source, version=version, availability_state="available"),
        FileEntry(second, remote / second.name, version=second_version, availability_state="available")),
        captured_at="2026-12-01T00:00:00+00:00",
    ), mapping=FileMapping(local, remote))
    manager, record = _history(tmp_path, files, state=RunState.FAILED)
    original_stream, attempts = SshTarget.call_stream, []

    def download(target, operation, *args, **kwargs):
        if operation.function is send_archive:
            attempts.append(tuple(kwargs["files"]))
        return original_stream(target, operation, *args, **kwargs)

    monkeypatch.setattr(SshTarget, "call_stream", download)
    restored = manager.retrieve_result_files(record)
    assert len(attempts) == 1 and len(attempts[0]) == 2
    assert (actual / "second.dat").read_text() == "second result"
    first, second, unrelated = ordinary_outputs(restored.files.outputs)
    assert unrelated.availability_state == "available"
    valid = remote_content == "original"
    assert path.exists() == valid
    assert first.availability_state == second.availability_state == ("available" if valid else "failed")
    if not valid:
        assert first.availability_message == second.availability_message
        if remote_content == "changed":
            assert "expected digest" in first.availability_message

    if valid:
        assert version.is_current(path)
        return
    captured = restored
    path.write_text("different" if external_change else "original")
    before = path.stat()
    if external_change:
        (actual / "second.dat").unlink()
    else:
        monkeypatch.setattr(file_transport, "get_files", lambda *a, **k: pytest.fail("Existing result must not be downloaded"))
    retried = manager.retrieve_result_files(captured)
    assert len(attempts) == (2 if external_change else 1)
    if external_change:
        assert attempts[-1] == ("actual/second.dat",)
        assert (actual / "second.dat").read_text() == "second result"
    assert path.stat().st_ino == before.st_ino
    assert path.read_text() == ("different" if external_change else "original")
    assert retried.files.outputs.versions_by_path() == captured.files.outputs.versions_by_path()
    expected = "failed" if external_change else "available"
    assert all(entry.availability_state == expected for entry in ordinary_outputs(retried.files.outputs)[:2])


@pytest.mark.parametrize("state, route, failure", [
    (RunState.CANCELLED, "refresh", "partial"), (RunState.FINISHED, "collect", "partial"),
    (RunState.FINISHED, "refresh", "connection"),
])
def test_ended_file_collection_persists_partial_manifest(tmp_path, monkeypatch, state, route, failure):
    from subprocess import CalledProcessError
    from kkrunner.backends import SupervisedBackend
    from kkrunner.execution import ExecutionStatus
    from kkrunner.files import transfer
    from kkrunner.files.queries import discover_members
    from kkrunner.files.transfer import send_archive

    local, remote = _roots(tmp_path)
    names = ("stdout", "stderr", "first.dat", "second.dat")
    for name in names:
        (remote / name).write_text(name)
    optional = FileEntry(local / "optional[1].dat", remote / "optional[1].dat", optional=True)
    patterns = tuple(FileEntry(local / name, remote / name, kind="pattern", optional=name.startswith("empty"))
                     for name in ("*.dat", "first*.dat", "empty*.dat"))
    files = FileManifest(outputs=named_outputs((optional, *patterns),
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
            assert saved.file_state == RunFileState.COLLECTING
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
    assert saved.files.outputs.stdout.version is None
    assert saved.files.outputs.stdout.availability_state == "failed"
    assert saved.files.outputs.stdout.availability_message == str(error)
    assert saved.files.outputs.captured_at is None
    assert not (local / "stdout").exists()
    assert manager.reconcile_acknowledgements(saved) is False
    assert not acknowledgements
    if failure == "partial":
        assert saved.files.outputs.stderr.version.is_current(local / "stderr")
        (remote / "stderr").unlink()
    else:
        assert not tuple(local.iterdir())
    (remote / "first-later.dat").write_text("later")
    (remote / "empty-new.dat").write_text("later")
    (remote / "optional[1].dat").write_text("later")
    retry = True

    def unexpected(*args, **kwargs):
        pytest.fail("Collection of committed files must not construct or query an execution")

    from kkrunner import Run
    monkeypatch.setattr(Run, "__init__", unexpected)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", unexpected)
    finished = manager.collect_files(saved)
    assert (finished.state, finished.return_code) == (state, status.return_code)
    assert finished.file_state == (RunFileState.READY if processing else RunFileState.DONE)
    assert finished.execution == saved.execution
    assert acknowledgements == ["historical"]
    assert manager.store.get(record.id) == finished
    assert {p.name: p.read_text() for p in local.iterdir()} == {name: name for name in names}
    assert finished.files.outputs.captured_at is not None
    assert all(version.is_current(path) for path, version in finished.files.outputs.versions_by_path().items())
    assert attempts[0] == set(names)
    assert attempts[-1] == (set(names) if failure == "connection" else {"stdout"})


@pytest.mark.parametrize("mapped", [True, False])
def test_ended_file_collection_needs_mapping_not_original_backend(tmp_path, monkeypatch, mapped):
    from kkrunner.backends.config import BackendConfig
    from kkrunner.execution import ExecutionStatus

    local, remote = _roots(tmp_path)
    (remote / "stdout").write_text("result")
    target = SshTarget("loopback")
    record = RunRecord.new(
        directory=local, remote_directory=remote, target=target,
        backend=BackendConfig("unavailable-test-backend"),
        files=FileManifest(
            outputs=OutputFiles(declarations=(FileEntry(local / "stdout", remote / "stdout", availability_state="pending"),), stdout_index=0),
            mapping=FileMapping(local, remote) if mapped else None),
    )
    if mapped:
        monkeypatch.setattr(file_transport, "query_target_files", local_query_files)
    else:
        def unexpected(*args, **kwargs):
            pytest.fail("An incomplete committed mapping must not contact the target")
        for method in ("call", "call_stream", "call_async"):
            monkeypatch.setattr(SshTarget, method, unexpected)
        monkeypatch.setattr(file_transport, "query_target_files", unexpected)
    record = record.update_native(ExecutionStatus(RunState.RUNNING))
    record = record.update_files(file_state=RunFileState.WAITING)
    confirmed, error = finish_files(record.update_native(ExecutionStatus(RunState.CANCELLED)))
    files = confirmed.files
    if mapped:
        assert error is None
        assert (local / "stdout").read_text() == "result"
        assert files.outputs.stdout.availability_state == "available"
        path, version = next(iter(files.outputs.versions_by_path().items()))
        assert version.is_current(path)
    else:
        assert isinstance(error, ValueError)
        assert "file mapping" in str(error)
        assert files.outputs.stdout.availability_state == "failed"
        assert files.outputs.stdout.availability_message == str(error)
        assert not (local / "stdout").exists()


def test_finalization_preserves_captured_manifest_and_files(tmp_path, monkeypatch):
    from tests._helpers import capture_output_fixture

    local, remote = _roots(tmp_path)
    output = local / "result.dat"
    output.write_text("original result")
    (remote / output.name).write_text("another run's result")
    files = capture_output_fixture(FileManifest(
        outputs=named_outputs((FileEntry(output, remote / output.name, availability_state="available"),),
            stdout=FileEntry(local / "stdout", remote / "stdout", availability_state="skipped")),
        mapping=FileMapping(local, remote)), require_outputs=False)
    files = files.with_outputs(files.outputs.publish_results(
        {str(local / "stdout"): {"availability": ("failed", "original failure")}}))
    manager, record = _history(tmp_path, files, state=RunState.CANCELLED, file_state=RunFileState.COLLECTING)

    def unexpected(*args, **kwargs):
        pytest.fail("Captured results must not query or transfer remote files")

    monkeypatch.setattr(file_transport, "query_target_files", unexpected)
    monkeypatch.setattr(file_transport, "get_files", unexpected)
    confirmed, error = finish_files(record)
    assert confirmed.file_state is RunFileState.FAILED
    assert isinstance(error, OSError) and str(error) == "original failure"
    assert manager.store.get(record.id) == confirmed
    assert confirmed.files == files
    assert output.read_text() == "original result"


@pytest.mark.parametrize("kind, pattern, policy, remove_source, rewrite", [
    ("output", True, "always", False, True),
    ("cache", True, "always", True, True),
    ("cache", False, "missing", False, False),
])
def test_ended_collection_retry_keeps_published_members(
    tmp_path, monkeypatch, kind, pattern, policy, remove_source, rewrite,
):
    from kkrunner.execution import ExecutionStatus

    local, remote = _roots(tmp_path)
    for name in ("first-1.dat", "second-1.dat"):
        (remote / name).write_text(name)
    target = SshTarget("loopback")
    client = execution_configuration(target=target)
    # Collection batches by role, not by declaration. Overlap exercises both
    # multiple declarations and multiple members of the same declaration.
    names = ("*-1.dat", "second-*.dat") if pattern else ("first-1.dat", "second-1.dat")
    declarations = tuple(FileEntry(local / name, remote / name, kind="pattern" if pattern else "file",
                                   availability_state="pending") for name in names)
    files = FileManifest(
        outputs=OutputFiles(declarations=declarations if kind == "output" else (), caches=declarations if kind == "cache" else ()),
        mapping=FileMapping(local, remote), output_sync=FileSyncPolicy(policy))
    record = RunRecord.new(store=None,
        directory=local, remote_directory=remote, target=target, files=files,
    )
    monkeypatch.setattr(file_transport, "query_target_files", local_query_files)
    calls = []
    from kkrunner.files import transfer
    publish = transfer._publish_staged_file
    fail_publication = True

    def observed_publish(temporary, destination, **kwargs):
        calls.append(destination.name)
        if fail_publication and len(calls) == 2:
            raise OSError("second member publication failed")
        return publish(temporary, destination, **kwargs)

    monkeypatch.setattr(transfer, "_publish_staged_file", observed_publish)
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    confirmed, error = finish_files(record.update_native(status))
    partial = confirmed.files
    assert isinstance(error, OSError)
    retained, pending = calls
    assert {retained, pending} == {"first-1.dat", "second-1.dat"}
    assert (local / retained).read_text() == retained
    assert not (local / pending).exists()
    entries = {Path(entry.local_path).name: entry for _, members in partial.outputs.result_groups() for entry in members}
    first, second = entries[retained], entries[pending]
    assert first.availability_state == "available"
    assert (first.version is not None) == (kind == "output")
    assert second.availability_state == "failed"
    assert second.version is None
    if kind == "output":
        assert tuple(partial.outputs.versions_by_path().values()) == (first.version,)
    if remove_source:
        (remote / retained).unlink()
    if rewrite:
        (local / retained).write_text("another producer")
    (remote / "second-new.dat").write_text("unrelated later file")

    def exact_queries_only(self, sources, *, root=None, digest=False):
        assert root is None, "A retry may not expand remote patterns"
        return local_query_files(self, sources, digest=digest)

    monkeypatch.setattr(file_transport, "query_target_files", exact_queries_only)
    fail_publication = False
    confirmed, error = finish_files(replace(record.update_native(status), file_state=RunFileState.COLLECTING, files=partial.with_outputs(partial.outputs.publish_results(retry_failed=True))))
    completed = confirmed.files
    if rewrite and kind == "output":
        assert isinstance(error, OSError)
        assert "Published output changed before capture" in str(error)
        assert completed.outputs.captured_at is None
        first = completed.outputs.versions_by_path()[str(local / retained)]
        assert first.digest == tuple(partial.outputs.versions_by_path().values())[0].digest
        assert not first.is_current(local / retained)
        # A second retry must still reject the changed bytes.
        confirmed, error = finish_files(
            replace(record.update_native(status), file_state=RunFileState.COLLECTING, files=completed.with_outputs(completed.outputs.publish_results(retry_failed=True))),
        )
        assert isinstance(error, OSError)
        assert confirmed.files.outputs.captured_at is None
        return
    assert error is None
    assert {entry.availability_state for _, entries in completed.outputs.result_groups() for entry in entries} == {"available"}
    assert calls == [retained, pending, pending]
    assert (local / retained).read_text() == ("another producer" if rewrite else retained)
    assert (local / pending).read_text() == pending
    assert not (local / "second-new.dat").exists()
    if kind == "output":
        assert {Path(_path).name for _path, version in completed.outputs.versions_by_path().items()} == {"first-1.dat", "second-1.dat"}


def test_published_directory_does_not_satisfy_required_file_pattern(tmp_path, monkeypatch):
    from kkrunner.execution import ExecutionStatus

    local, remote = _roots(tmp_path)
    (local / "tree.dat").mkdir()
    target = SshTarget("loopback")
    record = RunRecord.new(store=None,
        directory=local, remote_directory=remote, target=target,
        files=FileManifest(
            outputs=OutputFiles(declarations=(
                FileEntry(local / "tree.dat", remote / "tree.dat", kind="directory",
                          availability_state="available"),
                FileEntry(local / "*.dat", remote / "*.dat", kind="pattern", availability_state="pending"),
            )),
            mapping=FileMapping(local, remote)),
    )
    monkeypatch.setattr(file_transport, "query_target_files", local_query_files)
    confirmed, error = finish_files(
        record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)),
    )
    files = confirmed.files
    assert isinstance(error, FileNotFoundError)
    assert ordinary_outputs(files.outputs)[0].availability_state == "available"
    assert len(ordinary_outputs(files.outputs)) == 1
    assert files.outputs.failed_declarations[0].availability_state == "failed"


@pytest.mark.parametrize("fail_kind", ["output", "cache"])
def test_failed_pattern_discovery_never_starts_or_retries_transfer(tmp_path, monkeypatch, fail_kind):
    from kkrunner.execution import ExecutionStatus

    local, remote = _roots(tmp_path)
    for name in ("stdout", "first.dat", "cache.dat"):
        (remote / name).write_text(name)
    target = SshTarget("loopback")
    initial = (FileEntry(remote_path=remote / "bad-existing.dat"),) if fail_kind == "cache" else ()
    record = RunRecord.new(store=None,
        directory=local, remote_directory=remote, target=target,
        files=FileManifest(
            outputs=named_outputs((FileEntry(local / "first*.dat", remote / "first*.dat", kind="pattern", availability_state="pending"),
                     FileEntry(local / "bad*.dat", remote / "bad*.dat", kind="pattern", availability_state="pending")) if fail_kind == "output"
                    else (FileEntry(local / "first*.dat", remote / "first*.dat", kind="pattern", availability_state="pending"),), caches=((FileEntry(local / "bad*.dat", remote / "bad*.dat", kind="pattern", availability_state="pending"),)
                    if fail_kind == "cache" else ()) + initial, stdout=FileEntry(local / "stdout", remote / "stdout", availability_state="pending"),
                    cache_baselines=tuple((entry.remote_path, FileFingerprint(1, 2, 0o100644, 0, 0, 0)) for entry in initial)),
            mapping=FileMapping(local, remote)),
    )
    from kkrunner.files.queries import discover_members
    queries = []
    original = SshTarget.call

    def discover(self, operation, *args, **kwargs):
        if operation.function is discover_members:
            sources = [path for path, _ in args[0]]
            queries.extend(sources)
            if any("bad*" in path for path in sources):
                raise PermissionError("cannot expand source")
        return original(self, operation, *args, **kwargs)

    def unexpected_transfer(*args, **kwargs):
        pytest.fail("No download may start before every pattern is resolved")

    monkeypatch.setattr(SshTarget, "call", discover)
    monkeypatch.setattr(file_transport, "get_files", unexpected_transfer)
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    confirmed, error = finish_files(record.update_native(status))
    files = confirmed.files
    assert isinstance(error, PermissionError)
    assert str(error) == "cannot expand source"
    assert confirmed.file_failure_phase.value == "discovery"
    assert len(queries) == 2
    assert not tuple(local.iterdir())
    assert all(entry.kind in ("pattern", "file") for _, entries in files.outputs.result_groups() for entry in entries)
    assert all(entry.kind == "pattern" for entry in files.outputs.failed_declarations)
    assert files.outputs.failed_declarations
    assert files.outputs.caches == initial
    assert set(initial) <= set(files.namespace_entries())
    assert not any(entry.kind in ("pattern", "tree") for entry in files.outputs.entries)
    assert not any(entry.kind in ("pattern", "tree") for entry in files.outputs.caches)

    (remote / "bad-new.dat").write_text("new")
    failed = confirmed
    with pytest.raises(ValueError, match="discovery failed"):
        RunManager()._reopen_download_owned(failed)
    assert failed.files == files
    assert len(queries) == 2
    assert not tuple(local.iterdir())


@pytest.mark.parametrize("failure", ["mapping", "transport"])
def test_historical_restore_records_common_failure_for_every_member(tmp_path, monkeypatch, failure):
    local, remote = _roots(tmp_path)
    entries = tuple(FileEntry(local / name, remote / name) for name in ("first", "second"))
    for entry in entries:
        Path(entry.remote_path).write_text(Path(entry.remote_path).name)
    manager, record = _history(tmp_path, FileManifest(
        outputs=OutputFiles(declarations=entries), mapping=FileMapping(local, remote)))
    calls = []

    def fail(*args, **kwargs):
        calls.append(True)
        raise ConnectionError("connection lost")

    if failure == "mapping":
        def validate(self):
            raise PermissionError("Cannot validate recorded local root")
        monkeypatch.setattr(FileMapping, "check_local_root", validate)
        message = "Cannot validate recorded local root"
    else:
        message = "connection lost"
    monkeypatch.setattr(SshTarget, "call_stream", fail)
    restored = manager.retrieve_result_files(record)
    assert calls == ([True] if failure == "transport" else [])
    assert not list(local.iterdir())
    assert len(ordinary_outputs(restored.files.outputs)) == 2
    assert all(entry.availability_state == "failed" and message in entry.availability_message
               for entry in ordinary_outputs(restored.files.outputs))
    assert manager.store.get(record.id) == restored


def test_historical_retrieval_uses_final_canonical_version(tmp_path):

    local, remote = _roots(tmp_path)
    inputs, outputs = [], []
    for name in ("in-place", "repeated-output"):
        path = local / name
        initial_source = remote / ("initial-" + name)
        final_source = remote / ("final-" + name)
        path.write_text("original")
        initial_source.write_text("original")
        initial = FileEntry(path, initial_source, version=FileVersion.capture(path, require_digest=True))
        path.write_text("changed")
        final = FileEntry(path, final_source, version=FileVersion.capture(path, require_digest=True))
        path.unlink()
        if name == "in-place":
            inputs.append(initial)
            final_source.write_text("changed")
        else:
            outputs.append(initial)
            final_source.write_text("original")
        outputs.append(final)

    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=SshTarget("loopback"),
        files=FileManifest(input_declarations=tuple(inputs),
            outputs=OutputFiles(declarations=None, members=tuple(outputs), captured_at="2026-10-13T08:00:00+00:00"),
            mapping=FileMapping(local, remote)),
    ))
    record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE,
                           execution=record.execution.submitted("historical"))
    restored = manager.retrieve_result_files(record)
    assert (local / "in-place").read_text() == "changed"
    assert not (local / "repeated-output").exists()
    assert restored.files.inputs == record.files.inputs
    assert restored.files.outputs.versions_by_path() == record.files.outputs.versions_by_path()
    assert restored.files.outputs.entries[0].availability_state == "available"


@pytest.mark.parametrize("history", ["captured", "uncaptured", "failed_discovery", "input_only", "unresolved", "merged"])
def test_history_restores_only_recorded_members_without_discovery(tmp_path, monkeypatch, history):
    from kkrunner.runs import FailurePhase
    from kkrunner.files.queries import discover_members
    from kkrunner.support import durability

    local, remote = _roots(tmp_path)
    captured = history in ("captured", "input_only")
    include_outputs = history in ("captured", "uncaptured", "merged")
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
    if history == "unresolved":
        files = FileManifest(input_declarations=(input_pattern,),
            outputs=OutputFiles(declarations=(output_pattern,)), mapping=FileMapping(local, remote))
    elif history == "input_only":
        files = FileManifest(input_declarations=None, input_members=(source,),
            outputs=OutputFiles(declarations=None, captured_at="2026-12-01T00:00:00+00:00"),
            mapping=FileMapping(local, remote))
    elif history == "merged":
        source = replace(source, version=None)
        stdout = replace(stdout, version=None)
        files = FileManifest(input_declarations=(source,), stdin_path=source.local_path,
            outputs=named_outputs(stdout=stdout, stderr=stdout), mapping=FileMapping(local, remote))
    else:
        if not captured:
            entries += (output_pattern,)
        files = FileManifest(input_declarations=None, input_members=(source, cache, ignored),
            outputs=named_outputs(entries, stdout=stdout, stderr=stderr,
                uncollected=(scratch,), caches=(FileEntry(cache.local_path, cache.remote_path),),
                concrete=captured, captured_at="2026-12-01T00:00:00+00:00" if captured else None),
            mapping=FileMapping(local, remote))
    manager, record = _history(tmp_path, files, return_code=0)
    if history == "failed_discovery":
        record = save_snapshot(record, file_state=RunFileState.FAILED,
            file_failure_phase=FailurePhase.DISCOVERY, file_message="discovery failed")

    original_call, real_sync = SshTarget.call, durability.fsync_directory

    def call(target, operation, *args, **kwargs):
        assert operation.function is not discover_members and history != "unresolved"
        return original_call(target, operation, *args, **kwargs)

    def sync(path):
        assert not Path(path).is_relative_to(local)
        return real_sync(path)

    monkeypatch.setattr(SshTarget, "call", call)
    monkeypatch.setattr(file_transport, "query_target_files", lambda *a, **k: pytest.fail("Restore must not query or rediscover files"))
    monkeypatch.setattr(durability, "fsync_directory", sync)
    monkeypatch.setattr(durability, "sync_file_data", lambda *_: pytest.fail("Historical copies are not result capture"))
    if history == "unresolved":
        monkeypatch.setattr(SshTarget, "call_stream", lambda *a, **k: pytest.fail("Unresolved patterns cannot transfer"))
    restored = manager.retrieve_result_files(record)
    assert restored.files.inputs == files.inputs
    assert restored.files.outputs.versions_by_path() == files.outputs.versions_by_path()
    assert manager.store.get(record.id) == restored
    if history in ("input_only", "unresolved"):
        assert restored == record
        if history == "input_only":
            assert source.version.is_current(source.local_path)
        else:
            assert not (local / "file1.dat").exists()
        return
    if history == "merged":
        assert (local / "file[1].dat").read_text() == "file[1].dat"
        assert (local / "stdout[1].dat").read_text() == "stdout[1].dat"
        assert restored.files.outputs.stdout is restored.files.outputs.stderr
        assert restored.files.outputs.stdout.availability_state == "available"
        return

    expected = {"cache", "ignored", "present", "occupied"}
    if history != "failed_discovery":
        expected.add("file[1].dat")
    if include_outputs:
        expected.update(("part-*.dat", "alias.dat", "stdout[1].dat", "stderr[1].dat"))
        if not captured:
            expected.add("pending")
    assert {path.name for path in local.iterdir() if path.is_file()} == expected
    for name in expected:
        assert (local / name).read_text() == {"present": "keep local", "occupied": "external", "alias.dat": "part-*.dat"}.get(name, name)
    assert tree.is_dir() == empty.is_dir() == captured
    assert not skipped.exists()
    assert restored.files.outputs.uncollected == (scratch,)
    assert restored.files.outputs.caches[0].availability_state == "available"
    outputs = {entry.local_path: entry for entry in restored.files.outputs.entries if entry.kind == "file"}
    assert outputs[present.local_path] == present
    assert outputs[literal.local_path].availability_state == ("available" if include_outputs else "pending")
    assert outputs[pending.local_path].availability_state == ("available" if history == "uncaptured" else "pending")
    assert outputs[missing.local_path].availability_state == ("failed" if history == "uncaptured" else "pending")


@pytest.mark.parametrize("published, optional", [(False, False), (True, True)])
def test_frozen_file_disappearance_is_a_concrete_decision(tmp_path, published, optional):

    from kkrunner.execution import ExecutionStatus
    from .transfer_helpers import LoopbackFileTransfer as _OperationLoopbackTransport

    local, remote = _roots(tmp_path)
    pattern = local / "result-*.dat"
    first, second = local / "result-1.dat", local / "result-2.dat"
    for path in (first, second):
        (remote / path.name).write_text(path.name)
    files = FileManifest(
        outputs=OutputFiles(declarations=(FileEntry(pattern, remote / pattern.name, kind="pattern", optional=optional,
                           availability_state="pending"),)),
        mapping=FileMapping(local, remote), output_sync=FileSyncPolicy.ALWAYS)
    session = file_fixture(_OperationLoopbackTransport(), files)
    frozen = discover_fixture(session, ExecutionStatus(RunState.FINISHED, return_code=0))
    versions = {}
    if published:
        first.write_text(first.name)
        versions = {str(first): FileVersion.capture(first, require_digest=True)}
        session.files = frozen.with_outputs(frozen.outputs.publish_results({
            str(first): {"availability": ("available", None), "version": versions[str(first)]},
        }))
    else:
        (remote / first.name).unlink()
    (remote / second.name).unlink()
    (remote / "result-later.dat").write_text("not selected")
    if optional:
        result = collect_fixture(session, sync=False)
        assert result.outputs.captured_at is not None
        assert result.outputs.entries[-1].availability_state == "skipped"
    else:
        with pytest.raises(FileNotFoundError, match="disappeared"):
            collect_fixture(session, sync=False)
        assert session.files.outputs.captured_at is None
        assert session.files.outputs.entries[-1].availability_state == "failed"
        session.files = session.files.with_outputs(session.files.outputs.publish_results(retry_failed=True))
        with pytest.raises(FileNotFoundError, match="disappeared"):
            collect_fixture(session, sync=False)
    assert session.files.outputs.entries[0].availability_state == (
        "available" if published else "skipped" if optional else "failed"
    )
    assert session.files.outputs.versions_by_path() == versions
    assert not (local / "result-later.dat").exists()


def test_remote_collection_does_not_publish_uncollected_declaration_by_literal_name(tmp_path, monkeypatch):
    from kkrunner.execution import ExecutionStatus

    local, remote = _roots(tmp_path)
    path = "out[1]"
    (remote / path).write_text("literal output")
    target = SshTarget("loopback")
    stream = FileEntry(local / path, remote / path, availability_state="pending")
    # This declaration has no target-side location and cannot participate in
    # remote collection. Its spelling is also a literal stdout pathname.
    declaration = FileEntry(local / path, kind="pattern")
    record = RunRecord.new(
        directory=local, remote_directory=remote, target=target,
        files=FileManifest( outputs=OutputFiles(declarations=None,members=(stream,), stdout_index=0, uncollected=(declaration,)),
                           mapping=FileMapping(local, remote), output_sync=FileSyncPolicy.ALWAYS),
    )
    record = replace(record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)),
                     file_state=RunFileState.COLLECTING)
    confirmed, error = finish_files(record)
    assert error is None
    files = confirmed.files
    assert files.outputs.stdout.availability_state == "available"
    assert files.outputs.stdout.version.is_current(files.outputs.stdout.local_path)
    assert files.outputs.uncollected == (declaration,)
    assert (local / path).read_text() == "literal output"


@pytest.mark.parametrize("case", ["same", "changed", "metadata-only", "retained"])
def test_collection_preserves_previous_identity(tmp_path, case):
    from kkrunner.execution import ExecutionStatus
    from kkrunner.files.versions import FileVersionCaptureError

    local, remote = _roots(tmp_path)
    first, second = local / "first", local / "second"
    first.write_text("original result")
    original = FileVersion.capture(first, digest=case != "metadata-only")
    content = "original result" if case == "same" else "different result"
    if case == "retained":
        first.write_text(content)
    else:
        first.unlink()
    (remote / first.name).write_text(content)
    (remote / second.name).write_text("independent result")
    stdout = FileEntry(first, remote / first.name, version=original, availability_state="pending")
    stderr = FileEntry(second, remote / second.name)
    record = RunRecord.new(
        directory=local, remote_directory=remote, target=SshTarget("loopback"),
        files=FileManifest(
            outputs=named_outputs(stdout=stdout, stderr=stderr, concrete=True),
            mapping=FileMapping(local, remote), output_sync=FileSyncPolicy.CHANGED if case == "retained" else FileSyncPolicy.ALWAYS),
    )
    record = replace(record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)),
                     file_state=RunFileState.COLLECTING)
    confirmed, error = finish_files(record)
    outputs = confirmed.files.outputs
    if case == "same":
        assert error is None
        assert first.read_text() == content
        assert outputs.stdout.version.digest == original.digest
        assert outputs.stdout.version.is_current(first)
        assert outputs.captured_at is not None
        return
    assert outputs.captured_at is None
    assert outputs.stdout.availability_state == "failed"
    assert outputs.stdout.version is original
    if case == "changed":
        assert isinstance(error, OSError) and "expected digest" in str(error)
        assert not first.exists()
        assert outputs.stderr.availability_state == "available"
        assert outputs.stderr.version.is_current(second)
    else:
        assert isinstance(error, FileVersionCaptureError)
        assert not second.exists()
        if case == "retained":
            assert first.read_text() == content
        else:
            assert not first.exists()


def test_interrupted_history_publication_commits_completed_members(tmp_path, monkeypatch):
    from kkrunner.files import transfer

    local, remote = _roots(tmp_path)
    entries = []
    for name in ("result[1].dat", "result[2].dat"):
        path, source = local / name, remote / name
        path.write_text(name)
        source.write_text(name)
        version = FileVersion.capture(path, require_digest=True)
        path.unlink()
        entries.append(FileEntry(str(path), str(source), version=version))
    manager = RunManager(RunStore(tmp_path / "runs"))
    client = execution_configuration(target=SshTarget("loopback"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=client.target,
        backend=client.backend,
        files=FileManifest(
            mapping=FileMapping(str(local), str(remote)),
            outputs=OutputFiles(declarations=None,members=tuple(entries), captured_at="2026-10-13T08:00:00+00:00")),
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, return_code=0,
        execution=record.execution.submitted("historical"), file_state=RunFileState.DONE,
    )
    publish = transfer._publish_staged_file
    published = []

    def interrupt_second(temporary, destination, **kwargs):
        if published:
            raise KeyboardInterrupt
        result = publish(temporary, destination, **kwargs)
        published.append(str(destination))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(transfer, "_publish_staged_file", interrupt_second)
        with pytest.raises(KeyboardInterrupt):
            manager.retrieve_result_files(record)
    assert len(published) == 1
    current = manager.store.get(record.id)
    for entry in ordinary_outputs(current.files.outputs):
        complete = entry.local_path in published
        assert (entry.availability_state == "available") == complete
        assert (local / entry.local_path).exists() == complete
        if complete:
            assert (local / entry.local_path).read_text() == (local / entry.local_path).name
    restored = manager.retrieve_result_files(current)
    assert all(entry.availability_state == "available" for entry in ordinary_outputs(restored.files.outputs))
    assert [entry.version for entry in ordinary_outputs(restored.files.outputs)] == [entry.version for entry in entries]


def test_interrupted_historical_restore_releases_reserved_files_without_blocking_loop(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from kkrunner.support.client_loop import run_on_client_loop_sync

    manager, record = _one_result_history(tmp_path)
    path = Path(record.files.outputs.stdout.local_path)
    work = path.parent
    proposed = RunRecord.new(store=manager.store, directory=work, files=FileManifest(outputs=named_outputs(stdout=FileEntry(str(path)))))
    entered, release = Event(), Event()
    check = manager._check_conflicts

    def slow_check(*args):
        entered.set()
        assert release.wait(10)
        check(*args)
        raise KeyboardInterrupt

    def no_transfer(*args, **kwargs):
        pytest.fail("A cancelled reservation must not start a transfer")

    async def ping():
        return True

    monkeypatch.setattr(manager, "_check_conflicts", slow_check)
    monkeypatch.setattr(file_transport, "get_files", no_transfer)

    async def scenario(task):
        owner = manager.store.observation_lock(record)
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert not owner.acquire(blocking=False)
            assert await asyncio.wait_for(asyncio.to_thread(run_on_client_loop_sync, ping), 3)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(KeyboardInterrupt):
            task.result(timeout=5)
        assert owner.acquire(blocking=False)
        owner.release()
        assert manager.store.get(record.id) == record
        assert not path.exists()
        monkeypatch.setattr(manager, "_check_conflicts", check)
        assert not manager.conflicts(proposed)

    with ThreadPoolExecutor(max_workers=1) as pool:
        asyncio.run(scenario(pool.submit(manager.retrieve_result_files, record)))


def test_historical_restore_validates_all_mappings_before_transfer(tmp_path, monkeypatch):
    from kkrunner.runs.files import retrieve_result_files

    local, remote = _roots(tmp_path)
    first, second = local / "first", local / "second"
    target = SshTarget("loopback")
    record = RunRecord.new(
        directory=local, remote_directory=remote, target=target,
        files=FileManifest(
            outputs=OutputFiles(declarations=(
                FileEntry(first, remote / first.name),
                FileEntry(second, tmp_path / "outside" / second.name),
            )),
            mapping=FileMapping(local, remote)),
    )
    record = replace(record, state=RunState.FINISHED, file_state=RunFileState.DONE,
                     execution=record.execution.submitted("historical"))

    def unexpected(*args, **kwargs):
        pytest.fail("All paths must be validated before reservation or transfer")

    monkeypatch.setattr(file_transport, "get_files", unexpected)
    with pytest.raises(ValueError, match="outside source root"):
        retrieve_result_files(record, reserve=unexpected)
    assert not first.exists() and not second.exists()


def test_download_retry_rejects_unrelated_file_failure_before_reservation(tmp_path):
    from kkrunner.runs import FailurePhase

    manager = RunManager(RunStore(tmp_path / "runs"))
    record = RunRecord.new(store=manager.store, directory=tmp_path, target=SshTarget("cluster"), remote_directory="/remote",
        files=FileManifest(mapping=FileMapping(tmp_path, "/remote"),
            outputs=named_outputs(stdout=FileEntry(tmp_path / "run.out", "/remote/run.out"))))
    bad = save_snapshot(manager.store.save(record), state=RunState.FAILED, return_code=17,
        failure_phase=FailurePhase.EXECUTION, file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.FILES)
    competing = RunRecord.new(store=manager.store, directory=tmp_path, target=record.execution.target,
        remote_directory="/remote", files=record.files)
    with manager.store.observation_lock(competing):
        reserved = manager.reserve(competing)
        with pytest.raises(ValueError, match="Only failed downloads"):
            manager.collect_files(bad.id)
        assert manager.store.get(reserved.id) == reserved
    assert manager.store.get(bad.id) == bad


def test_local_history_retrieval_cannot_restore_missing_file(tmp_path):
    from tests._helpers import capture_output_fixture

    path = tmp_path / "out"
    path.write_text("result")
    files = capture_output_fixture(FileManifest(outputs=named_outputs(stdout=FileEntry(path))))
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(directory=tmp_path, files=files))
    record = save_snapshot(record, state=RunState.FINISHED, return_code=0, file_state=RunFileState.DONE,
        execution=record.execution.submitted("historical"))
    path.unlink()
    assert manager.retrieve_result_files(record) == record
    assert manager.store.get(record.id) == record
    assert not path.exists()
    assert record.files.outputs.stdout.version.state(path) is FileState.MISSING
