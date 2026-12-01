from tests._helpers import reserve_submitting
from tests._helpers import named_outputs, ordinary_outputs
from ._helpers import input_versions
from tests._helpers import execution_configuration

from kkrunner.files import OutputFiles
from ._helpers import attached_file_fixture, collect_fixture, discover_fixture, file_fixture

import asyncio
from unittest.mock import Mock

import pytest

from ._helpers import save_snapshot

from kkrunner import RunFileState
from kkrunner import RunState
from kkrunner.files import FileEntry, FileManifest, FileState, FileVersion
from kkrunner.files.manifest import FileMapping
from kkrunner.targets import SshTarget, LocalTarget
from kkrunner.runs.processing import finish_files
from kkrunner.client.file_access import plan_result_downloads
from kkrunner.runs import ExecutionMetadata, RunRecord, WorkingDirectory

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
        if operation.resolve() in (discover_members, archive_compressions):
            return LocalTarget().call(operation, *args, **kwargs)
        return original_sync(self, operation, *args, **kwargs)

    monkeypatch.setattr(SshTarget, "call", call_sync)
    original_stream = SshTarget.call_stream

    def call_stream(self, operation, *args, **kwargs):
        if operation.resolve() is send_archive:
            return LoopbackFileTransfer().call_stream(operation, *args, **kwargs)
        return original_stream(self, operation, *args, **kwargs)

    monkeypatch.setattr(SshTarget, "call_stream", call_stream)


def _batch_download(download):
    """Explicit per-file failure/locking spies, not the default transport."""
    from pathlib import Path
    from subprocess import SubprocessError
    from kkrunner.files.transfer import relative_file_map, transfer_path

    def get_files(self, files, source_directory, destination_directory, *,
                        results=None, digest=True, overwrite=True, expected_digests=None, best_effort=False):
        source_root = Path(source_directory).resolve()
        destination_root = Path(destination_directory).resolve()
        result = {} if results is None else results
        for name, source in relative_file_map(files, source_root, destination_root).items():
            source = transfer_path(source_root, source, source=True)
            destination = transfer_path(destination_root, name, source=False)
            options = {} if overwrite else {"overwrite": False}
            if expected_digests:
                expected = expected_digests.get(str(destination), expected_digests.get(name))
                if expected is not None:
                    options["expected_digests"] = {destination.name: expected}
            try:
                version = download(self, source, destination, digest=digest, **options)
            except (OSError, SubprocessError, RuntimeError) as exc:
                if not best_effort:
                    raise
                result[str(destination)] = str(exc)
            else:
                result[str(destination)] = version
        return result
    return get_files


def _download_resolved(target, destination, source, *, source_directory, expected_digest=None):
    """Exercise exact historical mapping with the shared transfer."""
    from pathlib import Path
    path = Path(destination)
    return file_transport.get_files(
        target, [(source, path.name)], source_directory, path.parent,
        overwrite=False, expected_digests={path.name: expected_digest} if expected_digest is not None else None,
    )


def _freeze_historical_outputs(record):
    from kkrunner.execution import ExecutionStatus

    session = attached_file_fixture(record.execution.target, record.files)
    return discover_fixture(session, ExecutionStatus(RunState.CANCELLED))


def test_history_restores_only_requested_literal_files_and_aliases(tmp_path, monkeypatch):
    from kkrunner import RunStore
    from kkrunner.runs import RunManager

    local_root, remote_root = tmp_path / "local", tmp_path / "remote[1]"
    local, remote = local_root / "calculation", remote_root / "calculation"
    local.mkdir(parents=True)
    remote.mkdir(parents=True)
    for name in ("run.inp", "start.pot", "run.out", "part-*.dat",
                 "part-a.dat", "part-b.dat", ".hidden.dat"):
        (remote / name).write_text(name)
    (local / "part-a.dat").write_text("keep local")

    def entry(name, source=None):
        return FileEntry(local / name, remote / (source or name))

    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=SshTarget("loopback"),
        files=FileManifest(
            inputs=(entry("run.inp"), entry("start.pot")),
            outputs=named_outputs((entry("part-a.dat"), entry("part-*.dat"),
                                 entry("alias.dat", "part-*.dat"), entry("missing.dat")),
                                stdout=entry("run.out")),
            mapping=FileMapping(local_root, remote_root),
        ),
    ))
    record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE,
                           execution=record.execution.submitted("historical"))

    def unexpected_query(*args, **kwargs):
        pytest.fail("Historical restoration must not query or discover remote files first")

    from kkrunner.files.queries import discover_members
    original_call = SshTarget.call

    def call(target, operation, *args, **kwargs):
        if operation.resolve() is discover_members:
            unexpected_query()
        return original_call(target, operation, *args, **kwargs)

    monkeypatch.setattr(SshTarget, "call", call)
    monkeypatch.setattr(file_transport, "query_target_files", unexpected_query)
    restored = manager.retrieve_result_files(record)
    for name in ("run.inp", "start.pot", "run.out", "part-*.dat"):
        assert (local / name).read_text() == name
        assert (local / name).stat().st_mtime_ns == (remote / name).stat().st_mtime_ns
    assert (local / "alias.dat").read_text() == "part-*.dat"
    assert (local / "part-a.dat").read_text() == "keep local"
    for name in ("part-b.dat", ".hidden.dat", "missing.dat"):
        assert not (local / name).exists()
    outputs = {entry.local_path: entry for entry in restored.files.outputs.collected()}
    for name in ("run.out", "part-*.dat", "alias.dat"):
        assert outputs[str(local / name)].availability_state == "available"
    assert outputs[str(local / "missing.dat")].availability_state == "failed"
    assert restored.files.inputs == record.files.inputs
    assert manager.store.get(record.id) == restored


@pytest.mark.parametrize("wildcard", [False, True])
@pytest.mark.parametrize("explicit_remote", [False, True])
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


@pytest.mark.parametrize("transfer_error", [False, True])
@pytest.mark.parametrize("changed", [False, True])
def test_historical_batch_preserves_confirmed_versions_and_independent_member_failures(tmp_path, monkeypatch, transfer_error, changed):
    """Restore a real mixed result batch without hashing existing copies or querying the target."""
    from dataclasses import replace
    import os
    from threading import get_ident
    from kkrunner import RunStore, RunManager
    from kkrunner.files import queries
    from kkrunner.files.transfer import send_archive

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    names = ("run.out", "auxiliary.dos", "metadata-only", "existing.dat", "verified.dat")
    paths = {name: local / name for name in names}
    versions = {}
    for name, path in paths.items():
        path.write_text("original")
        digest = name != "metadata-only"
        version = FileVersion.capture(path, digest=digest, require_digest=digest)
        versions[name] = replace(version, fingerprint=None) if name == "existing.dat" else version
        if name != "existing.dat":
            path.unlink()
        if name != "auxiliary.dos" or transfer_error:
            (remote / name).write_text("changed" if changed and name == "verified.dat" else "original")
    entries = {name: FileEntry(path, remote / name, optional=name == "auxiliary.dos", version=versions[name])
               for name, path in paths.items()}
    files = FileManifest(outputs=named_outputs(tuple(entries[name] for name in names[1:]),
        stdout=entries["run.out"], captured_at="2026-10-13T08:00:00+00:00", materialized=True),
        mapping=FileMapping(local, remote))
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = store.save(RunRecord.new(directory=local, remote_directory=remote, target=SshTarget("loopback"), files=files))
    record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE,
                           execution=record.execution.submitted("historical"))
    original_open, original_read = os.open, queries.open_regular_file
    original_stream, original_get, update = SshTarget.call_stream, file_transport.get_files, store.update
    transfers, writes, receipts = [], [], {}
    caller = get_ident()

    def open_source(path, *args, **kwargs):
        if transfer_error and os.fsdecode(path) == str(remote / "auxiliary.dos"):
            raise PermissionError("cannot retrieve auxiliary")
        return original_open(path, *args, **kwargs)

    def read(path, **kwargs):
        assert str(path) != str(paths["existing.dat"]), "Existing results must not be rehashed"
        return original_read(path, **kwargs)

    def download(target, operation, *args, **kwargs):
        if operation.resolve() is send_archive:
            transfers.append(get_ident())
            assert len(kwargs["files"]) == 4
        return original_stream(target, operation, *args, **kwargs)

    def collect(*args, **kwargs):
        result = original_get(*args, **kwargs)
        receipts.update(result)
        return result

    def publish(candidate, updater):
        if candidate.id == record.id:
            writes.append(candidate.id)
        return update(candidate, updater)

    monkeypatch.setattr(os, "open", open_source)
    monkeypatch.setattr(queries, "open_regular_file", read)
    monkeypatch.setattr(SshTarget, "call_stream", download)
    monkeypatch.setattr(file_transport, "get_files", collect)
    monkeypatch.setattr(file_transport, "query_target_files", lambda *a, **k: pytest.fail("Restore must not query target files"))
    monkeypatch.setattr(store, "update", publish)
    restored = manager.retrieve_result_files(record)
    assert transfers == [caller] and writes == [record.id]
    assert restored.files.outputs.versions_by_path() == record.files.outputs.versions_by_path()
    outputs = {entry.local_path: entry for entry in restored.files.outputs.entries}
    for name in names:
        path = paths[name]
        entry = outputs[str(path)]
        if name == "existing.dat":
            assert entry == entries[name] and path.read_text() == "original"
            assert str(path) not in receipts
        elif name == "auxiliary.dos" or (name == "verified.dat" and changed):
            assert entry.availability_state == "failed" and not path.exists()
            assert isinstance(receipts[str(path)], str)
            assert ("cannot retrieve auxiliary" if transfer_error else "not retrieved") in entry.availability_message if name == "auxiliary.dos" else "overwritten" in entry.availability_message
        else:
            assert entry.availability_state == "available" and path.read_text() == "original"
            assert receipts[str(path)].digest == versions[name].digest
    assert store.get(record.id) == restored


@pytest.mark.parametrize("concurrent", ["unrelated", "active", "mismatch", "directory", "remote_writer", "remote_reader"])
def test_historical_transfer_does_not_hold_submission_locks(tmp_path, monkeypatch, concurrent):
    """Reserve from another store during transfer; publish only if still safe."""
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from threading import Event

    from kkrunner import MemoryRunStore, RunStore
    from kkrunner.runs import DuplicateSubmissionError
    from kkrunner.runs.manager import RunManager

    disk, memory = RunStore(tmp_path / "runs"), MemoryRunStore()
    manager = RunManager(disk, conflict_stores=(memory,))
    other = RunManager(memory, conflict_stores=(disk,))
    work = tmp_path / "work"
    work.mkdir()
    path = work / "result.out"
    path.write_text("historical")
    version = FileVersion.capture(path, require_digest=True)
    path.unlink()
    remote = tmp_path / "remote"
    remote.mkdir()
    source = remote / "result.out"
    source.write_text("wrong version" if concurrent == "mismatch" else "historical")
    client = execution_configuration(target=SshTarget("loopback"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=work, remote_directory=remote,
        target=client.target, backend=client.backend,
        files=FileManifest(
            mapping=FileMapping(str(work), str(remote)),
            outputs=OutputFiles((FileEntry(str(path), str(source), version=version),), stdout_index=0, captured_at="2026-10-13T08:00:00+00:00", materialized=True),
        ),
    ))
    record = save_snapshot(
        record,
        state=RunState.FINISHED,
        return_code=0,
        execution=record.execution.submitted("historical"),
        file_state=RunFileState.DONE,
    )
    downloading, release = Event(), Event()

    def download(self, source_path, destination, **kwargs):
        assert str(source_path) == str(source)
        assert str(destination) == str(path)
        downloading.set()
        assert release.wait(5), "transfer was not released"
        return LoopbackFileTransfer.get_file(self, source_path, destination, **kwargs)

    monkeypatch.setattr(file_transport, "get_files", _batch_download(download))

    def submit():
        if concurrent in ("remote_writer", "remote_reader"):
            unrelated = tmp_path / "unrelated" / "result.out"
            entry = FileEntry(str(unrelated), str(source))
            files = FileManifest(
                outputs=OutputFiles((entry,) if concurrent == "remote_writer" else ()),
                inputs=(entry,) if concurrent == "remote_reader" else (),
                mapping=FileMapping(str(unrelated.parent), str(remote)), input_sync="never",
            )
            proposed = RunRecord.new(store=other.store, directory=unrelated.parent, remote_directory=remote,
                                        target=client.target, files=files)
            if concurrent == "remote_writer":
                with pytest.raises(DuplicateSubmissionError):
                    reserve_submitting(other, proposed)
                return
            return reserve_submitting(other, proposed)
        if concurrent == "directory":
            proposed = RunRecord.new(store=other.store, directory=work, files=FileManifest(
                inputs=(FileEntry(str(work), kind="directory"),),
            ))
            with pytest.raises(DuplicateSubmissionError):
                reserve_submitting(other, proposed)
            return
        target = work / "unrelated.out" if concurrent in ("unrelated", "mismatch") else path
        proposed = RunRecord.new(store=other.store, directory=work, files=FileManifest(outputs=named_outputs(stdout=FileEntry(str(target)))))
        if concurrent == "active":
            with pytest.raises(DuplicateSubmissionError):
                reserve_submitting(other, proposed)
            return
        return reserve_submitting(other, proposed)

    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(manager.retrieve_result_files, record)
        try:
            assert downloading.wait(5), "transfer did not start"
            assert not path.exists()
            assert disk.runs() == (record,)
            assert not memory.runs()
            # Even an independently configured manager in this process
            # sees the internal reservation. Neither application store owns it.
            independent = RunManager(RunStore(tmp_path / "independent"))
            proposed = RunRecord.new(store=independent.store, directory=work, files=FileManifest(
                outputs=OutputFiles((FileEntry(str(path)),), stdout_index=0),
            ))
            (reservation,) = independent.conflicts(proposed)
            assert manager.conflicts(proposed) == (reservation,)
            assert other.conflicts(proposed) == (reservation,)
            with pytest.raises(DuplicateSubmissionError):
                reserve_submitting(independent, proposed)
            run = pool.submit(submit).result(timeout=3)
            if concurrent not in ("directory", "active", "remote_writer"):
                assert run.state == RunState.SUBMITTING
        finally:
            release.set()
        restored = future.result(timeout=5)
        assert restored.state == RunState.FINISHED
        if concurrent == "mismatch":
            assert not path.exists()
            assert restored.files.outputs.stdout.availability_state == "failed"
            assert "overwritten" in restored.files.outputs.stdout.availability_message
        else:
            assert path.read_text() == "historical"
    assert not tuple(work.glob(".*.tmp"))
    assert [r.id for r in disk.runs()] == [record.id]
    assert reservation not in independent.conflicts(proposed)


@pytest.mark.parametrize("project_scoped", [False, True])
def test_historical_wildcard_download_uses_transport_staging(tmp_path, monkeypatch, project_scoped):
    from kkrunner import RunStore
    from kkrunner.runs.manager import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    for name in ("part-a.dat", "part-b.dat"):
        (remote / name).write_text(name)
    pattern = local / "part-*.dat"
    remote_pattern = remote / pattern.name
    client = execution_configuration(target=SshTarget("loopback"))
    if project_scoped:
        from kkrunner.projects.repository import ProjectRepository

        projects = ProjectRepository(tmp_path / "projects")
        project = projects.create("Historical results")
        manager = RunManager(project_repository=projects)
        project_id = project.id
    else:
        manager = RunManager(RunStore(tmp_path / "runs"))
        project_id = None
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, project_id=project_id, target=client.target, backend=client.backend,
        remote_directory=remote,
        files=FileManifest(
            outputs=OutputFiles((FileEntry(str(pattern), str(remote_pattern), kind="pattern"),)),
            mapping=FileMapping(str(local), str(remote)),
        ),
    ))
    record = save_snapshot(
        record,
        state=RunState.FAILED,
        execution=record.execution.submitted("historical"),
        file_state=RunFileState.DONE,
        files=_freeze_historical_outputs(record),
    )

    (remote / "part-later.dat").write_text("not a historical artifact")
    original = LoopbackFileTransfer.get_file

    def download(self, source, destination, **kwargs):
        from pathlib import Path
        assert Path(destination).parent == local
        assert not Path(destination).exists()
        assert kwargs["overwrite"] is False
        return original(self, source, destination, **kwargs)

    monkeypatch.setattr(file_transport, "get_files", _batch_download(download))
    restored = manager.retrieve_result_files(record)
    assert restored.state == RunState.FAILED
    assert sorted(p.name for p in local.iterdir()) == ["part-a.dat", "part-b.dat"]
    assert (local / "part-a.dat").read_text() == "part-a.dat"
    assert (local / "part-b.dat").read_text() == "part-b.dat"


def test_directory_reservation_prevents_historical_download(tmp_path, monkeypatch):
    from kkrunner import RunStore
    from kkrunner.runs import DuplicateSubmissionError
    from kkrunner.runs.manager import RunManager

    manager = RunManager(RunStore(tmp_path / "runs"))
    work = tmp_path / "work"
    work.mkdir()
    path = work / "output.dat"
    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / path.name).write_text("historical")
    client = execution_configuration(target=SshTarget("loopback"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=work, remote_directory=remote, target=client.target, backend=client.backend,
        files=FileManifest(outputs=OutputFiles((FileEntry(str(path), str(remote / path.name)),), stdout_index=0),
                           mapping=FileMapping(str(work), str(remote))),
    ))
    record = save_snapshot(
        record,
        state=RunState.FAILED,
        execution=record.execution.submitted("historical"),
        file_state=RunFileState.DONE,
    )
    reader = RunRecord.new(store=manager.store, directory=work, files=FileManifest(
        inputs=(FileEntry(str(work), kind="directory"),),
    ))

    with manager.store.observation_lock(reader):
        active = manager.reserve(reader)
        with pytest.raises(DuplicateSubmissionError):
            manager.retrieve_result_files(record)
        assert not tuple(work.iterdir())
        assert manager.store.get(record.id) == record
    save_snapshot(active, state=RunState.FAILED, file_state=RunFileState.DONE)
    # Even abandoned preprocessing is not implicitly recovered by a download.
    abandoned = manager.reserve(RunRecord.new(store=manager.store, directory=work, files=reader.files))
    with pytest.raises(DuplicateSubmissionError):
        manager.retrieve_result_files(record)
    assert manager.store.get(abandoned.id) == abandoned
    assert not path.exists()
    assert manager.refresh((abandoned,))[0].file_state == RunFileState.FAILED
    proposed = RunRecord.new(store=manager.store, directory=work, files=reader.files)

    def download(self, source, destination, **kwargs):
        assert {r.id for r in manager.store.runs()} == {record.id, reader.id, abandoned.id}
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(manager, proposed)
        return LoopbackFileTransfer.get_file(self, source, destination, **kwargs)

    monkeypatch.setattr(file_transport, "get_files", _batch_download(download))
    assert manager.retrieve_result_files(record).files.outputs.stdout.availability_state == "available"
    assert not manager.conflicts(proposed)
    assert path.read_text() == "historical"
    assert tuple(work.iterdir()) == (path,)
    assert {r.id for r in manager.store.runs()} == {record.id, reader.id, abandoned.id}


def test_restore_wildcard_alias_conflicts_with_canonical_destination(tmp_path, monkeypatch):
    from kkrunner import RunStore
    from kkrunner.runs.manager import RunManager
    from kkrunner.runs import DuplicateSubmissionError

    local = tmp_path / "local"
    remote = tmp_path / "remote"
    (local / "actual").mkdir(parents=True)
    (local / "changed").mkdir()
    (remote / "actual").mkdir(parents=True)
    # The historic mapping refers to actual/, but the alias has moved.
    (local / "alias").symlink_to(local / "changed", target_is_directory=True)
    (remote / "actual" / "result.dat").write_text("historical")
    client = execution_configuration(target=SshTarget("loopback"))
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=client.target,
        backend=client.backend, files=FileManifest(
            outputs=OutputFiles((FileEntry(str(local / "alias" / "*.dat"), str(remote / "actual" / "*.dat"), kind="pattern"),)),
            mapping=FileMapping(str(local), str(remote)),
        ),
    ))
    record = save_snapshot(
        record,
        state=RunState.FAILED,
        execution=record.execution.submitted("historical"),
        file_state=RunFileState.DONE,
        files=_freeze_historical_outputs(record),
    )
    path = local / "actual" / "result.dat"
    proposed = RunRecord.new(store=manager.store, directory=local, files=FileManifest(
        outputs=OutputFiles((FileEntry(str(path)),), stdout_index=0),
    ))
    with manager.store.observation_lock(proposed):
        active = manager.reserve(proposed)
        with pytest.raises(DuplicateSubmissionError):
            manager.retrieve_result_files(record)
        assert not path.exists()
    save_snapshot(active, state=RunState.FAILED, file_state=RunFileState.DONE)
    manager.retrieve_result_files(record)
    assert path.read_text() == "historical"
    assert not (local / "changed" / "result.dat").exists()


@pytest.mark.parametrize("existing", (False, True))
def test_declared_historical_output_glob_excludes_uncollected_files(tmp_path, existing, monkeypatch):
    local = tmp_path / "local"
    remote = tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    for name in ("scratch.dat", "result.dat"):
        (remote / name).write_text(name)
    from kkrunner import RunStore
    from kkrunner.runs import RunManager

    if existing:
        (local / "scratch.dat").write_text("local scratch")
    client = execution_configuration(target=SshTarget("loopback"))
    manager = RunManager(RunStore(tmp_path / "runs"))
    pattern = str(local / "*.dat")
    run = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=client.target,
        backend=client.backend,
        files=FileManifest(
            mapping=FileMapping(str(local), str(remote)),
            outputs=OutputFiles((
                FileEntry(pattern, str(remote / "*.dat"), kind="pattern"),
                FileEntry(str(local / "scratch.dat"), str(remote / "scratch.dat"), collect=False),
            )),
        ),
    ))
    run = save_snapshot(
        run,
        state=RunState.FAILED,
        execution=run.execution.submitted("historical"),
        file_state=RunFileState.DONE,
        files=_freeze_historical_outputs(run),
    )
    manager.retrieve_result_files(run)
    assert (local / "result.dat").read_text() == "result.dat"
    if existing:
        assert (local / "scratch.dat").read_text() == "local scratch"
    else:
        assert not (local / "scratch.dat").exists()


@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize("remote_exists", [False, True])
def test_restore_input_does_not_create_output_artifact(tmp_path, captured, remote_exists, monkeypatch):
    from kkrunner import RunStore
    from kkrunner.runs.manager import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    source = local / "input.inp"
    source.write_text("original input")
    version = FileVersion.capture(source, require_digest=True)
    source.unlink()
    if remote_exists:
        (remote / source.name).write_text("original input")
    client = execution_configuration(target=SshTarget("loopback"))
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=client.target,
        backend=client.backend,
        files=FileManifest(
            inputs_materialized=captured,
            inputs=((FileEntry(str(source), str(remote / source.name), version=version),)
                    if captured else (FileEntry(str(source), str(remote / source.name)),)),
            outputs=OutputFiles(captured_at="2026-10-13T08:00:00+00:00", materialized=True) if captured else OutputFiles(),
            mapping=FileMapping(str(local), str(remote)),
        ),
    ))
    record = save_snapshot(
        record,
        state=RunState.FINISHED,
        return_code=0,
        execution=record.execution.submitted("historical"),
        file_state=RunFileState.DONE,
    )
    restored = manager.retrieve_result_files(record)
    assert source.exists() == remote_exists
    if remote_exists:
        assert source.read_text() == "original input"
        assert version.state(source) is FileState.CURRENT
    assert restored == record
    assert not any(entry for _, entries in restored.files.outputs.result_groups() for entry in entries)
    assert not restored.files.outputs.failed_declarations
    assert manager.store.get(record.id) == record


def test_history_write_failure_is_not_a_transfer_failure(tmp_path, monkeypatch):
    from kkrunner import RunStore
    from kkrunner.runs.manager import RunManager
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    output = local / "output.dat"
    (remote / output.name).write_text("result")
    client = execution_configuration(target=SshTarget("loopback"))
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=client.target,
        backend=client.backend,
        files=FileManifest(
            outputs=OutputFiles((FileEntry(str(output), str(remote / output.name)),)),
            mapping=FileMapping(str(local), str(remote)),
        ),
    ))
    record = save_snapshot(
        record,
        state=RunState.FINISHED,
        return_code=0,
        execution=record.execution.submitted("historical"),
        file_state=RunFileState.DONE,
    )
    update = manager.store.update

    def fail_history_write(candidate, updater):
        if candidate.id == record.id:
            updated = updater(candidate)
            assert ordinary_outputs(updated.files.outputs)[0].availability_state == "available"
            raise OSError("history is read-only")
        return update(candidate, updater)

    monkeypatch.setattr(manager.store, "update", fail_history_write)
    with pytest.raises(OSError, match="history is read-only"):
        manager.retrieve_result_files(record)
    assert output.read_text() == "result"


@pytest.mark.parametrize("default_store", [True, False])
def test_restore_results_without_original_execution_backend(tmp_path, monkeypatch, default_store):
    from kkrunner import RunStore
    from kkrunner.backends.config import BackendConfig
    from kkrunner.runs.manager import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    path = local / "result.dat"
    source = remote / path.name
    source.write_text("historical result")
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=SshTarget("loopback"),
        backend=BackendConfig("removed-backend"),
        files=FileManifest(
            outputs=OutputFiles((FileEntry(str(path), str(source)),), stdout_index=0),
            mapping=FileMapping(str(local), str(remote)),
        ),
    ))
    record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE, return_code=0,
                                execution=record.execution.submitted("historical"))
    assert not record.execution.available
    reader = manager if default_store else RunManager()
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", lambda *args: pytest.fail("File retrieval must not reconstruct a backend"))
    restored = reader.retrieve_result_files(record)
    assert manager.store.get(record.id) == restored
    assert path.read_text() == "historical result"
    assert restored.files.outputs.stdout.availability_state == "available"


def test_collection_glob_excludes_input_and_cache_namespaces(tmp_path):

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    for name in ("input.dat", "cache.dat", "result.dat"):
        (remote / name).write_text(name)
    (remote / "protected").mkdir()
    (remote / "protected" / "inside.dat").write_text("input")
    client = execution_configuration(target=SshTarget("loopback"))
    def entry(name, **kwargs):
        return FileEntry(str(local / name), str(remote / name), **kwargs)
    run = RunRecord(
        id="20261013-protected-glob", state=RunState.FINISHED, file_state=RunFileState.DONE,
        created_at="2026-10-13T08:00:00+00:00",
        updated_at="2026-10-13T08:00:00+00:00",
        execution=ExecutionMetadata(client.target, WorkingDirectory(str(local), str(remote)), "job"),
        files=FileManifest(
            mapping=FileMapping(str(local), str(remote)),
            inputs=(entry("input.dat"), entry("protected", kind="tree")),
            outputs=OutputFiles((entry("**/*.dat", kind="pattern"),), caches=(entry("cache.dat"),)),
        ),
    )
    frozen = _freeze_historical_outputs(run)
    assert [entry.local_path for entry in ordinary_outputs(frozen.outputs) if entry.kind == "file"] == [
        str(local / "result.dat"),
    ]


@pytest.mark.parametrize("remote_content", ["original", "changed", "missing"])
@pytest.mark.parametrize("external_change", [False, True])
def test_historical_aliases_share_transfer_and_retry_without_replacing_existing_file(tmp_path, monkeypatch, remote_content, external_change):
    from kkrunner import RunStore, RunManager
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
    (remote / "second.dat").write_text("second result")
    manager = RunManager(RunStore(tmp_path / "runs"))
    files = FileManifest(outputs=OutputFiles((
        FileEntry(path, source, version=version),
        FileEntry(alias, source, version=version),
        FileEntry(actual / "second.dat", remote / "second.dat")),
    ), mapping=FileMapping(local, remote))
    record = manager.store.save(RunRecord.new(directory=local, remote_directory=remote, target=SshTarget("loopback"), files=files))
    record = save_snapshot(record, state=RunState.FAILED, file_state=RunFileState.DONE,
        execution=record.execution.submitted("historical"))
    original_stream, attempts = SshTarget.call_stream, []

    def download(target, operation, *args, **kwargs):
        if operation.resolve() is send_archive:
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
            assert "overwritten" in first.availability_message

    # Use captured history for explicit retry of external restoration, retaining
    # both recorded versions and never treating it as permission to download again.
    from dataclasses import replace
    selected = replace(restored.files.outputs,
        entries=tuple(replace(entry, version=version if entry.local_path in (str(path), str(alias)) else
            FileVersion.capture(actual / "second.dat")) for entry in restored.files.outputs.entries),
        materialized=True, captured_at="2026-12-01T00:00:00+00:00")
    captured = save_snapshot(restored, files=restored.files.with_outputs(selected))
    path.write_text("different" if external_change else "original")
    before = path.stat()
    monkeypatch.setattr(file_transport, "get_files", lambda *a, **k: pytest.fail("Existing result must not be downloaded"))
    retried = manager.retrieve_result_files(captured)
    assert path.stat().st_ino == before.st_ino
    assert path.read_text() == ("different" if external_change else "original")
    assert retried.files.outputs.versions_by_path() == captured.files.outputs.versions_by_path()
    expected = "available" if valid or not external_change else "failed"
    assert all(entry.availability_state == expected for entry in ordinary_outputs(retried.files.outputs)[:2])


def test_history_does_not_claim_file_created_during_retrieval(tmp_path, monkeypatch):
    from pathlib import Path
    from kkrunner import RunStore
    from kkrunner.runs import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    output = local / "result.dat"
    output.write_text("original")
    version = FileVersion.capture(output, require_digest=True)
    output.unlink()
    source = remote / output.name
    source.write_text("original")
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=SshTarget("loopback"),
        files=FileManifest(
            outputs=OutputFiles((FileEntry(str(output), str(source), version=version),), stdout_index=0, captured_at="2026-10-13T08:00:00+00:00", materialized=True),
            mapping=FileMapping(str(local), str(remote)),
        ),
    ))
    record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE, return_code=0,
                                execution=record.execution.submitted("historical"))

    def concurrent_writer(self, source, destination, **kwargs):
        Path(destination).write_text("another producer")
        return LoopbackFileTransfer.get_file(self, source, destination, **kwargs)

    monkeypatch.setattr(file_transport, "get_files", _batch_download(concurrent_writer))
    restored = manager.retrieve_result_files(record)
    assert output.read_text() == "another producer"
    assert restored.files.outputs.stdout.availability_state == "failed"
    assert "exist" in restored.files.outputs.stdout.availability_message.lower()
    assert tuple(restored.files.outputs.versions_by_path().values()) == (version,)


@pytest.mark.parametrize("state", [RunState.CANCELLED, RunState.FINISHED])
@pytest.mark.parametrize("subprocess_error", [False, True])
@pytest.mark.parametrize("operation", ["refresh", "collect"])
def test_ended_file_collection_persists_partial_manifest(tmp_path, monkeypatch, state, subprocess_error, operation):
    from kkrunner import RunStore
    from kkrunner.runs import RunManager
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    for name in ("stdout", "stderr"):
        (remote / name).write_text(name)

    monkeypatch.setattr(file_transport, "query_target_files", local_query_files)

    from subprocess import CalledProcessError
    error = (CalledProcessError(255, ["ssh", "download"]) if subprocess_error
             else OSError("stderr transfer failed"))

    def download(self, source, destination, **kwargs):
        if str(source) == str(remote / "stderr"):
            raise error
        return LoopbackFileTransfer.get_file(self, source, destination, **kwargs)

    monkeypatch.setattr(file_transport, "get_files", _batch_download(download))
    client = execution_configuration(target=SshTarget("loopback"))
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=client.target,
        backend=client.backend,
        files=FileManifest(
            outputs=named_outputs(stdout=FileEntry(local / "stdout", remote / "stdout", availability_state="pending"), stderr=FileEntry(local / "stderr", remote / "stderr", availability_state="pending")),
            mapping=FileMapping(local, remote),
        ),
    ))
    record = save_snapshot(record, state=RunState.RUNNING,
                                execution=record.execution.submitted("native-job"))
    status = ExecutionStatus(state)
    original_call = SshTarget.call
    queries = []

    def call(target, operation, *args, **kwargs):
        if operation.method == "status":
            queries.append(args[0])
            return [{"state": state.value}]
        return original_call(target, operation, *args, **kwargs)

    monkeypatch.setattr(SshTarget, "call", call)
    if operation == "collect":
        updated = manager.collect_files(record.update_native(status))
        assert not queries
    else:
        updated = manager.refresh((record,), retrieve_ended=True)[0]
        assert queries == [["native-job"]]
    saved = manager.store.get(record.id)
    assert saved == updated
    assert saved.state == state
    assert saved.file_state == RunFileState.FAILED
    assert (local / "stdout").read_text() == "stdout"
    assert not (local / "stderr").exists()
    assert saved.files.outputs.stdout.availability_state == "available"
    assert saved.files.outputs.stderr.availability_state == "failed"
    assert saved.files.outputs.stderr.availability_message == str(error)
    assert saved.files.outputs.captured_at is None
    # Both cancelled and successful jobs can retry diagnostic collection.
    (remote / "stdout").unlink()
    monkeypatch.setattr(file_transport, "get_files", _batch_download(LoopbackFileTransfer.get_file))
    finished = manager.collect_files(saved)
    assert finished.state == state
    assert finished.file_state == RunFileState.DONE
    assert finished.files.outputs.stderr.availability_state == "available"
    assert (local / "stderr").read_text() == "stderr"
    assert finished.files.outputs.stdout.availability_state == "available"
    assert (local / "stdout").read_text() == "stdout"
    assert {Path(_path).name for _path, v in finished.files.outputs.versions_by_path().items()} == {"stdout", "stderr"}


def test_client_collects_ended_files_without_original_backend(tmp_path, monkeypatch):
    from kkrunner.backends.config import BackendConfig
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    (remote / "stdout").write_text("result")
    monkeypatch.setattr(file_transport, "query_target_files", local_query_files)
    client = execution_configuration(target=SshTarget("loopback"))
    record = RunRecord.new(
        directory=local, remote_directory=remote, target=client.target,
        backend=BackendConfig("unavailable-test-backend"),
        files=FileManifest(
            outputs=OutputFiles((FileEntry(local / "stdout", remote / "stdout", availability_state="pending"),), stdout_index=0),
            mapping=FileMapping(local, remote),
        ),
    )
    # File collection needs neither a backend reference nor an installed backend.
    record = record.update_native(ExecutionStatus(RunState.RUNNING))
    record = record.update_files(file_state=RunFileState.WAITING)
    confirmed, error = finish_files(record.update_native(ExecutionStatus(RunState.CANCELLED)))
    files = confirmed.files
    assert error is None
    assert (local / "stdout").read_text() == "result"
    assert files.outputs.stdout.availability_state == "available"
    _path, _version = next(iter(files.outputs.versions_by_path().items()))
    assert _version.is_current(_path)


def test_ended_file_collection_reports_session_setup_failure(tmp_path, monkeypatch):
    from kkrunner.runs import RunManager
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    target = SshTarget("loopback")
    record = RunRecord.new(store=None,
        directory=local, target=target,
        remote_directory=remote,
        files=FileManifest(
            outputs=OutputFiles((FileEntry(local / "stdout", remote / "stdout", availability_state="pending"),), stdout_index=0),
        ),
    )

    def unexpected(*args, **kwargs):
        pytest.fail("An incomplete committed mapping must not contact the target")

    monkeypatch.setattr(SshTarget, "call", unexpected)
    monkeypatch.setattr(SshTarget, "call_stream", unexpected)
    monkeypatch.setattr(SshTarget, "call_async", unexpected)
    monkeypatch.setattr(file_transport, "query_target_files", unexpected)
    record = record.update_native(ExecutionStatus(RunState.RUNNING))
    record = record.update_files(file_state=RunFileState.WAITING)
    confirmed, error = finish_files(
        record.update_native(ExecutionStatus(RunState.CANCELLED)),
    )
    files = confirmed.files
    assert isinstance(error, ValueError)
    assert "file mapping" in str(error)
    assert files.outputs.stdout.availability_state == "failed"
    assert files.outputs.stdout.availability_message == str(error)
    assert not (local / "stdout").exists()


def test_ended_collection_retry_rechecks_failed_pattern_members(tmp_path, monkeypatch):
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    target = SshTarget("loopback")
    client = execution_configuration(target=target)
    pattern = local / "*.dat"
    record = RunRecord.new(
        directory=local, remote_directory=remote, target=target,
        files=FileManifest(
            outputs=OutputFiles((
                FileEntry(local / "missing.dat", remote / "missing.dat", optional=True, availability_state="failed"),
            ), materialized=True),
            mapping=FileMapping(local, remote),
        ),
    )
    monkeypatch.setattr(file_transport, "query_target_files", local_query_files)
    from dataclasses import replace
    record = replace(record, files=record.files.with_outputs(record.files.outputs.publish_results(retry_failed=True)))
    confirmed, error = finish_files(replace(record.update_native(ExecutionStatus(RunState.FINISHED)), file_state=RunFileState.COLLECTING))
    files = confirmed.files
    assert error is None
    assert len(ordinary_outputs(files.outputs)) == 1
    assert ordinary_outputs(files.outputs)[0].availability_state == "skipped"
    assert files.outputs.captured_at is not None


def test_finalization_preserves_captured_manifest_and_files(tmp_path, monkeypatch):
    from kkrunner import RunStore
    from kkrunner.runs import RunManager
    from kkrunner.execution import ExecutionStatus
    from kkrunner.files.availability import capture_result_files

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    output = local / "result.dat"
    output.write_text("original result")
    (remote / output.name).write_text("another run's result")
    (remote / "new.dat").write_text("another run's new output")
    pattern = local / "*.dat"
    files = capture_result_files(FileManifest(
        outputs=named_outputs((
            FileEntry(output, remote / output.name,
                      availability_state="available"),
        ), stdout=FileEntry(local / "stdout", remote / "stdout",
                         availability_state="skipped")),
        mapping=FileMapping(local, remote),
    ), require_outputs=False)
    # Historical availability can fail after a successful provenance capture.
    files = files.with_outputs(files.outputs.publish_results({str(local / "stdout"): {"availability": ("failed", "original failure")}}))
    target = SshTarget("loopback")
    client = execution_configuration(target=target)
    store = RunStore(tmp_path / "runs")
    record = RunRecord.new(
        directory=local, remote_directory=remote, target=target, files=files,
    )
    from dataclasses import replace
    record = store.save(replace(record, state=RunState.CANCELLED, file_state=RunFileState.COLLECTING))

    def unexpected_io(*args, **kwargs):
        pytest.fail("Captured results must not query or transfer remote files")

    monkeypatch.setattr(file_transport, "query_target_files", lambda *args, **kwargs: pytest.fail("No file query needed"))
    monkeypatch.setattr(file_transport, "get_files", unexpected_io)

    session = attached_file_fixture(target, record.files)
    with pytest.raises(RuntimeError, match="requires uncaptured output"):
        collect_fixture(session)
    assert session.files == files
    from kkrunner.client import file_session as file_session_module
    monkeypatch.setattr(file_session_module, "collect_results", lambda *args, **kwargs: pytest.fail("No collection needed"))
    confirmed, error = finish_files(record)
    finalized = confirmed.files
    assert confirmed.file_state is RunFileState.FAILED
    assert isinstance(error, OSError)
    assert str(error) == "original failure"
    assert store.get(record.id) == confirmed

    assert finalized == files
    assert output.read_text() == "original result"
    assert not (local / "new.dat").exists()
    _path, _version = next(iter(files.outputs.versions_by_path().items()))
    assert _version.is_current(_path)
    assert finalized.outputs.stdout.availability_state == "failed"
    assert finalized.outputs.stdout.availability_message == "original failure"

@pytest.mark.parametrize("policy", ["missing", "always"])
def test_ended_collection_retry_keeps_published_cache(tmp_path, monkeypatch, policy):
    from dataclasses import replace
    from kkrunner.runs import RunManager
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    for name in ("first.cache", "second.cache"):
        (remote / name).write_text(name)
    target = SshTarget("loopback")
    client = execution_configuration(target=target)
    record = RunRecord.new(store=None,
        directory=local, remote_directory=remote, target=target,
        files=FileManifest(
            outputs=OutputFiles(caches=tuple(FileEntry(local / name, remote / name, availability_state="pending")
                         for name in ("first.cache", "second.cache"))),
            mapping=FileMapping(local, remote), output_sync=policy,
        ),
    )
    monkeypatch.setattr(file_transport, "query_target_files", local_query_files)
    calls = []
    fail_second = True

    def download(self, source, destination, **kwargs):
        calls.append(str(source))
        if fail_second and str(source) == str(remote / "second.cache"):
            raise OSError("second cache transfer failed")
        return LoopbackFileTransfer.get_file(self, source, destination, **kwargs)

    monkeypatch.setattr(file_transport, "get_files", _batch_download(download))
    status = ExecutionStatus(RunState.FINISHED)
    confirmed, error = finish_files(record.update_native(status))
    partial = confirmed.files
    assert isinstance(error, OSError)
    assert partial.outputs.caches[0].availability_state == "available"
    assert partial.outputs.caches[1].availability_state == "failed"

    fail_second = False
    confirmed, error = finish_files(replace(record.update_native(status), file_state=RunFileState.COLLECTING, files=partial.with_outputs(partial.outputs.publish_results(retry_failed=True))))
    completed = confirmed.files
    assert error is None
    assert all(cache.availability_state == "available" for cache in completed.outputs.caches)
    assert calls == [str(remote / name) for name in ("first.cache", "second.cache", "second.cache")]
    assert (local / "first.cache").read_text() == "first.cache"
    assert (local / "second.cache").read_text() == "second.cache"


@pytest.mark.parametrize("kind", ["output", "cache"])
@pytest.mark.parametrize("remove_source", [False, True])
@pytest.mark.parametrize("rewrite", [False, True])
def test_ended_collection_retry_keeps_published_pattern_members(
    tmp_path, monkeypatch, kind, remove_source, rewrite,
):
    from dataclasses import replace
    from kkrunner.runs import RunManager
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    for name in ("first-1.dat", "second-1.dat"):
        (remote / name).write_text(name)
    target = SshTarget("loopback")
    client = execution_configuration(target=target)
    # Collection batches by role, not by declaration. Overlap exercises both
    # multiple declarations and multiple members of the same declaration.
    patterns = ("*-1.dat", "second-*.dat")
    declarations = tuple(FileEntry(local / pattern, remote / pattern, kind="pattern", availability_state="pending")
                         for pattern in patterns)
    files = FileManifest(
        outputs=OutputFiles(declarations if kind == "output" else (), caches=declarations if kind == "cache" else ()),
        mapping=FileMapping(local, remote), output_sync="always",
    )
    record = RunRecord.new(store=None,
        directory=local, remote_directory=remote, target=target, files=files,
    )
    monkeypatch.setattr(file_transport, "query_target_files", local_query_files)
    calls = []
    fail_second = True

    def download(self, pairs, source_directory, destination_directory, *, results=None, digest=True,
                 overwrite=True, expected_digests=None, best_effort=False):
        assert overwrite and not best_effort and not expected_digests
        received = {} if results is None else results
        for source, destination in pairs:
            calls.append(str(source))
            if fail_second and str(source) == str(remote / "second-1.dat"):
                raise OSError("second pattern transfer failed")
            received[str(destination)] = LoopbackFileTransfer.get_file(self, source, destination, digest=digest)
        return received

    monkeypatch.setattr(file_transport, "get_files", download)
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    confirmed, error = finish_files(record.update_native(status))
    partial = confirmed.files
    assert isinstance(error, OSError)
    assert (local / "first-1.dat").read_text() == "first-1.dat"
    assert not (local / "second-1.dat").exists()
    first, = (entry for _, entries in partial.outputs.result_groups() for entry in entries if entry.local_path == str(local / "first-1.dat"))
    second, = (entry for _, entries in partial.outputs.result_groups() for entry in entries if entry.local_path == str(local / "second-1.dat"))
    assert first.availability_state == "available"
    assert (first.version is not None) == (kind == "output")
    assert second.availability_state == "failed"
    assert second.version is None
    if kind == "output":
        assert tuple(partial.outputs.versions_by_path().values()) == (first.version,)
    if remove_source:
        (remote / "first-1.dat").unlink()
    if rewrite:
        (local / "first-1.dat").write_text("another producer")
    (remote / "second-new.dat").write_text("unrelated later file")

    def exact_queries_only(self, sources, *, root=None, digest=False):
        assert root is None, "A retry may not expand remote patterns"
        return local_query_files(self, sources, digest=digest)

    monkeypatch.setattr(file_transport, "query_target_files", exact_queries_only)
    fail_second = False
    confirmed, error = finish_files(replace(record.update_native(status), file_state=RunFileState.COLLECTING, files=partial.with_outputs(partial.outputs.publish_results(retry_failed=True))))
    completed = confirmed.files
    if rewrite and kind == "output":
        assert isinstance(error, OSError)
        assert "Published output changed before capture" in str(error)
        assert completed.outputs.captured_at is None
        first = completed.outputs.versions_by_path()[str(local / "first-1.dat")]
        assert first.digest == tuple(partial.outputs.versions_by_path().values())[0].digest
        assert not first.is_current(local / "first-1.dat")
        # A second retry must still reject the changed bytes.
        confirmed, error = finish_files(
            replace(record.update_native(status), file_state=RunFileState.COLLECTING, files=completed.with_outputs(completed.outputs.publish_results(retry_failed=True))),
        )
        assert isinstance(error, OSError)
        assert confirmed.files.outputs.captured_at is None
        return
    assert error is None
    assert {entry.availability_state for _, entries in completed.outputs.result_groups() for entry in entries} == {"available"}
    assert calls == [str(remote / name) for name in ("first-1.dat", "second-1.dat", "second-1.dat")]
    assert (local / "first-1.dat").read_text() == ("another producer" if rewrite else "first-1.dat")
    assert (local / "second-1.dat").read_text() == "second-1.dat"
    assert not (local / "second-new.dat").exists()
    if kind == "output":
        assert {Path(_path).name for _path, version in completed.outputs.versions_by_path().items()} == {"first-1.dat", "second-1.dat"}


def test_published_directory_does_not_satisfy_required_file_pattern(tmp_path, monkeypatch):
    from kkrunner.runs import RunManager
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    (local / "tree.dat").mkdir()
    target = SshTarget("loopback")
    record = RunRecord.new(store=None,
        directory=local, remote_directory=remote, target=target,
        files=FileManifest(
            outputs=OutputFiles((
                FileEntry(local / "tree.dat", remote / "tree.dat", kind="directory",
                          availability_state="available"),
                FileEntry(local / "*.dat", remote / "*.dat", kind="pattern", availability_state="pending"),
            )),
            mapping=FileMapping(local, remote),
        ),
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
    from dataclasses import replace
    from kkrunner.runs import RunManager
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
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
                    cache_baselines=tuple((entry.remote_path, (1, 2)) for entry in initial)),
            mapping=FileMapping(local, remote),
        ),
    )
    from kkrunner.files.queries import discover_members
    queries = []
    original = SshTarget.call

    def discover(self, operation, *args, **kwargs):
        if operation.resolve() is discover_members:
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
    assert not any(entry.kind in ("pattern", "tree") for entry in files.outputs.collected())
    assert not any(entry.kind in ("pattern", "tree") for entry in files.outputs.caches)

    (remote / "bad-new.dat").write_text("new")
    failed = replace(record.update_native(status), **fields)
    with pytest.raises(ValueError, match="discovery failed"):
        RunManager()._reopen_download_owned(failed)
    assert failed.files == files
    assert len(queries) == 2
    assert not tuple(local.iterdir())


def test_manager_persists_complete_pattern_plan_before_first_download(tmp_path, monkeypatch):
    from kkrunner import RunStore
    from kkrunner.runs import RunManager
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    for name in ("stdout", "first.dat", "second.dat"):
        (remote / name).write_text(name)
    target = SshTarget("loopback")
    client = execution_configuration(target=target)
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=target,
        backend=client.backend,
        files=FileManifest(
            outputs=named_outputs((
                FileEntry(local / "first*.dat", remote / "first*.dat", kind="pattern", availability_state="pending"),
                FileEntry(local / "second*.dat", remote / "second*.dat", kind="pattern", availability_state="pending"),
                FileEntry(local / "empty*.dat", remote / "empty*.dat", kind="pattern", optional=True, availability_state="pending"),
            ), stdout=FileEntry(local / "stdout", remote / "stdout", availability_state="pending")),
            mapping=FileMapping(local, remote),
        ),
    ))
    record = save_snapshot(record, state=RunState.RUNNING,
                                execution=record.execution.submitted("native-job"))
    original_call = SshTarget.call

    def call(target, operation, *args, **kwargs):
        if operation.method == "status":
            assert args[0] == ["native-job"]
            return [{"state": "finished"}]
        return original_call(target, operation, *args, **kwargs)

    monkeypatch.setattr(SshTarget, "call", call)
    monkeypatch.setattr(file_transport, "query_target_files", local_query_files)

    def fail_first(self, source, destination, **kwargs):
        saved = manager.store.get(record.id)
        assert saved.file_state == RunFileState.COLLECTING
        assert {entry.local_path for entry in ordinary_outputs(saved.files.outputs) if entry.kind == "file"} == {
            str(local / "first.dat"), str(local / "second.dat"),
        }
        raise OSError("connection lost")

    monkeypatch.setattr(file_transport, "get_files", _batch_download(fail_first))
    pending = manager.refresh((record,), retrieve_ended=True)[0]
    assert pending.state == RunState.FINISHED
    assert pending.file_state == RunFileState.FAILED
    assert not tuple(local.iterdir())
    (remote / "empty-new.dat").write_text("unrelated file")

    def exact_queries_only(self, sources, *, root=None, digest=False):
        assert root is None, "A persisted plan is not rediscovered"
        return local_query_files(self, sources, digest=digest)

    def download(self, pairs, source_directory, destination_directory, *, results=None, digest=True,
                 overwrite=True, expected_digests=None, best_effort=False):
        assert overwrite and not best_effort and not expected_digests
        received = {} if results is None else results
        for source, destination in pairs:
            received[str(destination)] = LoopbackFileTransfer.get_file(self, source, destination, digest=digest)
        return received

    monkeypatch.setattr(file_transport, "query_target_files", exact_queries_only)
    monkeypatch.setattr(file_transport, "get_files", download)
    finished = manager.collect_files(pending)
    assert finished.state == RunState.FINISHED
    assert {Path(_path).name for _path, version in finished.files.outputs.versions_by_path().items()} == {
        "stdout", "first.dat", "second.dat",
    }
    assert not (local / "empty-new.dat").exists()


def test_frozen_plan_survives_stale_status_and_local_capture(tmp_path):
    from dataclasses import replace
    from kkrunner import RunStore
    from kkrunner.runs import RunManager
    from kkrunner.execution import ExecutionStatus
    from kkrunner.files.availability import capture_result_files

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    pattern = local / "*.dat"
    declared = FileManifest(
        outputs=OutputFiles((FileEntry(pattern, remote / "*.dat", kind="pattern", availability_state="pending"),)),
        mapping=FileMapping(local, remote),
    )
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=SshTarget("loopback"),
        files=declared,
    ))
    record = save_snapshot(record, state=RunState.RUNNING,
                                execution=record.execution.submitted("native-job"))
    concrete = local / "original.dat"
    frozen = replace(declared, outputs=OutputFiles((
        FileEntry(concrete, remote / concrete.name, "pending"),
    )).freeze())
    stale = record
    record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.COLLECTING, files=frozen)

    observed = stale.update_native(ExecutionStatus(RunState.RUNNING))
    assert observed.files == frozen

    # Neither a new local match nor an unconfirmed concrete copy can become
    # historical evidence merely because it exists during capture.
    concrete.write_text("unconfirmed copy")
    (local / "later.dat").write_text("unrelated")
    from kkrunner.files.availability import snapshot_result_files
    captured = snapshot_result_files(observed.files)
    assert ordinary_outputs(captured.outputs) == ordinary_outputs(frozen.outputs)
    assert captured.outputs.captured_at is not None
    assert tuple(captured.outputs.versions_by_path().values()) == ()


def test_never_sync_compares_only_existing_local_pattern_members(tmp_path, monkeypatch):
    from kkrunner.runs import RunManager
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    for name in ("present.dat", "absent.dat"):
        (remote / name).write_text(name)
    (local / "present.dat").write_text("present.dat")
    target = SshTarget("loopback")
    record = RunRecord.new(store=None,
        directory=local, remote_directory=remote, target=target,
        files=FileManifest(
            outputs=OutputFiles((FileEntry(local / "*.dat", remote / "*.dat", kind="pattern", availability_state="pending"),)),
            mapping=FileMapping(local, remote), output_sync="never",
        ),
    )

    digests = []
    def query(self, sources, *, root=None, digest=False):
        if digest:
            digests.extend(sources)
        return local_query_files(self, sources, root=root, digest=digest)

    def unexpected_transfer(*args, **kwargs):
        pytest.fail("NEVER must not transfer output")

    monkeypatch.setattr(file_transport, "query_target_files", query)
    monkeypatch.setattr(file_transport, "get_files", unexpected_transfer)

    confirmed, error = finish_files(
        record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)),
    )

    files = confirmed.files
    assert error is None
    assert digests == [str(remote / "present.dat")]
    assert {Path(_path).name for _path, version in files.outputs.versions_by_path().items()} == {"present.dat"}
    assert {entry.local_path: entry.availability_state for _, entries in files.outputs.result_groups() for entry in entries} == {
        str(local / "present.dat"): "available",
        str(local / "absent.dat"): "skipped",
    }
    assert not (local / "absent.dat").exists()


@pytest.mark.parametrize("role, captured, identity", [
    ("input", True, True), ("output", True, True), ("output", True, False),
    ("output", False, True), ("stdin", False, True), ("stdout", False, True),
    ("stderr", False, True), ("merged", False, True),
])
def test_historical_restore_treats_concrete_names_literally_for_every_role(tmp_path, role, captured, identity):
    from kkrunner import RunStore, RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    path = local / "result[1].dat"
    path.write_text("original")
    version = FileVersion.capture(path, require_digest=True)
    path.unlink()
    (local / "result1.dat").write_text("keep local")
    (remote / "result1.dat").write_text("unrelated remote")
    (remote / path.name).write_text("original")
    entry = FileEntry(path, remote / path.name, version=version if captured else None)
    files = FileManifest(
        inputs_materialized=captured and role == "input",
        inputs=(entry,) if role in ("input", "stdin") else (),
        stdin_path=path if role == "stdin" else None,
        outputs=named_outputs((entry,) if role == "output" else (),
            stdout=entry if role in ("stdout", "merged") else None,
            stderr=entry if role in ("stderr", "merged") else None,
            captured_at="2026-10-13T08:00:00+00:00" if captured else None, materialized=captured),
        mapping=FileMapping(local, remote))
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(directory=local, remote_directory=remote, target=SshTarget("loopback"), files=files))
    record = save_snapshot(record, state=RunState.FAILED, file_state=RunFileState.DONE,
        execution=record.execution.submitted("historical") if identity else record.execution)
    restored = manager.retrieve_result_files(record)
    assert path.read_text() == "original"
    assert (local / "result1.dat").read_text() == "keep local"
    assert restored.files.inputs == files.inputs
    assert restored.files.outputs.versions_by_path() == files.outputs.versions_by_path()
    if role in ("input", "stdin"):
        assert restored == record
    else:
        assert all(entry.availability_state == "available" for entry in restored.files.outputs.entries)
        if role == "merged":
            assert restored.files.outputs.stdout == restored.files.outputs.stderr


@pytest.mark.parametrize("operation", ["mapping", "download"])
def test_historical_file_error_is_recorded_for_affected_files(tmp_path, monkeypatch, operation):
    from subprocess import CalledProcessError
    from kkrunner import RunManager, RunStore

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    for name in ("first", "second"):
        (remote / name).write_text(name)
    target = SshTarget("loopback")
    manager = RunManager(RunStore(tmp_path / "history"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=target,
        files=FileManifest(
            outputs=OutputFiles(tuple(FileEntry(local / name, remote / name) for name in ("first", "second"))),
            mapping=FileMapping(local, remote),
        ),
    ))
    record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE,
                                execution=record.execution.submitted("historical"))
    error = CalledProcessError(255, ["ssh", "transfer"])
    if operation == "mapping":
        error = PermissionError("Cannot validate recorded local root")

        def validate(self):
            raise error

        monkeypatch.setattr(FileMapping, "validate", validate)
        monkeypatch.setattr(file_transport, "get_files",
                            lambda *args, **kwargs: pytest.fail("Invalid mapping must prevent transfer"))
    else:
        from kkrunner.files.transfer import send_archive
        original = SshTarget.call_stream

        def download(self, operation, *args, **kwargs):
            result = original(self, operation, *args, **kwargs)
            if operation.resolve() is send_archive:
                # The receiver has staged all members, but the RPC failed.
                raise error
            return result
        monkeypatch.setattr(SshTarget, "call_stream", download)
    restored = manager.retrieve_result_files(record)
    assert not (local / "first").exists()
    assert ordinary_outputs(restored.files.outputs)[0].availability_state == "failed"
    assert ordinary_outputs(restored.files.outputs)[0].availability_message == str(error)
    assert not (local / "second").exists()
    assert ordinary_outputs(restored.files.outputs)[1].availability_state == "failed"
    assert ordinary_outputs(restored.files.outputs)[1].availability_message == str(error)
    assert not list(local.glob(".*.tmp"))
    assert manager.store.get(record.id) == restored


@pytest.mark.parametrize("remote_content", ("original", "changed"))
@pytest.mark.parametrize("overlap", ["none", "outputs", "input"])
def test_historical_retrieval_uses_final_canonical_version(tmp_path, remote_content, overlap):
    from kkrunner import RunStore
    from kkrunner.runs import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    (local / "sub").mkdir(parents=True)
    remote.mkdir()
    path = local / "result.dat"
    path.write_text("original")
    before = FileVersion.capture(local / "sub" / ".." / path.name, require_digest=True)
    source = remote / "captured-result.dat"
    initial = FileEntry(path, source, version=before)
    inputs, outputs = (), (initial,)
    if overlap != "none":
        path.write_text("changed")
        after = FileVersion.capture(path, require_digest=True)
        final = FileEntry(path, source, version=after)
        if overlap == "input":
            (remote / path.name).write_text("original")
            inputs = (FileEntry(path, remote / path.name, version=before),)
            outputs = (final,)
        else:
            outputs += (final,)
    path.unlink()
    source.write_text(remote_content)
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=SshTarget("loopback"),
        files=FileManifest(
            inputs=inputs, inputs_materialized=overlap == "input",
            outputs=OutputFiles(outputs, captured_at="2026-10-13T08:00:00+00:00", materialized=True),
            mapping=FileMapping(local, remote),
        ),
    ))
    record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE,
                           execution=record.execution.submitted("historical"))
    restored = manager.retrieve_result_files(record)
    valid = remote_content == ("original" if overlap == "none" else "changed")
    if valid:
        assert path.read_text() == remote_content
    else:
        assert not path.exists()
    assert restored.files.inputs == record.files.inputs
    if overlap == "input":
        assert restored.files.outputs.entries[0].availability_state == ("available" if valid else "failed")


@pytest.mark.parametrize("exists", [False, True])
@pytest.mark.parametrize("membership", ["captured", "declared", "declared_with_input"])
def test_historical_paths_observed_once_across_input_and_output_entries(tmp_path, monkeypatch, exists, membership):
    import os
    from kkrunner.runs.files import _historical_files

    path = tmp_path / "stdout[1].log"
    path.write_text("before")
    before = FileVersion.capture(path)
    path.write_text("after")
    after = FileVersion.capture(path)
    if not exists:
        path.unlink()
    captured = membership == "captured"
    inputs = (FileEntry(path, version=before),) if membership != "declared" else ()
    outputs = (OutputFiles((FileEntry(path, version=after),), captured_at="2026-10-13T08:00:00+00:00", materialized=True)
               if captured else named_outputs((FileEntry(path, optional=True),),
                                            stdout=FileEntry(path, "/remote/stdout"), stderr=FileEntry(path, "/remote/stderr")))
    files = FileManifest(inputs=inputs, inputs_materialized=True, outputs=outputs)
    original = os.stat
    calls = []

    def observe(value, *args, **kwargs):
        calls.append(value)
        return original(value, *args, **kwargs)

    monkeypatch.setattr(os, "stat", observe)
    missing, versions, _, existing, directories = _historical_files(files)
    assert not existing and not directories
    assert tuple(missing) == (() if exists else (str(path),))
    assert calls == [str(path)]
    if captured:
        assert versions[str(path)] == after


@pytest.mark.parametrize("history", ["captured", "uncaptured", "failed_discovery"])
@pytest.mark.parametrize("changed_input", [False, True])
def test_history_restores_only_recorded_members_without_discovery(tmp_path, monkeypatch, history, changed_input):
    from pathlib import Path
    from kkrunner import RunStore
    from kkrunner.runs import FailurePhase, RunManager
    from kkrunner.files.queries import discover_members
    from kkrunner.support import durability

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    captured = history == "captured"
    include_outputs = history != "failed_discovery"

    def recorded(name, source=None):
        path = local / name
        path.write_text(name)
        version = FileVersion.capture(path, require_digest=True)
        path.unlink()
        (remote / (source or name)).write_text(name)
        return FileEntry(path, remote / (source or name), version=version)

    source = recorded("file[1].dat", "renamed.dat")
    cache, ignored, result = (recorded(name) for name in ("cache", "ignored", "result"))
    if changed_input:
        (remote / "renamed.dat").write_text("changed")
    unused, pending, present = (FileEntry(local / name, remote / name) for name in ("unused", "pending", "present"))
    for name in ("unused", "pending", "present", "later.dat", "file1.dat"):
        (remote / name).write_text(name)
    (local / "present").write_text("keep local")
    tree = local / "implicit" / "tree[1]"
    empty, skipped, occupied = tree / "empty", tree / "skipped", local / "occupied"
    occupied.write_text("external")
    directories = tuple(FileEntry(path, remote / path.relative_to(local), kind="directory", availability_state=state)
                        for path, state in ((tree, "available"), (empty, "available"),
                                            (skipped, "skipped"), (occupied, "available")))
    entries = (result, pending, present, FileEntry(ignored.local_path, ignored.remote_path, collect=False), *directories)
    if not captured:
        entries += (FileEntry(source.local_path, remote / "*.dat", kind="pattern"),)
    files = FileManifest(inputs_materialized=True, inputs=(source, cache, ignored, unused),
        outputs=OutputFiles(entries, caches=(FileEntry(cache.local_path, cache.remote_path),), materialized=captured,
                            captured_at="2026-12-01T00:00:00+00:00" if captured else None),
        mapping=FileMapping(local, remote))
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(directory=local, remote_directory=remote, target=SshTarget("loopback"), files=files))
    record = save_snapshot(record, state=RunState.FINISHED, return_code=0,
        file_state=RunFileState.DONE if include_outputs else RunFileState.FAILED,
        file_failure_phase=None if include_outputs else FailurePhase.DISCOVERY,
        file_message=None if include_outputs else "discovery failed",
        execution=record.execution.submitted("historical"))

    original_call, real_sync = SshTarget.call, durability.fsync_directory

    def call(target, operation, *args, **kwargs):
        assert operation.resolve() is not discover_members
        return original_call(target, operation, *args, **kwargs)

    def sync(path):
        assert not Path(path).is_relative_to(local)
        return real_sync(path)

    monkeypatch.setattr(SshTarget, "call", call)
    monkeypatch.setattr(file_transport, "query_target_files", lambda *a, **k: pytest.fail("Restore must not query or rediscover files"))
    monkeypatch.setattr(durability, "fsync_directory", sync)
    restored = manager.retrieve_result_files(record)
    expected = {"cache", "ignored", "present", "occupied"}
    if not changed_input:
        expected.add("file[1].dat")
    if include_outputs:
        expected.add("result")
        if not captured:
            expected.add("pending")
    assert {path.name for path in local.iterdir() if path.is_file()} == expected
    for name in expected:
        assert (local / name).read_text() == {"present": "keep local", "occupied": "external"}.get(name, name)
    assert tree.is_dir() == empty.is_dir() == captured
    assert not skipped.exists()
    assert restored.files.inputs == files.inputs
    outputs = {entry.local_path: entry for entry in restored.files.outputs.entries if entry.kind == "file"}
    assert outputs[ignored.local_path].availability_state is None
    assert outputs[present.local_path] == present
    assert outputs[result.local_path].availability_state == ("available" if include_outputs else None)
    assert outputs[pending.local_path].availability_state == ("available" if include_outputs and not captured else None)
    assert restored.files.outputs.caches[0].availability_state == "available"
    assert manager.store.get(record.id) == restored


def test_frozen_concrete_results_survive_reload(tmp_path, monkeypatch):
    from dataclasses import replace
    from kkrunner import RunStore
    from kkrunner.runs import RunManager
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    for name in ("result.dat", "result-1.dat", "other.dat"):
        (remote / name).write_text(name)
    target = SshTarget("loopback")
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=target,
        files=FileManifest(
            outputs=OutputFiles(tuple(FileEntry(local / name, remote / name, availability_state="pending",
                                    kind="pattern" if "*" in name else "file")
                          for name in ("result.dat", "*.dat", "result*.dat"))),
            mapping=FileMapping(local, remote), output_sync="always",
        ),
    ))
    session = attached_file_fixture(target, record.files)
    frozen = discover_fixture(session, ExecutionStatus(RunState.FINISHED, return_code=0))
    expected = {str(local / name) for name in ("other.dat", "result-1.dat", "result.dat")}
    assert {entry.local_path for entry in ordinary_outputs(frozen.outputs) if not entry.is_pattern()} == expected
    record = manager.store.update(record, lambda current: replace(current, files=frozen, state=RunState.FINISHED, file_state=RunFileState.COLLECTING))
    record = manager.store.get(record.id)
    assert record.files == frozen
    (remote / "result-later.dat").write_text("not in frozen plan")
    calls = []

    def exact_queries(self, sources, *, root=None, digest=False):
        assert root is None
        return local_query_files(self, sources, digest=digest)

    def download(self, source, destination, **kwargs):
        calls.append(str(source))
        return LoopbackFileTransfer.get_file(self, source, destination, **kwargs)

    def download_batch(self, pairs, source_directory, destination_directory, *, results=None, digest=True,
                 overwrite=True, expected_digests=None, best_effort=False):
        assert overwrite and not best_effort and not expected_digests
        received = {} if results is None else results
        for source, destination in pairs:
            received[str(destination)] = download(self, source, destination, digest=digest)
        return received

    monkeypatch.setattr(file_transport, "query_target_files", exact_queries)
    monkeypatch.setattr(file_transport, "get_files", download_batch)
    confirmed, error = finish_files(
        record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)),
    )
    assert error is None
    assert sorted(calls) == sorted(str(remote / name) for name in
        ("result.dat", "result-1.dat", "other.dat"))
    assert not (local / "result-later.dat").exists()
    assert {entry.availability_state for _, entries in confirmed.files.outputs.result_groups() for entry in entries} == {"available"}


def test_history_does_not_expand_unfrozen_input_or_output_patterns(tmp_path, monkeypatch):
    from kkrunner import RunStore
    from kkrunner.runs import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    (remote / "input-one.dat").write_text("input")
    (remote / "result-one.dat").write_text("result")
    files = FileManifest(
        inputs=(FileEntry(local / "input-*.dat", remote / "input-*.dat", kind="pattern"),),
        outputs=OutputFiles((FileEntry(local / "result-*.dat", remote / "result-*.dat", kind="pattern"),)),
        mapping=FileMapping(local, remote),
    )
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,directory=local, remote_directory=remote,
                                                    target=SshTarget("loopback"), files=files))
    record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE,
                           execution=record.execution.submitted("historical"))

    def unexpected(*args, **kwargs):
        pytest.fail("Historical restore must not inspect unresolved patterns")

    monkeypatch.setattr(SshTarget, "call", unexpected)
    monkeypatch.setattr(SshTarget, "call_stream", unexpected)
    monkeypatch.setattr(file_transport, "query_target_files", unexpected)
    assert manager.retrieve_result_files(record) == record
    assert not list(local.iterdir())


def test_history_transfer_rechecks_source_confinement_after_resolution(tmp_path, monkeypatch):
    from kkrunner import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    source, destination = remote / "result.dat", local / "result.dat"
    source.write_text("original")
    outside = tmp_path / "outside.dat"
    outside.write_text("unrelated")
    target = SshTarget("loopback")
    record = RunRecord.new(store=None,
        directory=local, remote_directory=remote, target=target,
        files=FileManifest(outputs=OutputFiles((FileEntry(destination, source),), stdout_index=0),
                           mapping=FileMapping(local, remote)),
    )
    monkeypatch.setattr(file_transport, "query_target_files", local_query_files)
    monkeypatch.setattr(file_transport, "get_files", _batch_download(LoopbackFileTransfer.get_file))
    transfers, errors = plan_result_downloads(record.files.mapping, {destination: str(remote / destination.name)})
    assert not errors
    remote_path, _, _ = transfers[str(destination)]
    root = record.files.mapping.remote_root
    source.unlink()
    source.symlink_to(outside)
    with pytest.raises(ValueError):
        _download_resolved(target, destination, remote_path, source_directory=root)
    assert not destination.exists()
    assert outside.read_text() == "unrelated"


@pytest.mark.parametrize("published", [False, True])
@pytest.mark.parametrize("optional", [False, True])
def test_frozen_file_disappearance_is_a_concrete_decision(tmp_path, published, optional):
    from dataclasses import replace

    from kkrunner.execution import ExecutionStatus
    from .test_remote import _OperationLoopbackTransport

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    pattern = local / "result-*.dat"
    first, second = local / "result-1.dat", local / "result-2.dat"
    for path in (first, second):
        (remote / path.name).write_text(path.name)
    files = FileManifest(
        outputs=OutputFiles((FileEntry(pattern, remote / pattern.name, kind="pattern", optional=optional,
                           availability_state="pending"),)),
        mapping=FileMapping(local, remote), output_sync="always",
    )
    session = file_fixture(_OperationLoopbackTransport(), files)
    frozen = discover_fixture(session, ExecutionStatus(RunState.FINISHED, return_code=0))
    assert len(ordinary_outputs(frozen.outputs)) == 2
    assert all(entry.availability_state == "pending" for entry in ordinary_outputs(frozen.outputs))
    assert all(entry.optional == optional for entry in ordinary_outputs(frozen.outputs))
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


@pytest.mark.parametrize("skipped_name", ["optional.dat", "optional[1].dat"])
def test_collection_retry_does_not_reopen_skipped_results(tmp_path, monkeypatch, skipped_name):
    from dataclasses import replace
    from kkrunner.execution import ExecutionStatus
    from kkrunner.runs import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    skipped, pending = skipped_name, "required.dat"
    (remote / pending).write_text("result")
    target = SshTarget("loopback")
    record = RunRecord.new(store=None,
        directory=local, remote_directory=remote, target=target,
        files=FileManifest(
            outputs=OutputFiles((
                FileEntry(local / skipped, remote / skipped, optional=True,
                          availability_state="pending"),
                FileEntry(local / pending, remote / pending, availability_state="pending"),
            )),
            mapping=FileMapping(local, remote), output_sync="always",
        ),
    )
    attempts = []
    fail = True

    def download(self, source, destination, **kwargs):
        attempts.append(str(source))
        if fail:
            raise OSError("transfer failed")
        return LoopbackFileTransfer.get_file(self, source, destination, **kwargs)

    monkeypatch.setattr(file_transport, "get_files", _batch_download(download))
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    confirmed, error = finish_files(record.update_native(status))
    partial = confirmed.files
    assert isinstance(error, OSError)
    assert [entry.availability_state for entry in ordinary_outputs(partial.outputs)] == ["skipped", "failed"]
    (remote / skipped).write_text("later file")
    fail = False
    confirmed, error = finish_files(
        replace(record.update_native(status), file_state=RunFileState.COLLECTING, files=partial.with_outputs(partial.outputs.publish_results(retry_failed=True))),
    )
    assert error is None
    assert attempts == [str(remote / pending)] * 2
    assert [entry.availability_state for entry in confirmed.files.outputs.entries] == ["skipped", "available"]
    assert not (local / skipped).exists()


def test_remote_partial_collection_publishes_entry_progress_without_projections(tmp_path, monkeypatch):
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    (remote / "out").write_text("result")
    target = SshTarget("loopback")
    out = FileEntry(local / "out", remote / "out", availability_state="pending")
    missing = FileEntry(local / "err", remote / "err", availability_state="pending")
    files = FileManifest( outputs=named_outputs((out,), caches=(out,), stdout=out, stderr=missing, materialized=True), mapping=FileMapping(local, remote), output_sync="always")
    record = RunRecord.new(directory=local, remote_directory=remote, target=target, files=files)
    record = record.update_native(ExecutionStatus(RunState.RUNNING))
    record = record.update_files(file_state=RunFileState.WAITING)
    record = record.update_native(ExecutionStatus(RunState.CANCELLED))
    record = record.update_files(file_state=RunFileState.COLLECTING)

    def download(self, pairs, source_directory, destination_directory, *, results=None, digest=True,
                 overwrite=True, expected_digests=None, best_effort=False):
        assert overwrite and not best_effort and not expected_digests
        for source, destination in pairs:
            if str(source) == str(remote / "err"):
                raise OSError("second transfer failed")
            results[str(destination)] = LoopbackFileTransfer.get_file(
                self, source, destination, digest=digest,
            )

    monkeypatch.setattr(file_transport, "get_files", download)
    # A missing optional diagnostic is normally skipped before transfer.
    # Supply the remote file so failure is injected after the first receipt.
    (remote / "err").write_text("diagnostic")
    confirmed, error = finish_files(record)
    assert isinstance(error, OSError)
    assert str(error) == "second transfer failed"
    partial = confirmed.files
    assert partial.outputs.stdout.availability_state == "available"
    assert partial.outputs.stdout.version is ordinary_outputs(partial.outputs)[0].version
    assert partial.outputs.stdout.version.is_current(partial.outputs.stdout.local_path)
    assert partial.outputs.stderr.availability_state == "failed"
    assert partial.outputs.stderr.version is None
    assert partial.outputs.caches[0].version is None


def test_remote_collection_does_not_publish_uncollected_declaration_by_literal_name(tmp_path, monkeypatch):
    from dataclasses import replace
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    path = "out[1]"
    (remote / path).write_text("literal output")
    target = SshTarget("loopback")
    stream = FileEntry(local / path, remote / path, availability_state="pending")
    # This declaration has no target-side location and cannot participate in
    # remote collection. Its spelling is also a literal stdout pathname.
    declaration = FileEntry(local / path, kind="pattern", collect=False)
    record = RunRecord.new(
        directory=local, remote_directory=remote, target=target,
        files=FileManifest( outputs=OutputFiles((stream,), stdout_index=0, caches=(declaration,), materialized=True),
                           mapping=FileMapping(local, remote), output_sync="always"),
    )
    record = replace(record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)),
                     file_state=RunFileState.COLLECTING)
    confirmed, error = finish_files(record)
    assert error is None
    files = confirmed.files
    assert files.outputs.stdout.availability_state == "available"
    assert files.outputs.stdout.version.is_current(files.outputs.stdout.local_path)
    assert files.outputs.caches == (declaration,)
    assert (local / path).read_text() == "literal output"


@pytest.mark.parametrize("transport_fails", [False, True])
def test_collection_rejects_changed_receipt_without_losing_other_publications(tmp_path, monkeypatch, transport_fails):
    from dataclasses import replace
    from kkrunner.execution import ExecutionStatus
    from kkrunner.files.versions import FileVersionCaptureError

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    first, second = local / "first", local / "second"
    first.write_text("original result")
    original = FileVersion.capture(first, require_digest=True)
    first.unlink()
    (remote / first.name).write_text("different result")
    (remote / second.name).write_text("independent result")
    target = SshTarget("loopback")
    record = RunRecord.new(
        directory=local, remote_directory=remote, target=target,
        files=FileManifest(
            outputs=named_outputs(stdout=FileEntry(first, remote / first.name, version=original, availability_state="available"), stderr=FileEntry(second, remote / second.name, availability_state="pending"), materialized=True),
            mapping=FileMapping(local, remote), output_sync="always",
        ),
    )
    record = replace(record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)),
                     file_state=RunFileState.COLLECTING)
    failure = OSError("transport failed after publication")

    def download(target, pairs, source_directory, destination_directory, *, results, digest=True, overwrite=True, expected_digests=None, best_effort=False):
        assert overwrite and not best_effort
        assert expected_digests == {str(first): original.digest}
        # Deliberately violate the publication condition in this double to
        # test the defensive receipt boundary independently.
        assert [str(source) for source, _ in pairs] == [str(remote / first.name), str(remote / second.name)]
        for source, destination in pairs:
            results[str(destination)] = LoopbackFileTransfer.get_file(
                target, source, destination, digest=True,
            )
        if transport_fails:
            raise failure
        return results

    monkeypatch.setattr(file_transport, "get_files", download)
    confirmed, error = finish_files(record)
    if transport_fails:
        assert error is failure
    else:
        assert isinstance(error, FileVersionCaptureError)
    files = confirmed.files
    assert confirmed.file_state is RunFileState.FAILED
    assert files.outputs.captured_at is None
    assert files.outputs.stdout.availability_state == "failed"
    assert "Published output changed before capture" in files.outputs.stdout.availability_message
    assert files.outputs.stdout.version is original
    assert files.outputs.stderr.availability_state == "available"
    assert files.outputs.stderr.version.is_current(files.outputs.stderr.local_path)
    assert second.read_text() == "independent result"


@pytest.mark.parametrize("changed", [False, True])
def test_collection_checks_previous_digest_before_recreating_missing_output(tmp_path, changed):
    from dataclasses import replace
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    path = local / "out"
    path.write_text("original result")
    original = FileVersion.capture(path, require_digest=True)
    path.unlink()
    (remote / path.name).write_text("different result" if changed else "original result")
    record = RunRecord.new(
        directory=local, remote_directory=remote, target=SshTarget("loopback"),
        files=FileManifest(
            outputs=OutputFiles((FileEntry(path, remote / path.name, version=original, availability_state="available"),), stdout_index=0, materialized=True),
            mapping=FileMapping(local, remote), output_sync="always",
        ),
    )
    record = replace(record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)),
                     file_state=RunFileState.COLLECTING)
    assert not record.requires_file_digests
    confirmed, error = finish_files(record)
    files = confirmed.files
    if changed:
        assert isinstance(error, OSError)
        assert "overwritten" in str(error)
        assert not path.exists()
        assert files.outputs.stdout.availability_state == "failed"
        assert files.outputs.stdout.version is original
        assert files.outputs.captured_at is None
    else:
        assert error is None
        assert path.read_text() == "original result"
        assert files.outputs.stdout.version.digest == original.digest
        assert files.outputs.stdout.version.is_current(files.outputs.stdout.local_path)
        assert files.outputs.captured_at is not None


def test_interrupted_history_publication_commits_completed_members(tmp_path, monkeypatch):
    from kkrunner import RunStore
    from kkrunner.files import transfer
    from kkrunner.runs import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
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
            outputs=OutputFiles(tuple(entries), captured_at="2026-10-13T08:00:00+00:00", materialized=True),
        ),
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

    from kkrunner import RunStore
    from kkrunner.runs.manager import RunManager
    from kkrunner.support.client_loop import run_on_client_loop_sync

    manager = RunManager(RunStore(tmp_path / "runs"))
    work, remote = tmp_path / "work", tmp_path / "remote"
    work.mkdir()
    remote.mkdir()
    path, source = work / "result.out", remote / "result.out"
    path.write_text("historical")
    version = FileVersion.capture(path, require_digest=True)
    path.unlink()
    source.write_text("historical")
    client = execution_configuration(target=SshTarget("loopback"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=work, remote_directory=remote, target=client.target, backend=client.backend,
        files=FileManifest(
            mapping=FileMapping(str(work), str(remote)),
            outputs=OutputFiles((FileEntry(str(path), str(source), version=version),), stdout_index=0, captured_at="2026-10-13T08:00:00+00:00", materialized=True),
        ),
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, return_code=0,
        execution=record.execution.submitted("historical"), file_state=RunFileState.DONE,
    )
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

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    first, second = local / "first", local / "second"
    target = SshTarget("loopback")
    record = RunRecord.new(
        directory=local, remote_directory=remote, target=target,
        files=FileManifest(
            outputs=OutputFiles((
                FileEntry(first, remote / first.name),
                FileEntry(second, tmp_path / "outside" / second.name),
            )),
            mapping=FileMapping(local, remote),
        ),
    )
    from dataclasses import replace
    record = replace(record, state=RunState.FINISHED, file_state=RunFileState.DONE,
                     execution=record.execution.submitted("historical"))

    def unexpected(*args, **kwargs):
        pytest.fail("All paths must be validated before reservation or transfer")

    monkeypatch.setattr(file_transport, "get_files", unexpected)
    with pytest.raises(ValueError, match="outside source root"):
        retrieve_result_files(record, reserve=unexpected)
    assert not first.exists() and not second.exists()


def test_excluded_output_evidence_still_protects_historical_input(tmp_path):
    from kkrunner.runs.files import _historical_files

    path = tmp_path / "in-place"
    path.write_text("before")
    before = FileVersion.capture(path)
    path.write_text("final")
    final = FileVersion.capture(path)
    path.unlink()
    files = FileManifest(
        inputs_materialized=True, inputs=(FileEntry(path, "/remote/input", version=before),),
        outputs=OutputFiles((FileEntry(path, "/remote/output", version=final),),
                            captured_at="2026-11-30T12:00:00+00:00", materialized=True),
    )
    missing, versions, result_paths, existing, directories = _historical_files(files, include_outputs=False)
    assert not existing and not directories
    assert missing == {str(path): "/remote/input"}
    assert versions == {str(path): final}
    assert result_paths == {str(path)}


def test_captured_history_selects_final_source_without_reordering_inputs(tmp_path):
    from kkrunner.runs.files import _historical_files

    first, shared, last = (tmp_path / name for name in ("z-input", "b-shared", "a-output"))
    shared.write_text("before")
    before = FileVersion.capture(shared, require_digest=True)
    shared.write_text("final result")
    final = FileVersion.capture(shared, require_digest=True)
    shared.unlink()
    files = FileManifest(
        inputs_materialized=True, inputs=(
            FileEntry(first, "/remote/input", version=FileVersion.capture(first)),
            FileEntry(shared, "/remote/original", version=before),
        ),
        outputs=named_outputs((
            FileEntry(shared, "/remote/final", version=final),
            FileEntry(last, "/remote/other", version=FileVersion.capture(last)),
            FileEntry(shared, "/remote/unpublished"),
        ), stdout=FileEntry(shared, "/remote/stream", version=before),
            captured_at="2026-11-30T12:00:00+00:00", materialized=True),
    )
    missing, versions, result_paths, existing, directories = _historical_files(files)
    assert not existing and not directories
    assert list(missing.items()) == [
        (str(first), "/remote/input"),
        (str(shared), "/remote/final"),
        (str(last), "/remote/other"),
    ]
    assert versions[str(shared)] == final
    assert result_paths == {str(shared), str(last)}


def test_historical_copy_does_not_require_result_durability(tmp_path, monkeypatch):
    from pathlib import Path
    from kkrunner import RunStore
    from kkrunner.runs import RunManager
    from kkrunner.support import durability

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    path = local / "result"
    path.write_text("original")
    version = FileVersion.capture(path, require_digest=True)
    path.unlink()
    (remote / path.name).write_text("original")
    files = FileManifest(
        outputs=OutputFiles((FileEntry(path, remote / path.name, version=version,
                                       availability_state="available"),),
                            captured_at="2026-12-01T00:00:00+00:00", materialized=True),
        mapping=FileMapping(local, remote),
    )
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=SshTarget("loopback"), files=files,
    ))
    record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE,
                           execution=record.execution.submitted("historical"))
    original = durability.fsync_directory

    def sync(directory):
        assert not Path(directory).is_relative_to(local)
        return original(directory)

    monkeypatch.setattr(durability, "fsync_directory", sync)

    def no_file_sync(*args):
        pytest.fail("Historical copies do not cross a result durability barrier")

    monkeypatch.setattr(durability, "sync_file_data", no_file_sync)

    def interrupt(candidate, updater):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(manager.store, "update", interrupt)
        with pytest.raises(KeyboardInterrupt):
            manager.retrieve_result_files(record)
    assert manager.store.get(record.id).files.outputs == files.outputs
    assert path.read_text() == "original"
    with monkeypatch.context() as patch:
        def unexpected(*args, **kwargs):
            pytest.fail("An existing result must not be downloaded again")
        patch.setattr(file_transport, "get_files", unexpected)
        assert manager.retrieve_result_files(record).files.outputs == files.outputs
    path.unlink()  # A non-durable restored copy may be lost after a crash.
    restored = manager.retrieve_result_files(manager.store.get(record.id))
    assert path.read_text() == "original"
    assert restored.files.outputs == files.outputs
