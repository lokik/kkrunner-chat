from tests._helpers import execution_configuration

from kkrunner.files import InputFiles, OutputFiles
from ._helpers import attached_file_fixture, collect_fixture, discover_fixture, file_fixture
from ._helpers import use_test_native

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from ._helpers import save_snapshot

from kkrunner import RunFileState
from kkrunner import RunState
from kkrunner.files import FileEntry, FileManifest, FileState, FileVersion
from kkrunner.files.manifest import FileMapping
from kkrunner.targets import SshTarget, LocalTarget
from kkrunner.runs.processing import collect_result_files
from kkrunner.client.file_access import download_result_files, plan_result_downloads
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

    original = SshTarget.call_async

    async def call(self, operation, *args, **kwargs):
        if operation.resolve() in (discover_members, archive_compressions):
            return await LocalTarget().call_async(operation, *args, **kwargs)
        return await original(self, operation, *args, **kwargs)

    monkeypatch.setattr(SshTarget, "call_async", call)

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


def _download_discovered(run, paths):
    mapping = run.files.mapping
    transfers, errors = plan_result_downloads(mapping, paths, {})
    assert not errors
    publications = {}

    def mark(path, state, message=None, *, version=None):
        publications[path] = state

    download_result_files(
        run.execution.target, transfers, source_directory=mapping.remote_root,
        destination_directory=mapping.local_root, overwrite=False, best_effort=True, mark=mark,
    )
    assert publications.keys() == paths.keys()
    return publications


def test_remote_executor_fetches_only_requested_historical_files(tmp_path):
    local_root = tmp_path / "local"
    remote_root = tmp_path / "remote"
    local_directory = local_root / "calculation"
    remote_directory = remote_root / "calculation"
    local_directory.mkdir(parents=True)
    remote_directory.mkdir(parents=True)
    remote_input = remote_directory / "run.inp"
    remote_potential = remote_directory / "start.pot"
    remote_output = remote_directory / "run.out"
    remote_first = remote_directory / "result-1.dat"
    remote_second = remote_directory / "result-2.dat"
    remote_later = remote_directory / "result-later.dat"
    remote_input.write_text("input")
    remote_potential.write_text("potential")
    remote_output.write_text("output")
    remote_first.write_text("one")
    remote_second.write_text("two")
    remote_later.write_text("not part of the historical snapshot")
    local_first = local_directory / "result-1.dat"
    local_first.write_text("keep-local")
    target = SshTarget("loopback")
    run = RunRecord(
        id="20261013-historical",
        state=RunState.FINISHED, file_state=RunFileState.DONE,
        created_at="2026-10-13T08:00:00+00:00",
        updated_at="2026-10-13T08:00:00+00:00",
        execution=ExecutionMetadata(
            target,
            WorkingDirectory(str(local_directory), str(remote_directory)),
            "opaque-historical-handle",
        ),
        files=FileManifest(mapping=FileMapping(str(local_root), str(remote_root))),
        metadata={"example": {"task": "DOS".upper()}},
        processing_required=True,
    )
    local_input = local_directory / "run.inp"
    local_potential = local_directory / "start.pot"
    local_output = local_directory / "run.out"
    local_second = local_directory / "result-2.dat"
    local_later = local_directory / "result-later.dat"
    assert target.supports_file_transfer
    paths = dict.fromkeys((local_input, local_first, local_potential, local_output, local_second))
    assert _download_discovered(run, paths) == {
        path: "failed" if path == local_first else "available" for path in paths
    }
    assert local_input.read_text() == "input"
    assert local_potential.read_text() == "potential"
    assert local_output.read_text() == "output"
    assert local_first.read_text() == "keep-local"
    assert local_second.read_text() == "two"
    assert not local_later.exists()
    assert local_output.stat().st_mtime_ns == remote_output.stat().st_mtime_ns
    assert local_second.stat().st_mtime_ns == remote_second.stat().st_mtime_ns


def test_remote_fetch_treats_requested_names_as_literal(tmp_path):
    import os

    downloaded = []
    native_get = LoopbackFileTransfer.get_file

    def unexpected_query(*args, **kwargs):
        pytest.fail("Historical transfer must not query remote files first")

    def observed_get(self, source, destination, **kwargs):
        downloaded.append(os.fspath(source))
        return native_get(self, source, destination, **kwargs)

    from unittest.mock import patch
    local_root = tmp_path / "local"
    remote_root = tmp_path / "remote"
    (local_root / "calc").mkdir(parents=True)
    remote_dir = remote_root / "calc"
    remote_dir.mkdir(parents=True)
    (remote_dir / "exact.dat").write_text("exact")
    (remote_dir / "part-a.dat").write_text("a")
    (remote_dir / "part-b.dat").write_text("b")
    (remote_dir / "part-*.dat").write_text("literal")
    (remote_dir / ".hidden.dat").write_text("hidden")
    existing = local_root / "calc" / "part-a.dat"
    existing.write_text("keep")
    target = SshTarget("loopback")
    run = RunRecord(
        id="20261013-wildcard-fetch",
        state=RunState.FINISHED, file_state=RunFileState.DONE,
        created_at="2026-10-13T08:00:00+00:00",
        updated_at="2026-10-13T08:00:00+00:00",
        execution=ExecutionMetadata(
            target,
            WorkingDirectory(str(local_root / "calc"), str(remote_dir)),
            "opaque-handle",
        ),
        files=FileManifest(mapping=FileMapping(str(local_root), str(remote_root))),
        metadata={"example": {"task": "DOS".upper()}},
        processing_required=True,
    )
    with patch.object(file_transport, "query_target_files", unexpected_query), patch.object(file_transport, "get_files", _batch_download(observed_get)):
        paths = dict.fromkeys((local_root / "calc" / "exact.dat", local_root / "calc" / "part-*.dat"))
        assert _download_discovered(run, paths) == dict.fromkeys(paths, "available")
    assert downloaded == [str(remote_dir / "exact.dat"), str(remote_dir / "part-*.dat")]
    assert (local_root / "calc" / "exact.dat").read_text() == "exact"
    assert existing.read_text() == "keep"
    assert (local_root / "calc" / "part-*.dat").read_text() == "literal"
    assert not (local_root / "calc" / "part-b.dat").exists()
    assert not (local_root / "calc" / ".hidden.dat").exists()


@pytest.mark.parametrize("wildcard", (False, True))
@pytest.mark.parametrize("explicit_remote", (False, True))
def test_fetch_rejects_local_symlink_escape(tmp_path, wildcard, explicit_remote):
    local_root = tmp_path / "local"
    remote_root = tmp_path / "remote"
    outside = tmp_path / "outside"
    local_root.mkdir()
    remote_root.mkdir()
    outside.mkdir()
    (local_root / "alias").symlink_to(outside, target_is_directory=True)
    remote_dir = remote_root / "alias"
    remote_dir.mkdir()
    (remote_dir / "result.dat").write_text("remote result")
    existing = outside / "result.dat"
    existing.write_text("preserved")
    name = "*.dat" if wildcard else "result.dat"
    local_path = local_root / "alias" / name
    remote_path = remote_dir / name
    target = SshTarget("loopback")
    run = RunRecord(
        id="20261013-escaped-result",
        state=RunState.FINISHED, file_state=RunFileState.DONE,
        created_at="2026-10-13T08:00:00+00:00",
        updated_at="2026-10-13T08:00:00+00:00",
        execution=ExecutionMetadata(
            target, WorkingDirectory(str(local_root), str(remote_root)), "backend-id"
        ),
        files=FileManifest(
            outputs=OutputFiles((FileEntry(str(local_path), str(remote_path) if explicit_remote else None),)),
            mapping=FileMapping(str(local_root), str(remote_root)),
        ),
        metadata={"example": {"task": "DOS".upper()}},
        processing_required=True,
    )
    with pytest.raises(ValueError, match="outside mapped root"):
        plan_result_downloads(run.files.mapping, {local_path: str(remote_path) if explicit_remote else None}, {})
    assert existing.read_text() == "preserved"
    assert sorted(path.name for path in outside.iterdir()) == ["result.dat"]


@pytest.mark.parametrize("transfer_error", [False, True])
def test_missing_historical_auxiliary_does_not_block_other_file_retrieval(tmp_path, monkeypatch, transfer_error):
    """A vanished optional DOS must not stop restoration of the main SCF output."""
    from dataclasses import replace
    from kkrunner import RunStore
    from kkrunner.runs.manager import RunManager

    main = tmp_path / "run.out"
    auxiliary = tmp_path / "run_SCFSTART.dos"
    main.write_bytes(b"main output")
    auxiliary.write_bytes(b"auxiliary output")
    versions = tuple(FileVersion.capture(path, require_digest=True) for path in (auxiliary, main))
    main.unlink()
    auxiliary.unlink()

    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / main.name).write_bytes(b"main output")
    if transfer_error:
        (remote / auxiliary.name).write_bytes(b"auxiliary output")
    manifest = FileManifest(
        outputs=OutputFiles((FileEntry(str(auxiliary), str(remote / auxiliary.name), optional=True, version=versions[0]),),
                            captured_at="2026-10-13T08:00:00+00:00", stdout=FileEntry(str(main), str(remote / main.name), version=versions[1]), materialized=True),
        mapping=FileMapping(str(tmp_path), str(remote)),
    )
    record = RunRecord(
        id="20261013-missing-auxiliary", state=RunState.FINISHED, file_state=RunFileState.DONE,
        created_at="2026-10-13T08:00:00+00:00",
        updated_at="2026-10-13T08:00:00+00:00",
        execution=ExecutionMetadata(
            SshTarget("loopback"),
            WorkingDirectory(str(tmp_path), str(remote)),
            "backend-id",
        ),
        files=manifest,
    )

    store = RunStore(tmp_path / "runs")
    record = store.save(record)
    manager = RunManager(store)
    use_test_native(monkeypatch, execution_configuration(target=SshTarget("loopback")))
    from threading import get_ident
    caller = get_ident()
    transfers = []

    def unexpected_query(*args, **kwargs):
        pytest.fail("Historical restoration must not query remote files")

    import os
    from kkrunner.files.transfer import send_archive
    original_stream = SshTarget.call_stream
    original_open = os.open

    def open_source(path, *args, **kwargs):
        if transfer_error and os.fsdecode(path) == str(remote / auxiliary.name):
            raise PermissionError("cannot retrieve auxiliary")
        return original_open(path, *args, **kwargs)

    def download(self, operation, *args, **kwargs):
        if operation.resolve() is send_archive:
            transfers.append(get_ident())
            assert len(kwargs["files"]) == 2
        return original_stream(self, operation, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_source)
    monkeypatch.setattr(SshTarget, "call_stream", download)
    monkeypatch.setattr(file_transport, "query_target_files", unexpected_query)
    update = store.update
    writes = []

    def observe(candidate, updater):
        if candidate.id == record.id:
            writes.append(candidate.id)
        return update(candidate, updater)

    monkeypatch.setattr(store, "update", observe)
    restored = manager.retrieve_result_files(record)
    assert writes == [record.id]
    assert main.read_bytes() == b"main output"
    assert not auxiliary.exists()
    assert restored.files.outputs.stdout.availability_state == "available"
    assert restored.files.outputs.entries[0].availability_state == "failed"
    assert ("cannot retrieve auxiliary" if transfer_error else "not retrieved") in restored.files.outputs.entries[0].availability_message
    assert transfers == [caller]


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
    use_test_native(monkeypatch, client)
    record = manager.store.save(manager.new_record(
        directory=work, remote_directory=remote,
        target=client.target, backend=client.backend,
        files=FileManifest(
            mapping=FileMapping(str(work), str(remote)),
            outputs=OutputFiles(captured_at="2026-10-13T08:00:00+00:00", stdout=FileEntry(str(path), str(source), version=version), materialized=True),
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
                inputs=InputFiles((entry,) if concurrent == "remote_reader" else ()),
                mapping=FileMapping(str(unrelated.parent), str(remote)), input_sync="never",
            )
            proposed = other.new_record(directory=unrelated.parent, remote_directory=remote,
                                        target=client.target, files=files)
            if concurrent == "remote_writer":
                with pytest.raises(DuplicateSubmissionError):
                    other.reserve(proposed)
                return
            return other.reserve(proposed)
        if concurrent == "directory":
            proposed = other.new_record(directory=work, files=FileManifest(
                inputs=InputFiles((FileEntry(str(work), kind="directory"),)),
            ))
            with pytest.raises(DuplicateSubmissionError):
                other.reserve(proposed)
            return
        target = work / "unrelated.out" if concurrent in ("unrelated", "mismatch") else path
        proposed = other.new_record(directory=work, files=FileManifest(outputs=OutputFiles(stdout=FileEntry(str(target)))))
        if concurrent == "active":
            with pytest.raises(DuplicateSubmissionError):
                other.reserve(proposed)
            return
        return other.reserve(proposed)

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
            proposed = independent.new_record(directory=work, files=FileManifest(
                outputs=OutputFiles(stdout=FileEntry(str(path))),
            ))
            (reservation,) = independent.conflicts(proposed)
            assert manager.conflicts(proposed) == (reservation,)
            assert other.conflicts(proposed) == (reservation,)
            with pytest.raises(DuplicateSubmissionError):
                independent.reserve(proposed)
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
    use_test_native(monkeypatch, client)
    record = manager.store.save(manager.new_record(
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
    use_test_native(monkeypatch, client)
    record = manager.store.save(manager.new_record(
        directory=work, remote_directory=remote, target=client.target, backend=client.backend,
        files=FileManifest(outputs=OutputFiles(stdout=FileEntry(str(path), str(remote / path.name))),
                           mapping=FileMapping(str(work), str(remote))),
    ))
    record = save_snapshot(
        record,
        state=RunState.FAILED,
        execution=record.execution.submitted("historical"),
        file_state=RunFileState.DONE,
    )
    reader = manager.new_record(directory=work, files=FileManifest(
        inputs=InputFiles((FileEntry(str(work), kind="directory"),)),
    ))

    with manager.store.observation_lock(reader):
        active = manager.reserve(reader, preprocessing=True)
        with pytest.raises(DuplicateSubmissionError):
            manager.retrieve_result_files(record)
        assert not tuple(work.iterdir())
        assert manager.store.get(record.id) == record
    save_snapshot(active, state=RunState.FAILED, file_state=RunFileState.DONE)
    # Even abandoned preprocessing is not implicitly recovered by a download.
    abandoned = manager.reserve(manager.new_record(directory=work, files=reader.files), preprocessing=True)
    with pytest.raises(DuplicateSubmissionError):
        manager.retrieve_result_files(record)
    assert manager.store.get(abandoned.id) == abandoned
    assert not path.exists()
    assert manager.refresh((abandoned,))[0].file_state == RunFileState.FAILED
    proposed = manager.new_record(directory=work, files=reader.files)

    def download(self, source, destination, **kwargs):
        assert {r.id for r in manager.store.runs()} == {record.id, reader.id, abandoned.id}
        with pytest.raises(DuplicateSubmissionError):
            manager.reserve(proposed)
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
    use_test_native(monkeypatch, client)
    record = manager.store.save(manager.new_record(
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
    proposed = manager.new_record(directory=local, files=FileManifest(
        outputs=OutputFiles(stdout=FileEntry(str(path))),
    ))
    with manager.store.observation_lock(proposed):
        active = manager.reserve(proposed, preprocessing=True)
        with pytest.raises(DuplicateSubmissionError):
            manager.retrieve_result_files(record)
        assert not path.exists()
    save_snapshot(active, state=RunState.FAILED, file_state=RunFileState.DONE)
    manager.retrieve_result_files(record)
    assert path.read_text() == "historical"
    assert not (local / "changed" / "result.dat").exists()


@pytest.mark.parametrize("existing", ["dangling_link", "file"])
def test_historical_retrieval_never_replaces_existing_destination(tmp_path, existing):
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    (remote / "result.dat").write_text("historical")
    destination = local / "result.dat"
    if existing == "dangling_link":
        destination.symlink_to(local / "missing")
    else:
        destination.write_text("current")
    client = execution_configuration(target=SshTarget("loopback"))
    from kkrunner import RunStore
    from kkrunner.runs.manager import RunManager
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.new_record(
        directory=local, remote_directory=remote, target=client.target,
        backend=client.backend, files=FileManifest(
            outputs=OutputFiles((FileEntry(str(destination), str(remote / destination.name)),)),
            mapping=FileMapping(str(local), str(remote)),
        ),
    )
    target = client.target
    transfers, errors = plan_result_downloads(record.files.mapping, {destination: str(remote / destination.name)}, {})
    assert not errors
    source, _, _ = transfers[str(destination)]
    source_directory = record.files.mapping.remote_root
    with pytest.raises(FileExistsError):
        _download_resolved(target, destination, source, source_directory=source_directory)
    if existing == "dangling_link":
        assert destination.is_symlink()
        assert not (local / "missing").exists()
    else:
        assert destination.read_text() == "current"


@pytest.mark.parametrize("local_directory_exists", [False, True])
def test_uncaptured_history_only_restores_regular_file_declarations(
    tmp_path, monkeypatch, local_directory_exists,
):
    from kkrunner import RunStore
    from kkrunner.runs.manager import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    for name in ("input-tree", "output-tree"):
        (remote / name).mkdir()
        if local_directory_exists:
            (local / name).mkdir()
    # A directory matching a file wildcard is not a restored result.
    (local / "part-directory.dat").mkdir()
    (remote / "part-result.dat").write_text("result")
    (remote / "exact.out").write_text("exact")
    client = execution_configuration(target=SshTarget("loopback"))
    manager = RunManager(RunStore(tmp_path / "runs"))
    use_test_native(monkeypatch, client)
    record = manager.store.save(manager.new_record(
        directory=local, remote_directory=remote, target=client.target,
        backend=client.backend,
        files=FileManifest(
            inputs=InputFiles((FileEntry(str(local / "input-tree"), str(remote / "input-tree"),
                              kind="directory"),)),
            outputs=OutputFiles((
                FileEntry(str(local / "output-tree"), str(remote / "output-tree"),
                          kind="directory", availability_state="pending"),
                FileEntry(str(local / "part-*.dat"), str(remote / "part-*.dat"), kind="pattern"),
                FileEntry(str(local / "exact.out"), str(remote / "exact.out")),
            )),
            mapping=FileMapping(str(local), str(remote)),
        ),
    ))
    record = save_snapshot(
        record,
        state=RunState.FAILED,
        execution=record.execution.submitted("historical"),
        file_state=RunFileState.DONE,
    )
    downloaded = []

    def unexpected_query(*args, **kwargs):
        pytest.fail("Historical restoration must not query remote files")

    def download(self, source, destination, **kwargs):
        downloaded.append(str(source))
        return LoopbackFileTransfer.get_file(self, source, destination, **kwargs)

    monkeypatch.setattr(file_transport, "query_target_files", unexpected_query)
    monkeypatch.setattr(file_transport, "get_files", _batch_download(download))
    restored = manager.retrieve_result_files(record)
    assert downloaded == [str(remote / "exact.out")]
    assert (local / "exact.out").read_text() == "exact"
    assert not (local / "part-result.dat").exists()
    assert restored.files.outputs.entries[0] == record.files.outputs.entries[0]
    assert restored.files.inputs == record.files.inputs
    assert (local / "output-tree").exists() == local_directory_exists


@pytest.mark.parametrize("remote_content", ["original", "different"])
def test_restore_does_not_read_existing_result_contents(tmp_path, monkeypatch, remote_content):
    from dataclasses import replace
    from kkrunner import RunStore
    from kkrunner.files import queries
    from kkrunner.runs.manager import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    existing, missing = local / "existing.dat", local / "missing.dat"
    existing.write_text("existing")
    missing.write_text("original")
    captured = (
        replace(FileVersion.capture(existing, require_digest=True), fingerprint=None),
        FileVersion.capture(missing, require_digest=True),
    )
    missing.unlink()
    (remote / missing.name).write_text(remote_content)
    client = execution_configuration(target=SshTarget("loopback"))
    manager = RunManager(RunStore(tmp_path / "runs"))
    use_test_native(monkeypatch, client)
    record = manager.store.save(manager.new_record(
        directory=local, remote_directory=remote, target=client.target,
        backend=client.backend,
        files=FileManifest(
            outputs=OutputFiles(tuple(FileEntry(str(v.path), str(remote / v.path.name), version=v)
                                      for v in captured),
                                captured_at="2026-10-13T08:00:00+00:00", materialized=True),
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

    open_file = queries.open_regular_file

    def observe(path, **kwargs):
        from pathlib import Path
        assert Path(path) != existing, "Recovery must not hash an existing result"
        return open_file(path, **kwargs)

    monkeypatch.setattr(queries, "open_regular_file", observe)
    restored = manager.retrieve_result_files(record)
    assert existing.read_text() == "existing"
    assert restored.files.outputs.entries[0] == record.files.outputs.entries[0]
    if remote_content == "original":
        assert missing.read_text() == "original"
        assert restored.files.outputs.entries[1].availability_state == "available"
    else:
        assert not missing.exists()
        assert restored.files.outputs.entries[1].availability_state == "failed"
        assert "overwritten" in restored.files.outputs.entries[1].availability_message


def test_exact_history_fetch_verifies_before_publication(tmp_path):
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    destination = local / "result.dat"
    (remote / destination.name).write_text("result")
    target = SshTarget("loopback")
    run = RunRecord(
        id="20261013-verified-fetch", state=RunState.FINISHED, file_state=RunFileState.DONE,
        created_at="2026-10-13T08:00:00+00:00",
        updated_at="2026-10-13T08:00:00+00:00",
        execution=ExecutionMetadata(target, WorkingDirectory(str(local), str(remote)), "job"),
        files=FileManifest(mapping=FileMapping(str(local), str(remote))),
    )

    from kkrunner.files.versions import file_digest

    transfers, errors = plan_result_downloads(run.files.mapping, {destination: None}, {})
    assert not errors
    source, _, _ = transfers[str(destination)]
    source_directory = run.files.mapping.remote_root
    with pytest.raises(OSError, match="overwritten"):
        _download_resolved(target, destination, source, source_directory=source_directory, expected_digest="wrong-digest")
    assert not destination.exists()
    _download_resolved(target,
        destination, source, source_directory=source_directory, expected_digest=file_digest(remote / destination.name),
    )
    assert destination.read_text() == "result"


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
    use_test_native(monkeypatch, client)
    pattern = str(local / "*.dat")
    run = manager.store.save(manager.new_record(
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
    use_test_native(monkeypatch, client)
    record = manager.store.save(manager.new_record(
        directory=local, remote_directory=remote, target=client.target,
        backend=client.backend,
        files=FileManifest(
            inputs=(InputFiles((FileEntry(str(source), str(remote / source.name), version=version),), materialized=True)
                    if captured else InputFiles((FileEntry(str(source), str(remote / source.name)),))),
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
        assert version.state() is FileState.CURRENT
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
    use_test_native(monkeypatch, client)
    record = manager.store.save(manager.new_record(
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
            assert updated.files.outputs.entries[0].availability_state == "available"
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
    record = manager.store.save(manager.new_record(
        directory=local, remote_directory=remote, target=SshTarget("loopback"),
        backend=BackendConfig("removed-backend"),
        files=FileManifest(
            outputs=OutputFiles(stdout=FileEntry(str(path), str(source))),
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
            inputs=InputFiles((entry("input.dat"), entry("protected", kind="tree"))),
            outputs=OutputFiles((entry("**/*.dat", kind="pattern"),), caches=(entry("cache.dat"),)),
        ),
    )
    frozen = _freeze_historical_outputs(run)
    assert [entry.local_path for entry in frozen.outputs.entries if entry.kind == "file"] == [
        str(local / "result.dat"),
    ]


@pytest.mark.parametrize("changed", [False, True])
def test_restore_captured_inputs_without_captured_outputs(tmp_path, changed):
    from kkrunner import RunStore
    from kkrunner.runs import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    original = local / "input-one.dat"
    original.write_text("original")
    version = FileVersion.capture(original, require_digest=True)
    original.unlink()
    (local / "input-two.dat").write_text("another local input")
    (remote / original.name).write_text("changed" if changed else "original")
    (remote / "input-later.dat").write_text("not used by this run")
    (remote / "output.dat").write_text("diagnostic")
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(manager.new_record(
        directory=local, remote_directory=remote, target=SshTarget("loopback"),
        files=FileManifest(
            inputs=InputFiles((FileEntry(original, remote / original.name, version=version),), materialized=True),
            outputs=OutputFiles((FileEntry(str(local / "output.dat"), str(remote / "output.dat")),)),
            mapping=FileMapping(str(local), str(remote)),
        ),
    ))
    record = save_snapshot(record, state=RunState.FAILED, file_state=RunFileState.DONE,
                                execution=record.execution.submitted("historical"))
    restored = manager.retrieve_result_files(record)
    assert original.exists() == (not changed)
    if not changed:
        assert original.read_text() == "original"
    assert not (local / "input-later.dat").exists()
    assert (local / "input-two.dat").read_text() == "another local input"
    assert (local / "output.dat").read_text() == "diagnostic"
    assert restored.files.inputs.versions == (version,)
    assert restored.files.outputs.entries[0].availability_state == "available"


@pytest.mark.parametrize("remote_content", ["original", "changed"])
def test_overlapping_historical_aliases_share_captured_digest(tmp_path, monkeypatch, remote_content):
    from kkrunner import RunStore
    from kkrunner.runs import RunManager
    from kkrunner.runs.conflicts import FileReference

    local, remote = tmp_path / "local", tmp_path / "remote"
    (local / "actual").mkdir(parents=True)
    (remote / "actual").mkdir(parents=True)
    (local / "alias").symlink_to(local / "actual", target_is_directory=True)
    alias = local / "alias" / "result[1].dat"
    alias.write_text("original")
    version = FileVersion.capture(alias, require_digest=True)
    alias.unlink()
    (remote / "actual" / "result[1].dat").write_text(remote_content)
    (remote / "actual" / "second.dat").write_text("second result")
    attempts = []

    def download(self, source, destination, **kwargs):
        attempts.append(str(destination))
        return LoopbackFileTransfer.get_file(self, source, destination, **kwargs)

    monkeypatch.setattr(file_transport, "get_files", _batch_download(download))
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(manager.new_record(
        directory=local, remote_directory=remote, target=SshTarget("loopback"),
        files=FileManifest(
            outputs=OutputFiles((
                FileEntry(str(local / "actual" / "result[1].dat"), str(remote / "actual" / "result[1].dat")),
                FileEntry(str(alias), str(remote / "actual" / "result[1].dat"), version=version),
                FileEntry(str(local / "actual" / "second.dat"), str(remote / "actual" / "second.dat")),
            )),
            mapping=FileMapping(str(local), str(remote)),
        ),
    ))
    record = save_snapshot(record, state=RunState.FAILED, file_state=RunFileState.DONE,
                                execution=record.execution.submitted("historical"))
    original_reservation = manager._scoped_reservation

    def reserve(scope, **kwargs):
        assert scope.local_writes == frozenset(
            FileReference(str(local / "actual" / name))
            for name in ("result[1].dat", "second.dat")
        )
        assert scope.remote_reads == frozenset(
            FileReference(str(remote / "actual" / name))
            for name in ("result[1].dat", "second.dat")
        )
        return original_reservation(scope, **kwargs)

    monkeypatch.setattr(manager, "_scoped_reservation", reserve)
    restored = manager.retrieve_result_files(record)
    assert (local / "actual" / "second.dat").read_text() == "second result"
    assert attempts.count(str(local / "actual" / "result[1].dat")) == 1
    assert len(attempts) == 2
    first, second, unrelated = restored.files.outputs.entries
    assert unrelated.availability_state == "available"
    if remote_content == "original":
        assert alias.read_text() == "original"
        assert first.availability_state == second.availability_state == "available"
    else:
        assert not alias.exists()
        assert first.availability_state == second.availability_state == "failed"
        assert first.availability_message == second.availability_message
        assert "overwritten" in first.availability_message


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
    record = manager.store.save(manager.new_record(
        directory=local, remote_directory=remote, target=SshTarget("loopback"),
        files=FileManifest(
            outputs=OutputFiles(captured_at="2026-10-13T08:00:00+00:00", stdout=FileEntry(str(output), str(source), version=version), materialized=True),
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
@pytest.mark.parametrize("operation", ["refresh", "complete"])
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
    use_test_native(monkeypatch, client)
    record = manager.store.save(manager.new_record(
        directory=local, remote_directory=remote, target=client.target,
        backend=client.backend,
        files=FileManifest(
            outputs=OutputFiles(stdout=FileEntry(local / "stdout", remote / "stdout", availability_state="pending"), stderr=FileEntry(local / "stderr", remote / "stderr", availability_state="pending")),
            mapping=FileMapping(local, remote),
        ),
    ))
    record = save_snapshot(record, state=RunState.RUNNING,
                                execution=record.execution.submitted("native-job"))
    status = ExecutionStatus(state)
    observe = Mock(return_value=(status,))
    monkeypatch.setattr(client, "status", observe, raising=False)
    if operation == "complete":
        updated = manager.complete(record, status)
        observe.assert_not_called()
    else:
        updated = manager.refresh((record,), retrieve_ended=True)[0]
        observe.assert_called_once()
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
    assert {v.path.name for v in finished.files.outputs.versions_by_path().values()} == {"stdout", "stderr"}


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
            outputs=OutputFiles(stdout=FileEntry(local / "stdout", remote / "stdout", availability_state="pending")),
            mapping=FileMapping(local, remote),
        ),
    )
    # File collection needs neither a backend reference nor an installed backend.
    fields, error = collect_result_files(record.update_native(ExecutionStatus(RunState.CANCELLED)))
    files = fields["files"]
    assert error is None
    assert (local / "stdout").read_text() == "result"
    assert files.outputs.stdout.availability_state == "available"
    assert tuple(files.outputs.versions_by_path().values())[0].is_current()


def test_ended_file_collection_reports_session_setup_failure(tmp_path, monkeypatch):
    from kkrunner.runs import RunManager
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    target = SshTarget("loopback")
    record = RunManager().new_record(
        directory=local, target=target,
        remote_directory=remote,
        files=FileManifest(
            outputs=OutputFiles(stdout=FileEntry(local / "stdout", remote / "stdout", availability_state="pending")),
        ),
    )

    async def unexpected(*args, **kwargs):
        pytest.fail("An incomplete committed mapping must not contact the target")

    monkeypatch.setattr(SshTarget, "call_async", unexpected)
    monkeypatch.setattr(file_transport, "query_target_files", lambda *args, **kwargs: pytest.fail("Incomplete mapping must not contact target"))
    fields, error = collect_result_files(
        record.update_native(ExecutionStatus(RunState.CANCELLED)),
    )
    files = fields["files"]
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
    record = replace(record, files=record.files.with_outputs(record.files.outputs.retry_failed_files()))
    fields, error = collect_result_files(replace(record.update_native(ExecutionStatus(RunState.FINISHED)), file_state=RunFileState.COLLECTING))
    files = fields["files"]
    assert error is None
    assert len(files.outputs.entries) == 1
    assert files.outputs.entries[0].availability_state == "skipped"
    assert files.outputs.captured_at is not None


@pytest.mark.parametrize("via_client", [False, True])
def test_finalization_preserves_captured_manifest_and_files(tmp_path, monkeypatch, via_client):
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
        outputs=OutputFiles((
            FileEntry(output, remote / output.name,
                      availability_state="available"),
        ), stdout=FileEntry(local / "stdout", remote / "stdout",
                         availability_state="skipped")),
        mapping=FileMapping(local, remote),
    ), require_outputs=False)
    # Historical availability can fail after a successful provenance capture.
    files = files.with_outputs(files.outputs.publish_results(availability={str(local / "stdout"): ("failed", "original failure")}))
    target = SshTarget("loopback")
    client = execution_configuration(target=target)
    record = RunManager(RunStore(tmp_path / "runs")).new_record(
        directory=local, remote_directory=remote, target=target, files=files,
    )
    from dataclasses import replace
    record = replace(record, state=RunState.CANCELLED, file_state=RunFileState.COLLECTING)
    status = record.observed_status()

    def unexpected_io(*args, **kwargs):
        pytest.fail("Captured results must not query or transfer remote files")

    monkeypatch.setattr(file_transport, "query_target_files", lambda *args, **kwargs: pytest.fail("No file query needed"))
    monkeypatch.setattr(file_transport, "get_files", unexpected_io)

    session = None
    if not via_client:
        session = attached_file_fixture(target, record.files)
        with pytest.raises(RuntimeError, match="confirmed uncaptured producer output"):
            collect_fixture(session, status)
        assert session.files == files
    from kkrunner.client import file_session as file_session_module
    monkeypatch.setattr(file_session_module, "collect_results", lambda *args, **kwargs: pytest.fail("No collection needed"))
    fields, error = collect_result_files(record)
    finalized = fields["files"]
    assert fields["file_state"] is RunFileState.FAILED
    assert error is None

    assert finalized == files
    assert output.read_text() == "original result"
    assert not (local / "new.dat").exists()
    assert tuple(files.outputs.versions_by_path().values())[0].is_current()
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
    record = RunManager().new_record(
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
    fields, error = collect_result_files(record.update_native(status))
    partial = fields["files"]
    assert isinstance(error, OSError)
    assert partial.outputs.caches[0].availability_state == "available"
    assert partial.outputs.caches[1].availability_state == "failed"

    fail_second = False
    fields, error = collect_result_files(replace(record.update_native(status), file_state=RunFileState.COLLECTING, files=partial.with_outputs(partial.outputs.retry_failed_files())))
    completed = fields["files"]
    assert error is None
    assert all(cache.availability_state == "available" for cache in completed.outputs.caches)
    assert calls == [str(remote / name) for name in ("first.cache", "second.cache", "second.cache")]
    assert (local / "first.cache").read_text() == "first.cache"
    assert (local / "second.cache").read_text() == "second.cache"


@pytest.mark.parametrize("kind", ["output", "cache"])
@pytest.mark.parametrize("remove_source", [False, True])
@pytest.mark.parametrize("rewrite", [False, True])
@pytest.mark.parametrize("same_batch", [False, True])
def test_ended_collection_retry_keeps_published_pattern_members(
    tmp_path, monkeypatch, kind, remove_source, rewrite, same_batch,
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
    patterns = ("*-1.dat",) if same_batch else ("first-*.dat", "second-*.dat")
    declarations = tuple(FileEntry(local / pattern, remote / pattern, kind="pattern", availability_state="pending")
                         for pattern in patterns)
    files = FileManifest(
        outputs=OutputFiles(declarations if kind == "output" else (), caches=declarations if kind == "cache" else ()),
        mapping=FileMapping(local, remote), output_sync="always",
    )
    record = RunManager().new_record(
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
    fields, error = collect_result_files(record.update_native(status))
    partial = fields["files"]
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
    fields, error = collect_result_files(replace(record.update_native(status), file_state=RunFileState.COLLECTING, files=partial.with_outputs(partial.outputs.retry_failed_files())))
    completed = fields["files"]
    if rewrite and kind == "output":
        assert isinstance(error, OSError)
        assert "Published output changed before capture" in str(error)
        assert completed.outputs.captured_at is None
        first = next(version for version in completed.outputs.versions_by_path().values() if version.path.name == "first-1.dat")
        assert first.digest == tuple(partial.outputs.versions_by_path().values())[0].digest
        assert not first.is_current()
        # A second retry must still reject the changed bytes.
        fields, error = collect_result_files(
            replace(record.update_native(status), file_state=RunFileState.COLLECTING, files=completed.with_outputs(completed.outputs.retry_failed_files())),
        )
        assert isinstance(error, OSError)
        assert fields["files"].outputs.captured_at is None
        return
    assert error is None
    assert {entry.availability_state for _, entries in completed.outputs.result_groups() for entry in entries} == {"available"}
    assert calls == [str(remote / name) for name in ("first-1.dat", "second-1.dat", "second-1.dat")]
    assert (local / "first-1.dat").read_text() == ("another producer" if rewrite else "first-1.dat")
    assert (local / "second-1.dat").read_text() == "second-1.dat"
    assert not (local / "second-new.dat").exists()
    if kind == "output":
        assert {version.path.name for version in completed.outputs.versions_by_path().values()} == {"first-1.dat", "second-1.dat"}


def test_published_directory_does_not_satisfy_required_file_pattern(tmp_path, monkeypatch):
    from kkrunner.runs import RunManager
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    (local / "tree.dat").mkdir()
    target = SshTarget("loopback")
    record = RunManager().new_record(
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
    fields, error = collect_result_files(
        record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)),
    )
    files = fields["files"]
    assert isinstance(error, FileNotFoundError)
    assert files.outputs.entries[0].availability_state == "available"
    assert len(files.outputs.entries) == 1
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
    record = RunManager().new_record(
        directory=local, remote_directory=remote, target=target,
        files=FileManifest(
            outputs=OutputFiles((FileEntry(local / "first*.dat", remote / "first*.dat", kind="pattern", availability_state="pending"),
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
    fields, error = collect_result_files(record.update_native(status))
    files = fields["files"]
    assert isinstance(error, PermissionError)
    assert str(error) == "cannot expand source"
    assert fields["file_failure_phase"].value == "discovery"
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
    use_test_native(monkeypatch, client)
    record = manager.store.save(manager.new_record(
        directory=local, remote_directory=remote, target=target,
        backend=client.backend,
        files=FileManifest(
            outputs=OutputFiles((
                FileEntry(local / "first*.dat", remote / "first*.dat", kind="pattern", availability_state="pending"),
                FileEntry(local / "second*.dat", remote / "second*.dat", kind="pattern", availability_state="pending"),
                FileEntry(local / "empty*.dat", remote / "empty*.dat", kind="pattern", optional=True, availability_state="pending"),
            ), stdout=FileEntry(local / "stdout", remote / "stdout", availability_state="pending")),
            mapping=FileMapping(local, remote),
        ),
    ))
    record = save_snapshot(record, state=RunState.RUNNING,
                                execution=record.execution.submitted("native-job"))
    monkeypatch.setattr(client, "status", Mock(side_effect=lambda *runs: (
        ExecutionStatus(RunState.FINISHED),
    )), raising=False)
    monkeypatch.setattr(file_transport, "query_target_files", local_query_files)

    def fail_first(self, source, destination, **kwargs):
        saved = manager.store.get(record.id)
        assert saved.file_state == RunFileState.COLLECTING
        assert {entry.local_path for entry in saved.files.outputs.entries if entry.kind == "file"} == {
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
    assert {version.path.name for version in finished.files.outputs.versions_by_path().values()} == {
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
    record = manager.store.save(manager.new_record(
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
    assert captured.outputs.entries == frozen.outputs.entries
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
    record = RunManager().new_record(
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

    fields, error = collect_result_files(
        record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)),
    )

    files = fields["files"]
    assert error is None
    assert digests == [str(remote / "present.dat")]
    assert {version.path.name for version in files.outputs.versions_by_path().values()} == {"present.dat"}
    assert {entry.local_path: entry.availability_state for _, entries in files.outputs.result_groups() for entry in entries} == {
        str(local / "present.dat"): "available",
        str(local / "absent.dat"): "skipped",
    }
    assert not (local / "absent.dat").exists()



@pytest.mark.parametrize("role", ["input", "output", "frozen_output", "captured_without_identity"])
def test_historical_retrieval_uses_literal_discovered_paths(tmp_path, role):
    from kkrunner import RunStore
    from kkrunner.runs import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    original = local / "result[1].dat"
    original.write_text("original")
    version = FileVersion.capture(original, require_digest=True)
    original.unlink()
    # These are not the historical file, even though its unescaped name
    # would match them as a shell pattern.
    (local / "result1.dat").write_text("keep local")
    (remote / "result1.dat").write_text("original")
    (remote / original.name).write_text("original")
    member = FileEntry(original, remote / original.name,
                       availability_state="available",
                       version=version if role in ("output", "captured_without_identity") else None)
    manifest = FileManifest(
        inputs=InputFiles((FileEntry(original, remote / original.name, version=version),), materialized=True) if role == "input" else InputFiles(),
        outputs=OutputFiles((member,), captured_at="2026-10-13T08:00:00+00:00", materialized=True)
        if role in ("output", "captured_without_identity") else OutputFiles(() if role == "input" else (member,)),

        mapping=FileMapping(local, remote),
    )
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(manager.new_record(directory=local, remote_directory=remote,
                                target=SshTarget("loopback"), files=manifest))
    execution = (record.execution if role == "captured_without_identity"
                 else record.execution.submitted("historical"))
    record = save_snapshot(record, state=RunState.FAILED, file_state=RunFileState.DONE,
                                execution=execution)
    restored = manager.retrieve_result_files(record)
    assert original.read_text() == "original"
    assert (local / "result1.dat").read_text() == "keep local"
    assert restored.files.inputs == manifest.inputs
    assert restored.files.outputs.versions_by_path() == manifest.outputs.versions_by_path()


def test_historical_retrieval_updates_existing_concrete_entries(tmp_path, monkeypatch):
    from kkrunner import RunStore
    from kkrunner.runs import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    paths = [local / name for name in ("restored.dat", "overwritten.dat", "metadata-only.dat")]
    versions = []
    for path in paths:
        path.write_text("original")
        digest = path != paths[2]
        versions.append(FileVersion.capture(path, digest=digest, require_digest=digest))
        path.unlink()
    (remote / paths[0].name).write_text("original")
    (remote / paths[1].name).write_text("different")
    (remote / paths[2].name).write_text("original")
    receipts = {}
    original_get = file_transport.get_files

    def observe_download(*args, **kwargs):
        result = original_get(*args, **kwargs)
        receipts.update(result)
        return result

    monkeypatch.setattr(file_transport, "get_files", observe_download)
    manifest = FileManifest(
        outputs=OutputFiles(tuple(FileEntry(v.path, version=v) for v in versions),
                            captured_at="2026-10-13T08:00:00+00:00", materialized=True),

        mapping=FileMapping(local, remote),
    )
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(manager.new_record(
        directory=local, remote_directory=remote, target=SshTarget("loopback"),
        files=manifest,
    ))
    record = save_snapshot(record, state=RunState.FAILED, file_state=RunFileState.DONE,
                                execution=record.execution.submitted("historical"))
    restored = manager.retrieve_result_files(record)
    assert restored.files.outputs.versions_by_path() == manifest.outputs.versions_by_path()
    assert len(restored.files.outputs.entries) == 3
    outputs = {entry.local_path: entry for entry in restored.files.outputs.entries}
    assert outputs[str(paths[0])].availability_state == "available"
    assert outputs[str(paths[1])].availability_state == "failed"
    assert outputs[str(paths[1])].availability_message
    assert paths[0].read_text() == "original"
    assert not paths[1].exists()
    assert outputs[str(paths[2])].availability_state == "available"
    assert paths[2].read_text() == "original"
    assert receipts[str(paths[0])].digest == versions[0].digest
    assert isinstance(receipts[str(paths[1])], str)
    assert receipts[str(paths[2])].digest is None



@pytest.mark.parametrize("role", ("stdin", "stdout", "stderr", "merged"))
def test_uncaptured_stream_history_restores_literal_name(tmp_path, role):
    from kkrunner import RunStore
    from kkrunner.runs import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    path = local / "stream[1].dat"
    (local / "stream1.dat").write_text("unrelated")
    (remote / "stream1.dat").write_text("unrelated remote")
    (remote / path.name).write_text("historical")
    entry = FileEntry(path, remote / path.name)
    manifest = FileManifest(
        inputs=InputFiles((entry,) if role == "stdin" else ()),
        stdin_path=path if role == "stdin" else None,
        outputs=OutputFiles(stdout=entry if role in ("stdout", "merged") else None,
                                   stderr=entry if role in ("stderr", "merged") else None),
        mapping=FileMapping(local, remote),
    )
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(manager.new_record(directory=local, remote_directory=remote,
                                target=SshTarget("loopback"), files=manifest))
    record = save_snapshot(record, state=RunState.FAILED, file_state=RunFileState.DONE,
                                execution=record.execution.submitted("historical"))
    restored = manager.retrieve_result_files(record)
    assert path.read_text() == "historical"
    assert (local / "stream1.dat").read_text() == "unrelated"
    if role == "merged":
        assert restored.files.outputs.stdout == restored.files.outputs.stderr
        assert restored.files.outputs.stdout.availability_state == "available"
    elif role != "stdin":
        assert getattr(restored.files.outputs, role).availability_state == "available"
    else:
        assert restored == record



def test_historical_retrieval_with_literal_mapped_root(tmp_path, monkeypatch):
    from kkrunner import RunStore
    from kkrunner.runs import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote[1]"
    local.mkdir()
    remote.mkdir()
    output = local / "result[1].dat"
    (remote / output.name).write_text("historical")
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(manager.new_record(
        directory=local, remote_directory=remote, target=SshTarget("loopback"),
        files=FileManifest(outputs=OutputFiles(stdout=FileEntry(output, remote / output.name)),
                           mapping=FileMapping(local, remote)),
    ))
    record = save_snapshot(record, state=RunState.FAILED, file_state=RunFileState.DONE,
                                execution=record.execution.submitted("historical"))
    calls = []
    from kkrunner.runs import files as run_files
    original = run_files.plan_result_downloads

    def resolve(mapping, paths, versions):
        # Mapping performs local filesystem validation, not async target I/O.
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        calls.append(dict(paths))
        return original(mapping, paths, versions)

    monkeypatch.setattr(run_files, "plan_result_downloads", resolve)
    restored = manager.retrieve_result_files(record)
    assert calls == [{str(output): str(remote / output.name)}]
    assert output.read_text() == "historical"
    assert restored.files.outputs.stdout.availability_state == "available"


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
    record = manager.store.save(manager.new_record(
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

        monkeypatch.setattr(FileMapping, "validated", validate)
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
    assert restored.files.outputs.entries[0].availability_state == "failed"
    assert restored.files.outputs.entries[0].availability_message == str(error)
    assert not (local / "second").exists()
    assert restored.files.outputs.entries[1].availability_state == "failed"
    assert restored.files.outputs.entries[1].availability_message == str(error)
    assert not list(local.glob(".*.tmp"))
    assert manager.store.get(record.id) == restored



def test_historical_resolution_maps_literal_names_without_observation(tmp_path, monkeypatch):
    local, remote = tmp_path / "local", tmp_path / "remote[1]"
    local.mkdir()
    remote.mkdir()
    names = ("first", "file[1].dat", "missing")
    for name in names[:2]:
        (remote / name).write_text(name)
    target = SshTarget("loopback")
    record = RunRecord(
        id="20261013-batch", state=RunState.FINISHED, file_state=RunFileState.DONE,
        created_at="2026-10-13T08:00:00+00:00",
        updated_at="2026-10-13T08:00:00+00:00",
        execution=ExecutionMetadata(target, WorkingDirectory(str(local), str(remote)), "native"),
        files=FileManifest(
            outputs=OutputFiles(tuple(FileEntry(local / name, remote / name) for name in names)),
            mapping=FileMapping(local, remote),
        ),
    )
    def unexpected_query(*args, **kwargs):
        pytest.fail("Mapping literal paths requires no remote file observation")

    monkeypatch.setattr(file_transport, "query_target_files", unexpected_query)
    monkeypatch.setattr(FileMapping, "resolve", unexpected_query)
    paths = {local / name: str(remote / name) for name in names}
    transfers, errors = plan_result_downloads(record.files.mapping, paths, {})
    assert not errors
    # Even absent remote files are resolved; transfer owns existence checks.
    assert tuple(transfers) == tuple(map(str, paths))
    for path, (source, _, aliases) in transfers.items():
        assert path == str(aliases[0])
        assert source == str(remote / aliases[0].name)
        assert aliases == [local / aliases[0].name]


@pytest.mark.parametrize("role", ("input", "output"))
def test_historical_version_paths_are_literal(tmp_path, role):
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    path = local / "file[1].dat"
    path.write_text("original")
    version = FileVersion.capture(path, require_digest=True)
    path.unlink()
    (remote / path.name).write_text("original")
    (remote / "file1.dat").write_text("unrelated")
    target = SshTarget("loopback")
    record = RunRecord(
        id="20261013-literal-version", state=RunState.FINISHED, file_state=RunFileState.DONE,
        created_at="2026-10-13T08:00:00+00:00",
        updated_at="2026-10-13T08:00:00+00:00",
        execution=ExecutionMetadata(target, WorkingDirectory(str(local), str(remote)), "native"),
        files=FileManifest(
            mapping=FileMapping(local, remote),
            inputs=InputFiles((FileEntry(path, remote / path.name, version=version),), materialized=True) if role == "input" else InputFiles(),
            outputs=OutputFiles((FileEntry(path, remote / path.name, version=version),) if role == "output" else ()),
        ),
    )
    transfers, errors = plan_result_downloads(record.files.mapping, {path: str(remote / path.name)}, {})
    assert not errors
    assert transfers == {str(path): (str(remote / path.name), None, [path])}


@pytest.mark.parametrize("remote_content", ("input", "output"))
def test_historical_retrieval_prefers_final_version_of_same_path(tmp_path, remote_content):
    from kkrunner import RunStore
    from kkrunner.runs import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    path = local / "result.dat"
    path.write_text("input")
    before = FileVersion.capture(path, require_digest=True)
    path.write_text("output")
    after = FileVersion.capture(path, require_digest=True)
    path.unlink()
    (remote / path.name).write_text("input")
    final_source = remote / "captured-output.dat"
    final_source.write_text(remote_content)
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(manager.new_record(
        directory=local, remote_directory=remote, target=SshTarget("loopback"),
        files=FileManifest(
            outputs=OutputFiles((FileEntry(path, final_source, version=after),),
                                captured_at="2026-10-13T08:00:00+00:00", materialized=True),
            inputs=InputFiles((FileEntry(path, remote / path.name, version=before),), materialized=True),
            mapping=FileMapping(local, remote),
        ),
    ))
    record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE,
                           execution=record.execution.submitted("historical"))
    restored = manager.retrieve_result_files(record)
    if remote_content == "output":
        assert path.read_text() == "output"
        assert restored.files.outputs.entries[0].availability_state == "available"
    else:
        assert not path.exists()
        assert restored.files.outputs.entries[0].availability_state == "failed"


@pytest.mark.parametrize("remote_content", ("original", "changed"))
@pytest.mark.parametrize("overlap", [False, True])
def test_historical_retrieval_uses_final_canonical_version(tmp_path, remote_content, overlap):
    from kkrunner import RunStore
    from kkrunner.runs import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    (local / "sub").mkdir(parents=True)
    remote.mkdir()
    path = local / "result.dat"
    path.write_text("original")
    version = FileVersion.capture(local / "sub" / ".." / path.name, require_digest=True)
    versions = (version,)
    if overlap:
        # Both spellings identify the same lexical path; the final version wins.
        path.write_text("changed")
        versions += (FileVersion.capture(path, require_digest=True),)
    path.unlink()
    source = remote / "captured-result.dat"
    source.write_text(remote_content)
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(manager.new_record(
        directory=local, remote_directory=remote, target=SshTarget("loopback"),
        files=FileManifest(
            outputs=OutputFiles(tuple(FileEntry(v.path, source, version=v) for v in versions),
                                captured_at="2026-10-13T08:00:00+00:00", materialized=True),
            mapping=FileMapping(local, remote),
        ),
    ))
    record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE,
                           execution=record.execution.submitted("historical"))
    manager.retrieve_result_files(record)
    if remote_content == ("changed" if overlap else "original"):
        assert path.read_text() == remote_content
    else:
        assert not path.exists()


def test_historical_aliases_map_same_literal_magic_name_without_query(tmp_path, monkeypatch):
    from kkrunner.runs.manager import RunManager

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    member = remote / "part-*.dat"
    (remote / "part-one.dat").write_text("not requested")
    member.write_text("result")
    aliases = tuple(str(local / name) for name in ("first.dat", "second.dat"))
    target = SshTarget("loopback")
    record = RunManager().new_record(
        directory=local, remote_directory=remote, target=target,
        files=FileManifest(
            outputs=OutputFiles(tuple(FileEntry(path, member) for path in aliases)),
            mapping=FileMapping(local, remote),
        ),
    )

    def unexpected_query(*args, **kwargs):
        pytest.fail("Historical aliases must not query the source")

    monkeypatch.setattr(file_transport, "query_target_files", unexpected_query)
    paths = dict.fromkeys(aliases, str(member))
    assert _download_discovered(record, paths) == dict.fromkeys(paths, "available")
    for path in aliases:
        from pathlib import Path
        assert Path(path).read_text() == "result"


@pytest.mark.parametrize("exists", [False, True])
def test_historical_existence_probe_reuses_input_and_output_path(tmp_path, monkeypatch, exists):
    import os
    from kkrunner.runs.files import _historical_files

    path = tmp_path / "result.dat"
    path.write_text("before")
    before = FileVersion.capture(path)
    path.write_text("after")
    after = FileVersion.capture(path)
    if not exists:
        path.unlink()
    files = FileManifest(
        inputs=InputFiles((FileEntry(path, version=before),), materialized=True),
        outputs=OutputFiles((FileEntry(path, version=after),), captured_at="2026-10-13T08:00:00+00:00", materialized=True),
    )
    original_stat = os.stat
    calls = []

    def stat(value, *args, **kwargs):
        if value == str(path):
            calls.append(value)
        return original_stat(value, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat)
    assert tuple(_historical_files(files)[0]) == (() if exists else (str(path),))
    assert calls == [str(path)]


@pytest.mark.parametrize("exists", [False, True])
@pytest.mark.parametrize("captured_input", [False, True])
def test_historical_declared_paths_observed_once_across_distinct_entries(
    tmp_path, monkeypatch, exists, captured_input,
):
    import os
    from kkrunner.runs.files import _historical_files

    path = tmp_path / "stdout[1].log"
    path.write_text("result")
    versions = (FileVersion.capture(path),) if captured_input else ()
    if not exists:
        path.unlink()
    files = FileManifest(
        inputs=InputFiles(tuple(FileEntry(v.path, version=v) for v in versions), materialized=True),
        outputs=OutputFiles((FileEntry(path, optional=True),), stdout=FileEntry(path, "/remote/stdout"), stderr=FileEntry(path, "/remote/stderr")),
    )
    original = os.stat
    calls = []

    def observe(value, *args, **kwargs):
        calls.append(value)
        return original(value, *args, **kwargs)

    monkeypatch.setattr(os, "stat", observe)
    assert tuple(_historical_files(files)[0]) == (() if exists else (str(path),))
    assert calls == [str(path)]


@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize("include_outputs", [False, True])
def test_history_checks_entry_paths_without_version_projections(tmp_path, monkeypatch, captured, include_outputs):
    from kkrunner.runs.files import _historical_files

    source, unused, result, pending = (tmp_path / name for name in
                                       ("source", "unused", "result", "pending"))
    for path in (source, result):
        path.write_text(path.name)
    source_entry = FileEntry(source, version=FileVersion.capture(source))
    result_entry = FileEntry(result, version=FileVersion.capture(result))
    source.unlink()
    result.unlink()
    files = FileManifest(
        inputs=InputFiles((source_entry, FileEntry(unused)), materialized=True),
        outputs=OutputFiles((result_entry, FileEntry(pending)), captured_at="2026-11-30T12:00:00+00:00", materialized=True)
        if captured else OutputFiles((result_entry, FileEntry(pending))),
    )

    expected = [str(source)]
    if include_outputs:
        expected.append(str(result))
        if not captured:
            expected.append(str(pending))
    missing, versions, result_paths = _historical_files(files, include_outputs=include_outputs)
    assert tuple(missing) == tuple(expected)
    assert versions == {str(source): source_entry.version, str(result): result_entry.version}
    assert result_paths == set(expected) - {str(source)}


def test_history_publication_selection_contains_only_missing_result_paths(tmp_path):
    from kkrunner.runs.files import _historical_files

    present, missing, cache, ignored = (tmp_path / name for name in
                                        ("present", "missing", "cache", "ignored"))
    present.write_text("present")
    files = FileManifest(
        inputs=InputFiles(tuple(FileEntry(path, version=FileVersion.capture(path))
                                for path in (cache, ignored)), materialized=True),
        outputs=OutputFiles(
            (FileEntry(present), FileEntry(missing), FileEntry(ignored, collect=False)),
            caches=(FileEntry(cache),),
        ),
    )
    paths, _, results = _historical_files(files)
    assert set(paths) == {str(missing), str(cache), str(ignored)}
    assert results == {str(missing), str(cache)}
    for path in (missing, cache, ignored):
        path.touch()
    paths, _, results = _historical_files(files)
    assert paths == {}
    assert results == set()


def test_history_captured_paths_keep_absolute_spelling_and_output_order(tmp_path, monkeypatch):
    from kkrunner.runs.files import _historical_files

    monkeypatch.chdir(tmp_path)
    files = FileManifest(
        inputs=InputFiles((FileEntry("input", version=FileVersion.capture("input")),), materialized=True),
        outputs=OutputFiles(tuple(FileEntry(name, version=FileVersion.capture(name))
                                  for name in ("z", "a")),
                            captured_at="2026-11-30T12:00:00+00:00", materialized=True),
    )
    assert tuple(_historical_files(files)[0]) == tuple(str(tmp_path / name)
                                                 for name in ("input", "a", "z"))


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
    record = manager.store.save(manager.new_record(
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
    assert {entry.local_path for entry in frozen.outputs.entries if not entry.is_pattern()} == expected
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
    fields, error = collect_result_files(
        record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)),
    )
    assert error is None
    assert sorted(calls) == sorted(str(remote / name) for name in
        ("result.dat", "result-1.dat", "other.dat"))
    assert not (local / "result-later.dat").exists()
    assert {entry.availability_state for _, entries in fields["files"].outputs.result_groups() for entry in entries} == {"available"}


@pytest.mark.parametrize("role", ["input", "output"])
def test_historical_retrieval_never_discovers_unfrozen_patterns(tmp_path, monkeypatch, role):
    from kkrunner.runs.files import _historical_files

    pattern = FileEntry(str(tmp_path / "*.dat"), kind="pattern")
    files = (FileManifest(inputs=InputFiles((pattern,))) if role == "input" else
             FileManifest(outputs=OutputFiles((pattern,))))

    def unexpected(*args, **kwargs):
        pytest.fail("Historical retrieval must not inspect an unresolved pattern")

    monkeypatch.setattr("glob.glob", unexpected)
    monkeypatch.setattr("os.path.isfile", unexpected)
    assert _historical_files(files)[0] == {}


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
    record = RunManager().new_record(
        directory=local, remote_directory=remote, target=target,
        files=FileManifest(outputs=OutputFiles(stdout=FileEntry(destination, source)),
                           mapping=FileMapping(local, remote)),
    )
    monkeypatch.setattr(file_transport, "query_target_files", local_query_files)
    monkeypatch.setattr(file_transport, "get_files", _batch_download(LoopbackFileTransfer.get_file))
    transfers, errors = plan_result_downloads(record.files.mapping, {destination: str(remote / destination.name)}, {})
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
    assert len(frozen.outputs.entries) == 2
    assert all(entry.availability_state == "pending" for entry in frozen.outputs.entries)
    assert all(entry.optional == optional for entry in frozen.outputs.entries)
    versions = {}
    if published:
        first.write_text(first.name)
        versions = {str(first): FileVersion.capture(first, require_digest=True)}
        session.files = frozen.with_outputs(frozen.outputs.publish_results(availability={
            str(first): ("available", None),
        }, versions=versions))
    else:
        (remote / first.name).unlink()
    (remote / second.name).unlink()
    (remote / "result-later.dat").write_text("not selected")
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    if optional:
        result = collect_fixture(session, status, sync=False)
        assert result.outputs.captured_at is not None
        assert result.outputs.entries[-1].availability_state == "skipped"
    else:
        with pytest.raises(FileNotFoundError, match="disappeared"):
            collect_fixture(session, status, sync=False)
        assert session.files.outputs.captured_at is None
        assert session.files.outputs.entries[-1].availability_state == "failed"
        session.files = session.files.with_outputs(session.files.outputs.retry_failed_files())
        with pytest.raises(FileNotFoundError, match="disappeared"):
            collect_fixture(session, status, sync=False)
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
    record = RunManager().new_record(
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
    fields, error = collect_result_files(record.update_native(status))
    partial = fields["files"]
    assert isinstance(error, OSError)
    assert [entry.availability_state for entry in partial.outputs.entries] == ["skipped", "failed"]
    (remote / skipped).write_text("later file")
    fail = False
    fields, error = collect_result_files(
        replace(record.update_native(status), file_state=RunFileState.COLLECTING, files=partial.with_outputs(partial.outputs.retry_failed_files())),
    )
    assert error is None
    assert attempts == [str(remote / pending)] * 2
    assert [entry.availability_state for entry in fields["files"].outputs.entries] == ["skipped", "available"]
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
    files = FileManifest( outputs=OutputFiles((out,), caches=(out,), stdout=out, stderr=missing, materialized=True), mapping=FileMapping(local, remote), output_sync="always")
    record = RunRecord.new(directory=local, remote_directory=remote, target=target, files=files)
    record = record.update_native(ExecutionStatus(RunState.CANCELLED))
    from dataclasses import replace
    record = replace(record, file_state=RunFileState.COLLECTING)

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
    fields, error = collect_result_files(record)
    assert isinstance(error, OSError)
    assert str(error) == "second transfer failed"
    partial = fields["files"]
    assert partial.outputs.stdout.availability_state == "available"
    assert partial.outputs.stdout.version is partial.outputs.entries[0].version
    assert partial.outputs.stdout.version.is_current()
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
        files=FileManifest( outputs=OutputFiles(caches=(declaration,), stdout=stream, materialized=True),
                           mapping=FileMapping(local, remote), output_sync="always"),
    )
    record = replace(record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)),
                     file_state=RunFileState.COLLECTING)
    fields, error = collect_result_files(record)
    assert error is None
    files = fields["files"]
    assert files.outputs.stdout.availability_state == "available"
    assert files.outputs.stdout.version.is_current()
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
            outputs=OutputFiles(stdout=FileEntry(first, remote / first.name, version=original, availability_state="available"), stderr=FileEntry(second, remote / second.name, availability_state="pending"), materialized=True),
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
    fields, error = collect_result_files(record)
    if transport_fails:
        assert error is failure
    else:
        assert isinstance(error, FileVersionCaptureError)
    files = fields["files"]
    assert fields["file_state"] is RunFileState.FAILED
    assert files.outputs.captured_at is None
    assert files.outputs.stdout.availability_state == "failed"
    assert "Published output changed before capture" in files.outputs.stdout.availability_message
    assert files.outputs.stdout.version is original
    assert files.outputs.stderr.availability_state == "available"
    assert files.outputs.stderr.version.is_current()
    assert second.read_text() == "independent result"



def test_historical_mapping_uses_literal_member_not_same_spelling_expression(tmp_path):
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    path = local / "file[1].dat"
    literal = FileEntry(path, remote / "literal.dat")
    expression = FileEntry(path, remote / "*.dat", kind="pattern")
    target = SshTarget("loopback")
    record = RunRecord(
        id="20261013-literal-mapping", state=RunState.FINISHED, file_state=RunFileState.DONE,
        created_at="2026-10-13T08:00:00+00:00",
        updated_at="2026-10-13T08:00:00+00:00",
        execution=ExecutionMetadata(target, WorkingDirectory(str(local), str(remote)), "native"),
        files=FileManifest(
            inputs=InputFiles((literal,), materialized=True), outputs=OutputFiles((expression,)),
            mapping=FileMapping(local, remote),
        ),
    )
    from kkrunner.runs.files import _historical_files

    selected, _, _ = _historical_files(record.files)
    assert selected == {str(path): literal.remote_path}
    transfers, errors = plan_result_downloads(record.files.mapping, selected, {})
    assert not errors
    assert transfers[str(path)][0] == literal.remote_path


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
            outputs=OutputFiles(stdout=FileEntry(path, remote / path.name, version=original, availability_state="available"), materialized=True),
            mapping=FileMapping(local, remote), output_sync="always",
        ),
    )
    record = replace(record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)),
                     file_state=RunFileState.COLLECTING)
    assert not record.requires_file_digests
    fields, error = collect_result_files(record)
    files = fields["files"]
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
        assert files.outputs.stdout.version.is_current()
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
    record = manager.store.save(manager.new_record(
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
    for entry in current.files.outputs.entries:
        complete = entry.local_path in published
        assert (entry.availability_state == "available") == complete
        assert (local / entry.local_path).exists() == complete
        if complete:
            assert (local / entry.local_path).read_text() == (local / entry.local_path).name
    restored = manager.retrieve_result_files(current)
    assert all(entry.availability_state == "available" for entry in restored.files.outputs.entries)
    assert [entry.version for entry in restored.files.outputs.entries] == [entry.version for entry in entries]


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
    record = manager.store.save(manager.new_record(
        directory=work, remote_directory=remote, target=client.target, backend=client.backend,
        files=FileManifest(
            mapping=FileMapping(str(work), str(remote)),
            outputs=OutputFiles(captured_at="2026-10-13T08:00:00+00:00", stdout=FileEntry(str(path), str(source), version=version), materialized=True),
        ),
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, return_code=0,
        execution=record.execution.submitted("historical"), file_state=RunFileState.DONE,
    )
    proposed = manager.new_record(directory=work, files=FileManifest(outputs=OutputFiles(stdout=FileEntry(str(path)))))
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


@pytest.mark.parametrize("memory", [False, True])
def test_local_historical_restore_does_not_enter_client_loop(tmp_path, monkeypatch, memory):
    from threading import get_ident
    from kkrunner import MemoryRunStore, RunStore
    from kkrunner.runs.manager import RunManager

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = store.save(manager.new_record(directory=tmp_path))
    current = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                            file_state=RunFileState.DONE)
    owner = store.observation_lock(record)
    caller = get_ident()
    get = store.get

    def read(run_id):
        assert get_ident() == caller
        assert not owner.acquire(blocking=False)
        return get(run_id)

    monkeypatch.setattr(store, "get", read)
    monkeypatch.setattr(SshTarget, "call_stream",
                        lambda *a, **k: pytest.fail("Local history needs no transfer"))
    assert manager.retrieve_result_files(record) == current
    assert owner.acquire(blocking=False)
    owner.release()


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
        inputs=InputFiles((FileEntry(path, "/remote/input", version=before),), materialized=True),
        outputs=OutputFiles((FileEntry(path, "/remote/output", version=final),),
                            captured_at="2026-11-30T12:00:00+00:00", materialized=True),
    )
    missing, versions, result_paths = _historical_files(files, include_outputs=False)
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
        inputs=InputFiles((
            FileEntry(first, "/remote/input", version=FileVersion.capture(first)),
            FileEntry(shared, "/remote/original", version=before),
        ), materialized=True),
        outputs=OutputFiles((
            FileEntry(shared, "/remote/final", version=final),
            FileEntry(last, "/remote/other", version=FileVersion.capture(last)),
            FileEntry(shared, "/remote/unpublished"),
        ), stdout=FileEntry(shared, "/remote/stream", version=before),
            captured_at="2026-11-30T12:00:00+00:00", materialized=True),
    )
    missing, versions, result_paths = _historical_files(files)
    assert list(missing.items()) == [
        (str(first), "/remote/input"),
        (str(shared), "/remote/final"),
        (str(last), "/remote/other"),
    ]
    assert versions[str(shared)] == final
    assert result_paths == {str(shared), str(last)}
