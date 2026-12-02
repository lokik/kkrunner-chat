from kkrunner import RunState
from tests._helpers import named_outputs
from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from tests._helpers import execution_configuration, configured_run

from ._helpers import mapped_file_session, save_snapshot

from kkrunner.execution import ExecutionStatus
"""Reservations protect files and identities before any backend side effects."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests._helpers import capture_output_fixture
from kkrunner import RunFileState
from kkrunner.runs import DuplicateSubmissionError, FailurePhase
from kkrunner import ExecutionSpec, RunManager, RunStore
from kkrunner.files import FileEntry, FileManifest, FileMapping, OutputFiles
from kkrunner.targets import SshTarget
from kkrunner.files import FileMapping


def test_reservation_rejects_record_created_before_atomic_activation(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "runs")
    peer = RunStore(store.directory)
    manager = RunManager(store)
    record = RunRecord.new(store=manager.store, directory=tmp_path)
    save = store.save

    def create_before_save(candidate, **kwargs):
        # A separate history writer may publish the identity before save().
        peer.save(replace(record, state=RunState.FAILED, file_state=RunFileState.DONE))
        return save(candidate, **kwargs)

    monkeypatch.setattr(store, "save", create_before_save)
    with pytest.raises(ValueError, match="already exists"):
        manager.reserve(record)
    assert peer.get(record.id).state == RunState.FAILED


@pytest.mark.parametrize("operation", ["inspect", "reserve"])
def test_scoped_operations_and_independent_reservations_do_not_wait_for_history_scan(tmp_path, monkeypatch, operation):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from kkrunner import MemoryRunStore

    store = RunStore(tmp_path / "runs")
    tracked, scoped = RunManager(store), RunManager(MemoryRunStore())
    entry = FileEntry(tmp_path / "input")
    candidate = RunRecord.new(store=store, directory=tmp_path, files=FileManifest(input_declarations=(entry,)))
    unrelated = RunRecord.new(store=scoped.store, directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(tmp_path / "unrelated"),))))
    scanning, resume = Event(), Event()
    records = store.active_records

    def slow_scan(*args, **kwargs):
        scanning.set()
        assert resume.wait(10)
        return records(*args, **kwargs)

    monkeypatch.setattr(store, "active_records", slow_scan)
    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(tracked.reserve if operation == "reserve" else tracked.conflicts, candidate)
        try:
            assert scanning.wait(5)
            assert pool.submit(scoped.reserve, unrelated).result(timeout=5).id == unrelated.id
            with scoped.file_mutation((FileEntry(tmp_path / "elsewhere"),)):
                pass
            with scoped.file_mutation((entry,)):
                resume.set()
                if operation == "reserve":
                    with pytest.raises(DuplicateSubmissionError):
                        future.result(timeout=5)
                else:
                    assert len(future.result(timeout=5)) == 1
        finally:
            resume.set()
    assert store.runs(active=True) == ()


@pytest.mark.parametrize("memory", [False, True])
def test_reservation_is_atomic_and_never_refreshes_history(tmp_path, monkeypatch, memory):
    from kkrunner import MemoryRunStore, RunState

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    files = FileManifest.from_declarations(directory=tmp_path, output_file="out")
    other = manager.reserve(RunRecord.new(store=store, directory=tmp_path, files=files))
    record = RunRecord.new(store=store, directory=tmp_path, files=files)

    def unexpected(*args, **kwargs):
        pytest.fail("Reservation must not refresh another run")

    with monkeypatch.context() as patch:
        patch.setattr(manager, "refresh", unexpected)
        with patch.context() as interrupted:
            def stop_scan(*args, **kwargs):
                raise KeyboardInterrupt("reservation interrupted")

            interrupted.setattr(store, "active_records", stop_scan)
            with pytest.raises(KeyboardInterrupt, match="reservation interrupted"):
                manager.reserve(record)
        with pytest.raises(DuplicateSubmissionError) as error:
            manager.reserve(record)
    assert error.value.conflicts == (other,)
    assert store.get(other.id) == other
    with pytest.raises(FileNotFoundError):
        store.get(record.id)

    manager.refresh((other,))
    reserved = manager.reserve(record)
    assert store.get(record.id) == reserved
    assert (reserved.state, reserved.file_state) == (RunState.NEW, RunFileState.PREPROCESSING)


def test_force_forget_temporary_reservation_while_scope_is_alive(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    entry = FileEntry(tmp_path / "same.out")
    proposed = RunRecord.new(directory=tmp_path,
                             files=FileManifest.from_declarations(output_file=entry.local_path))
    with manager.file_mutation((entry,)):
        reservation, = manager.conflicts(proposed)
        assert manager.forget(reservation, force=True) == reservation
        assert manager.reserve(proposed).id == proposed.id
