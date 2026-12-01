"""Reservation is a synchronous transaction, independent of refresh."""

from kkrunner.runs.records import RunRecord
import pytest

from kkrunner import FilePlan, MemoryRunStore, RunFileState, RunManager, RunState
from kkrunner.files import FileManifest
from kkrunner.runs import DuplicateSubmissionError


def test_reservation_never_refreshes_conflicting_history(tmp_path, monkeypatch):
    manager = RunManager(MemoryRunStore())
    files = FileManifest.from_plan(FilePlan(directory=tmp_path, output_file="out"))
    other = manager.reserve(RunRecord.new(store=manager.store, directory=tmp_path, files=files))
    record = RunRecord.new(store=manager.store, directory=tmp_path, files=files)
    def unexpected(*args, **kwargs):
        pytest.fail("Reservation must not refresh another run")

    with monkeypatch.context() as patch:
        patch.setattr(manager, "refresh", unexpected)
        with pytest.raises(DuplicateSubmissionError) as error:
            manager.reserve(record)
    assert error.value.conflicts == (other,)
    assert manager.store.get(other.id) == other
    with pytest.raises(FileNotFoundError):
        manager.store.get(record.id)

    manager.refresh((other,))
    reserved = manager.reserve(record)
    assert manager.store.get(record.id) == reserved
    assert (reserved.state, reserved.file_state) == (RunState.NEW, RunFileState.PREPROCESSING)
    submitted = reserved.begin_submission()
    assert manager.store.get(record.id) == submitted
    assert (submitted.state, submitted.file_state) == (RunState.SUBMITTING, RunFileState.WAITING)


def test_interrupted_reservation_does_not_refresh(tmp_path, monkeypatch):
    manager = RunManager(MemoryRunStore())
    files = FileManifest.from_plan(FilePlan(directory=tmp_path, output_file="out"))
    record = RunRecord.new(store=manager.store, directory=tmp_path, files=files)

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("reservation interrupted")

    def unexpected(*args):
        pytest.fail("An interrupted reservation must not refresh history")

    with monkeypatch.context() as patch:
        patch.setattr(manager.store, "runs", interrupted)
        patch.setattr(manager, "refresh", unexpected)
        with pytest.raises(KeyboardInterrupt, match="reservation interrupted"):
            manager.reserve(record)
    with pytest.raises(FileNotFoundError):
        manager.store.get(record.id)
    assert manager.reserve(record).store is manager.store
