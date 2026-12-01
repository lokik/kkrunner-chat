"""Reservation is a synchronous transaction, independent of refresh."""

import pytest

from kkrunner import FilePlan, MemoryRunStore, RunManager
from kkrunner.files import FileManifest
from kkrunner.runs import DuplicateSubmissionError


@pytest.mark.parametrize("preprocessing", [False, True])
def test_reservation_never_refreshes_conflicting_history(tmp_path, monkeypatch, preprocessing):
    manager = RunManager(MemoryRunStore())
    files = FileManifest.from_plan(FilePlan(directory=tmp_path, output_file="out"))
    other = manager.reserve(manager.new_record(directory=tmp_path, files=files), preprocessing=True)
    record = manager.new_record(directory=tmp_path, files=files)
    def unexpected(*args, **kwargs):
        pytest.fail("Reservation must not refresh another run")

    with monkeypatch.context() as patch:
        patch.setattr(manager, "refresh", unexpected)
        with pytest.raises(DuplicateSubmissionError) as error:
            manager.reserve(record, preprocessing=preprocessing)
    assert error.value.conflicts == (other,)
    assert manager.store.get(other.id) == other
    with pytest.raises(FileNotFoundError):
        manager.store.get(record.id)

    manager.refresh((other,))
    reserved = manager.reserve(record, preprocessing=preprocessing)
    assert manager.store.get(record.id) == reserved


def test_interrupted_reservation_does_not_refresh(tmp_path, monkeypatch):
    manager = RunManager(MemoryRunStore())
    files = FileManifest.from_plan(FilePlan(directory=tmp_path, output_file="out"))
    record = manager.new_record(directory=tmp_path, files=files)

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("reservation interrupted")

    def unexpected(*args):
        pytest.fail("An interrupted reservation must not refresh history")

    with monkeypatch.context() as patch:
        patch.setattr(manager.store, "runs", interrupted)
        patch.setattr(manager, "refresh", unexpected)
        with pytest.raises(KeyboardInterrupt, match="reservation interrupted"):
            manager.reserve(record, preprocessing=True)
    with pytest.raises(FileNotFoundError):
        manager.store.get(record.id)
    assert manager.reserve(record, preprocessing=True).store is manager.store
