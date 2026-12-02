from kkrunner.runs.records import RunRecord


"""Reservations protect files and identities before any backend side effects."""


import pytest

from kkrunner.runs import DuplicateSubmissionError, FailurePhase
from kkrunner import ExecutionSpec, RunManager, RunStore
from kkrunner.files import FileEntry, FileManifest, FileMapping, OutputFiles
from kkrunner.files import FileMapping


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
