from kkrunner.runs.records import RunRecord


"""Reservations protect files and identities before any backend side effects."""


import pytest
from tests._helpers import released_call

from kkrunner.runs import DuplicateSubmissionError
from kkrunner import RunManager, RunStore
from kkrunner.files import FileEntry, FileManifest, OutputFiles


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
        with released_call(pool, resume.set, tracked.reserve if operation == "reserve" else tracked.conflicts, candidate) as future:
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
    assert store.runs(active=True) == ()


@pytest.mark.parametrize("broken", ["layout", "record", "io"])
def test_optional_history_failure_preserves_available_reservations(tmp_path, monkeypatch, broken):
    from kkrunner import MemoryRunStore
    from kkrunner.runs.records import CorruptRunRecord

    disk = RunStore(tmp_path / "old")
    if broken == "layout":
        disk.directory.mkdir()
        (disk.directory / ".active-layout").touch()
    elif broken == "record":
        with disk.submission_lock():
            pass
        disk._active_directory.mkdir()
        (disk._active_directory / "broken.json").write_text("invalid json")
    else:
        def fail(**kwargs):
            raise OSError("unavailable")
        monkeypatch.setattr(disk, "active_records", fail)

    memory = MemoryRunStore()
    manager = RunManager(memory, conflict_stores=(disk,))
    entry = FileEntry(tmp_path / "input")
    candidate = RunRecord.new(store=memory, directory=tmp_path,
        files=FileManifest(input_declarations=(entry,)))
    with pytest.warns(RuntimeWarning, match="Cannot check run store conflicts"):
        manager.reserve(candidate)
    with pytest.warns(RuntimeWarning, match="Cannot check run store conflicts"):
        with pytest.raises(DuplicateSubmissionError):
            with manager.file_mutation((entry,)):
                pytest.fail("Conflicting mutation admitted")

    scoped = RunManager(disk)
    other = FileEntry(tmp_path / "other")
    with pytest.warns(RuntimeWarning, match="Cannot check run store conflicts"):
        with scoped.file_mutation((other,)):
            with pytest.warns(RuntimeWarning, match="Cannot check run store conflicts"):
                with pytest.raises(DuplicateSubmissionError):
                    with scoped.file_mutation((other,)):
                        pytest.fail("Conflicting scope admitted")

    tracked = RunRecord.new(store=disk, directory=tmp_path,
        files=FileManifest(input_declarations=(other,)))
    with pytest.raises((CorruptRunRecord, DuplicateSubmissionError, OSError)):
        scoped.reserve(tracked)
