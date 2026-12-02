"""Run-store layout, record identity and isolation of damaged history."""

from kkrunner.runs.records import RunRecord
import json
from dataclasses import replace

import pytest

from ._helpers import dated_id

from kkrunner import RunFileState, RunManager, RunState, RunStore, ExecutionSpec
from kkrunner.files import FileManifest
from kkrunner.runs import CorruptRunRecord
from kkrunner.runs import records as records_module


def _record(store, directory, name, state, created):
    record = RunRecord.new(store=store,
        directory=directory,
        files=ExecutionSpec.from_declarations(argv=("unused",),directory=directory, output_file=name + ".out").files,
    )
    return replace(record, state=state, file_state=RunFileState.DONE if state.is_terminal else RunFileState.WAITING,
                   id=dated_id(name, created), created_at=created, updated_at=created)


def _records(store):
    return set(store.directory.rglob("*.json"))


@pytest.mark.parametrize("transition", ["ordered", "history", "unordered", "interrupted"])
def test_lifecycle_moves_single_record_and_preserves_history_order(tmp_path, monkeypatch, transition):
    store = RunStore(tmp_path / "runs")
    peer = RunStore(store.directory)
    running = store.save(_record(store, tmp_path, "running", RunState.RUNNING, "2025-01-01T10:00:00+00:00"))
    newer = store.save(_record(store, tmp_path, "newer", RunState.FINISHED, "2025-01-02T10:00:00+00:00"))
    active_path = store._active_directory / f"{running.id}.json"
    history_path = store.directory / "2025-01-01" / f"{running.id}.json"
    assert active_path.is_file() and peer.runs() == (running, newer)
    def complete():
        return store._update(running, lambda current: replace(current, state=RunState.FINISHED, file_state=RunFileState.DONE))

    if transition == "interrupted":
        with monkeypatch.context() as patch:
            def interrupt(*args):
                raise OSError("interrupted archive")
            patch.setattr(store, "_move_record", interrupt)
            with pytest.raises(OSError, match="interrupted archive"):
                complete()
        finished = peer.get(running.id)
        assert finished.state == RunState.FINISHED
        assert not peer.runs(active=True) and peer.runs(active=False) == (finished, newer)
        assert _records(peer) == {active_path, store._path(newer)}
        original, before = active_path.read_bytes(), active_path.stat()
        for _ in range(2):
            assert peer._update(finished, lambda current: current) == finished
            assert history_path.read_bytes() == original
            assert (history_path.stat().st_ino, history_path.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    else:
        enumerate_records = peer._records_in_directory
        completed = []

        def observe(directory, **kwargs):
            records = tuple(enumerate_records(directory, **kwargs))
            if directory == peer._active_directory:
                assert records == (running,)
                completed.append(complete())
            return records

        with monkeypatch.context() as patch:
            patch.setattr(peer, "_records_in_directory", observe)
            observed = tuple(peer.iter_records()) if transition == "unordered" else peer.runs(active=False if transition == "history" else None)
        finished, = completed
        assert len(observed) == 2 and {record.id: record for record in observed} == {finished.id: finished, newer.id: newer}
        if transition != "unordered":
            assert observed == (finished, newer)
    assert _records(store) == {history_path, store._path(newer)}
    assert peer.runs(active=False) == (finished, newer) and not peer.runs(active=True)
    if transition == "interrupted":
        peer.forget(finished)
        assert store.runs() == (newer,)
        return

    original = history_path.read_bytes()
    with monkeypatch.context() as patch:
        def fail_encoding(self):
            raise TypeError("cannot encode record")

        patch.setattr(RunRecord, "to_dict", fail_encoding)
        with peer.submission_lock(), pytest.raises(TypeError, match="cannot encode record"):
            peer._update(finished, lambda current: replace(current, file_state=RunFileState.FINALIZING))
    assert history_path.read_bytes() == original and not active_path.exists()
    assert peer.get(finished.id) == finished

    def interrupt(*args, **kwargs):
        raise OSError("interrupted reopening")

    with monkeypatch.context() as patch:
        patch.setattr(records_module, "durable_write_json", interrupt)
        with peer.submission_lock(), pytest.raises(OSError, match="interrupted reopening"):
            peer._update(finished, lambda current: replace(current, file_state=RunFileState.FINALIZING))
    assert peer.get(finished.id) == finished
    with peer.submission_lock():
        resumed = peer._update(finished, lambda current: replace(current, file_state=RunFileState.FINALIZING))
    assert active_path.is_file() and not history_path.exists()
    assert store.runs(active=True) == (resumed,) and store.runs(active=False) == (newer,)


def test_active_record_in_dated_history_is_rejected(tmp_path):
    store = RunStore(tmp_path / "runs")
    record = _record(store, tmp_path, "running", RunState.UNKNOWN,
                     "2025-01-02T10:00:00+00:00")
    path = store.directory / "2025-01-02" / f"{record.id}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(record.to_dict()))
    original = path.read_bytes()
    with pytest.raises(CorruptRunRecord, match="Active run in dated history"):
        store.get(record.id)
    with pytest.raises(CorruptRunRecord, match="Unsupported unmarked run store"):
        store.runs(active=True)
    assert path.read_bytes() == original and not store._layout_marker.exists()
    assert _records(store) == {path}


@pytest.mark.parametrize("newest", [False, True])
def test_limited_history_validates_selected_day_but_skips_later_days(tmp_path, newest):
    store = RunStore(tmp_path / "runs")
    selected_day, skipped_day = (2, 1) if newest else (1, 2)
    good = store.save(_record(store, tmp_path, "good", RunState.FINISHED,
                             f"2025-01-{selected_day:02d}T12:00:00+00:00"))
    bad = store.save(_record(store, tmp_path, "bad", RunState.FINISHED,
                            f"2025-01-{selected_day:02d}T08:00:00+00:00"))
    skipped = store.save(_record(store, tmp_path, "skipped", RunState.FINISHED,
                                f"2025-01-{skipped_day:02d}T10:00:00+00:00"))
    store._path(skipped).write_text("invalid json")
    running = store.save(_record(store, tmp_path, "running", RunState.RUNNING, "2025-01-03T10:00:00+00:00"))
    assert store.runs(active=True) == (running,)
    running = store._update(running, lambda current: replace(current, message="observed"))
    assert store.get(running.id) == running
    proposed = replace(running, id=dated_id("proposed", running.created_at), state=RunState.NEW)
    assert RunManager(store).conflicts(proposed) == (running,)
    assert good in store.runs(active=False, newest=newest, limit=2)
    store._path(bad).write_text("invalid json")
    with pytest.raises(CorruptRunRecord):
        store.runs(active=False, newest=newest, limit=1)
    errors = []
    assert store.runs(active=False, newest=newest, limit=1, on_error=errors.append) == (good,)
    assert [error.path for error in errors] == [store._path(bad)]


def _named_record(manager, tmp_path, run_id):
    record = RunRecord.new(store=manager.store,
        directory=tmp_path / run_id,
        run_id=dated_id(run_id),
        metadata={"ase2sprkkr": {"task": "DOS"}},
    )
    manager.store.save(record)
    return record


def _corrupt_state(store, record):
    path = store._path(record)
    data = json.loads(path.read_text())
    data["state"] = "invalid-state"
    path.write_text(json.dumps(data))
    return path


def test_history_can_report_and_skip_a_corrupt_record(tmp_path):
    from kkrunner.files import FileManifest
    from kkrunner.runs import DuplicateSubmissionError
    from kkrunner.support.file_locks import FileLock

    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    good = _named_record(manager, tmp_path, "good")
    bad = _named_record(manager, tmp_path, "bad")
    path = _corrupt_state(store, bad)
    original = path.read_bytes()
    for operation in (lambda: store.get(bad.id),
                      lambda: store._update(bad, lambda _: pytest.fail("corrupt transition")),
                      lambda: store.forget(bad, force=True), store.runs, manager.refresh):
        with pytest.raises(CorruptRunRecord):
            operation()
        assert path.read_bytes() == original
    lock = FileLock(store._run_lock_path(bad.id))
    assert lock.acquire(blocking=False)
    lock.release()

    errors = []
    assert store.runs(on_error=errors.append) == (good,)
    assert [error.path for error in errors] == [path]
    errors.clear()
    manager.refresh(on_error=errors.append)
    assert [error.path for error in errors] == [path]
    proposed = RunRecord.new(directory=tmp_path, files=FileManifest.from_declarations(
        directory=tmp_path, output_file="new.out"))
    blocker, = manager.conflicts(proposed)
    assert blocker.key == errors[0].key and blocker.store is store
    with pytest.raises(ValueError, match="force=True"):
        manager.forget(blocker)
    with pytest.raises(DuplicateSubmissionError) as caught:
        manager.reserve(proposed)
    assert caught.value.conflicts[0].key == blocker.key
    assert manager.forget(blocker, force=True) == path
    assert manager.reserve(proposed).id == proposed.id


@pytest.mark.parametrize("newest, active, different", [
    (False, None, False), (True, False, True),
])
def test_duplicate_identity_is_corrupt_and_only_explicit_tolerant_listing_skips_it(tmp_path, newest, active, different):
    from kkrunner import RunState, RunFileState
    from dataclasses import replace

    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = _named_record(manager, tmp_path, "duplicate")
    finished = replace(record, state=RunState.FINISHED, file_state=RunFileState.DONE)
    if different:
        historical = store._path(finished)
        historical.parent.mkdir(parents=True, exist_ok=True)
        import json
        historical.write_text(json.dumps(finished.to_dict()))
    else:
        finished = store._update(record, lambda _: finished)
        historical = store._path(finished)
        (store._active_directory / historical.name).write_bytes(historical.read_bytes())
    stranded = store._active_directory / historical.name
    original = (historical.read_bytes(), stranded.read_bytes())
    good = _named_record(manager, tmp_path, "good")
    good = store._update(good, lambda current: replace(current, state=RunState.FINISHED, file_state=RunFileState.DONE))
    for operation in (lambda: store.get(record.id), lambda: store._update(record, lambda _: finished),
                      lambda: store.runs(active=active, newest=newest)):
        with pytest.raises(CorruptRunRecord, match="duplicate run identity"):
            operation()
    errors = []
    assert store.runs(active=active, newest=newest, on_error=errors.append) == (good,)
    assert len(errors) == 1
    assert (historical.read_bytes(), stranded.read_bytes()) == original
    stranded.unlink()
    assert store.get(finished.id) == finished
    wrong_day = store.directory / "2026-10-19"
    if wrong_day == historical.parent:
        wrong_day = store.directory / "2026-10-20"
    wrong_day.mkdir(exist_ok=True)
    misplaced = wrong_day / historical.name
    misplaced.write_bytes(historical.read_bytes())
    assert store.get(finished.id) == finished
    with pytest.raises(CorruptRunRecord, match="identity does not match") as error:
        store.runs()
    assert error.value.path == misplaced


@pytest.mark.parametrize("component, state", [
    ("backend", RunState.RUNNING), ("transport", RunState.RUNNING),
    ("transport", RunState.FINISHED),
])
def test_unavailable_native_configuration_preserves_history_and_reservations(tmp_path, component, state):
    from kkrunner.files import FileEntry, OutputFiles
    from kkrunner.runs import DuplicateSubmissionError
    from tests._helpers import reserve_submitting, save_snapshot

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "out"
    output.write_text("result")
    files = FileManifest(outputs=OutputFiles(declarations=(FileEntry(output),), stdout_index=0))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, files=files))
    record = save_snapshot(record, state=state,
        file_state=RunFileState.DONE if state.is_terminal else RunFileState.WAITING,
        execution=record.execution.submitted("old-id"))
    path = manager.store._path(record)
    data = json.loads(path.read_text())
    settings = ({"name": "old-backend", "options": [["old-option", "value"]]} if component == "backend"
                else {"kind": "old-connection", "host": "old-host", "old-option": "value"})
    data["execution"][component] = settings
    path.write_text(json.dumps(data))
    loaded = manager.store.get(record.id)
    assert not loaded.execution.available
    assert manager.store.runs() == (loaded,)
    assert loaded.files == files
    if state.is_terminal:
        assert manager.retrieve_result_files(loaded) == loaded
    manager.store._update(loaded, lambda current: replace(current, message="updated"))
    assert json.loads(path.read_text())["execution"][component] == settings
    competing = RunRecord.new(store=manager.store, directory=tmp_path, files=files)
    if state.is_terminal:
        assert reserve_submitting(manager, competing).state == RunState.SUBMITTING
    else:
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(manager, competing)
    assert output.read_text() == "result"
