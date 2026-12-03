"""Client preprocessing owns its reservation before generating input files."""

from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from tests._helpers import execution_configuration, configured_run

import kkrunner.client.file_session as file_session_module
import sys
from pathlib import Path

import pytest


from kkrunner.execution import ExecutionStatus
from kkrunner import RunFileState
from kkrunner import ExecutionSpec, RunManager, RunState, RunStore, FileSpec

from kkrunner.runs import DuplicateSubmissionError
from kkrunner.runs.base import FailurePhase
from kkrunner.files import FileManifest


@pytest.mark.parametrize("stage", ["callback", "staging", "cancelled", "before_save", "after_save", "cancel_save"])
def test_failed_preparation_never_submits_and_releases_confirmed_reservation(tmp_path, monkeypatch, stage):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    import asyncio

    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    spec = ExecutionSpec.from_declarations(("true",), directory=tmp_path, output_file="out",
                                           input_files=(FileSpec("generated.inp", write=True),))
    error = {"callback": ValueError, "after_save": KeyboardInterrupt,
             "cancel_save": asyncio.CancelledError}.get(stage, OSError)("preparation interrupted")
    entered, release = Event(), Event()

    def fail(*args, **kwargs):
        raise error

    def unexpected(*args, **kwargs):
        pytest.fail("Failed preparation reached native execution")

    save = store.save
    def interrupted(record, **kwargs):
        if stage == "before_save":
            raise error
        saved = save(record, **kwargs)
        if stage == "after_save":
            raise error
        entered.set()
        assert release.wait(5)
        return saved

    saving = stage.endswith("save")
    cancelled = stage in ("cancelled", "cancel_save")
    run = configured_run(execution_configuration("kkrunner"), spec, tracked=manager,
        preprocess=unexpected if saving else fail if stage == "callback" else None)
    if stage == "before_save":
        unused = configured_run(execution_configuration("kkrunner"), spec, tracked=manager, preprocess=unexpected)
        unused.close()
        assert unused._preprocess is None
    monkeypatch.setattr(file_session_module, "prepare_submission", unexpected if saving else fail)
    monkeypatch.setattr(run, "_submit_native", unexpected)
    if saving:
        monkeypatch.setattr(store, "save", interrupted)
    if stage == "cancelled":
        monkeypatch.setattr("kkrunner.runs.run._close_distinct", lambda _: manager.attach(run.id).cancel())
    if stage == "cancel_save":
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(run.run)
            try:
                assert entered.wait(5)
                run.cancel()
                assert not pending.done()
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                pending.result(timeout=5)
    else:
        with pytest.raises(type(error)) as caught:
            run.run()
        assert caught.value is error
    record = run.record
    assert (record.state, record.file_state) == ((RunState.CANCELLED, RunFileState.DONE)
                                                if cancelled else (RunState.NEW, RunFileState.FAILED))
    assert record.file_failure_phase == (None if cancelled else FailurePhase.PREPROCESSING)
    assert record.file_message == (None if cancelled else str(error))
    assert record.execution.backend_id is None and record.files.outputs.captured_at is None
    assert record.failure_phase is None and record.message is None
    assert not (tmp_path / "out").exists()
    if stage == "before_save":
        assert record.store is None and not store.runs()
    else:
        assert record.store is store and store.get(record.id) == record
        assert record.files.outputs.stdout.availability_state == "skipped"
    assert not store.runs(active=True)
    assert not manager.conflicts(RunRecord.new(directory=tmp_path, files=spec.files))
    assert run._preprocess is None
    with store.observation_lock(record):
        pass


@pytest.mark.parametrize("memory, cancelled", [(False, False), (True, False), (False, True)])
def test_orphan_preprocessing_is_recovered_without_backend_query(tmp_path, monkeypatch, memory, cancelled):
    from kkrunner import MemoryRunStore
    manager = RunManager(MemoryRunStore() if memory else RunStore(tmp_path / "runs"))
    foreign = RunManager(MemoryRunStore())
    files = FileManifest.from_declarations(directory=tmp_path, output_file="out")
    record = RunRecord.new(store=manager.store, directory=tmp_path, files=files)
    unrelated = foreign.store.save(RunRecord.new(store=foreign.store, directory=tmp_path, run_id=record.id))
    proposed = RunRecord.new(store=manager.store, directory=tmp_path, files=files)
    output = tmp_path / "out"
    output.write_text("preexisting")
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions",
                        lambda *_: pytest.fail("No producer was launched"))
    with manager.store.observation_lock(record):
        snapshot = reserved = manager.reserve(record)
        if cancelled:
            reserved = reserved.update_native(ExecutionStatus(RunState.CANCELLED))
        assert foreign.refresh((reserved,)) == (reserved,)
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(manager, proposed)
        with pytest.raises(RuntimeError, match="live client"):
            manager.collect_files(reserved)
    if cancelled:
        from kkrunner import ProcessingPending

        with pytest.raises(ProcessingPending, match="requires refresh"):
            manager.attach(reserved).wait()
        assert manager.store.get(record.id) == reserved
    recovered, = manager.refresh((snapshot,))
    assert recovered.state == (RunState.CANCELLED if cancelled else RunState.NEW)
    assert recovered.file_state == (RunFileState.DONE if cancelled else RunFileState.FAILED)
    assert recovered.file_failure_phase == (None if cancelled else FailurePhase.PREPROCESSING)
    assert recovered.execution.backend_id is None
    assert recovered.files.outputs.stdout.availability_state == "skipped"
    assert recovered.files.outputs.captured_at is None
    assert output.read_text() == "preexisting"
    assert not recovered.is_active
    if cancelled:
        assert manager.attach(recovered).wait().state == RunState.CANCELLED
    else:
        with pytest.raises(RuntimeError, match="preprocessing was interrupted"):
            manager.attach(recovered).wait()
    assert manager.store.get(record.id) == recovered
    assert foreign.store.get(unrelated.id) == unrelated
    reserve_submitting(manager, proposed)


@pytest.mark.parametrize("mode", ["disk", "memory", "unbound", "project"])
def test_scoped_preprocessing_is_temporary_conflict_checked_and_never_observable(tmp_path, monkeypatch, mode):
    from kkrunner import MemoryRunStore
    from kkrunner.files import availability
    from kkrunner.projects import ProjectRepository
    from kkrunner.runs.conflicts import FileReservation

    disk, memory = RunStore(tmp_path / "runs"), MemoryRunStore()
    tracked = RunManager(disk)
    save = {
        "disk": lambda: RunManager(disk, conflict_stores=(RunStore(disk.directory),)),
        "memory": lambda: RunManager(memory, conflict_stores=(disk,)),
        "unbound": lambda: RunManager(conflict_stores=(disk,)),
        "project": lambda: RunManager(project_repository=ProjectRepository(tmp_path / "projects", run_store=disk)),
    }[mode]()
    other = RunManager(RunStore(tmp_path / "independent"))
    from kkrunner.files import FileMapping, FileEntry
    from dataclasses import replace
    local = tmp_path / "project[1]"
    local.mkdir()
    plan = FileManifest.from_declarations(directory=local, input_files=(FileSpec("input[1]", kind="file", write=True),
        FileSpec("*.aux", kind="pattern", write=True)), output_file="stdout[1].log",
        input_file="read.inp", output_files=("future.out",), cache_files=("future.cache",))
    reader = RunRecord.new(store=other.store, directory=local, files=FileManifest.from_declarations(
        directory=local, input_file="input[1]"))
    scope_plan = replace(plan, input_declarations=(*plan.inputs, FileEntry(remote_path="/work/remote", write=True)))
    abandoned = tracked.reserve(RunRecord.new(directory=tmp_path, files=plan))
    assert save.conflicts(reader) == (abandoned,)
    with pytest.raises(DuplicateSubmissionError):
        with save.preprocessing_reservation(scope_plan, local_root=local):
            pytest.fail("Conflicting preprocessing must not enter")
    assert disk.get(abandoned.id) == abandoned
    settled, = tracked.refresh((abandoned,))
    assert settled.file_state == RunFileState.FAILED
    monkeypatch.setattr(availability, "sync_file_data",
                        lambda *a: pytest.fail("Reservation synchronized files"))
    for fails in (False, True):
        from contextlib import nullcontext
        with pytest.raises(ValueError, match="bad input") if fails else nullcontext():
            with save.preprocessing_reservation(scope_plan, local_root=local):
                scope, = other.conflicts(reader)
                assert isinstance(scope, FileReservation)
                for path, expected in ((local / "read.inp", True), (local / "stdout[1].log", True),
                        (local / "future.out", False), (local / "future.cache", False),
                        (local / "one.aux", True), (tmp_path / "project1/one.aux", False)):
                    candidate = RunRecord.new(directory=local, files=FileManifest.from_declarations(
                        directory=local, output_file=path))
                    assert bool(other.conflicts(candidate)) is expected
                assert disk.runs() == (settled,) and not memory.runs() and not other.store.runs()
                assert save.file_reference_records() == (settled,)
                if save.store is not None:
                    assert save.refresh() == ()
                with pytest.raises(DuplicateSubmissionError):
                    reserve_submitting(other, reader)
                with pytest.raises(DuplicateSubmissionError):
                    with other.preprocessing_reservation(plan):
                        pytest.fail("Conflicting save-only operation entered")
                for name in ("input[1]", "stdout[1].log", "one.aux"):
                    (local / name).write_text(name)
                if fails:
                    raise ValueError("bad input")
        assert not other.conflicts(reader)
    assert (local / "input[1]").read_text() == "input[1]"
    assert disk.runs() == (settled,) and not memory.runs()
    if mode in ("disk", "memory"):
        from contextlib import contextmanager
        original = save.store.submission_lock

        @contextmanager
        def interrupted():
            with original():
                yield
            raise KeyboardInterrupt("activation interrupted")

        with monkeypatch.context() as patch:
            patch.setattr(save.store, "submission_lock", interrupted)
            with pytest.raises(KeyboardInterrupt, match="activation interrupted"):
                with save.preprocessing_reservation(scope_plan, local_root=local):
                    pytest.fail("Activation did not complete")
        assert not other.conflicts(reader)
        assert disk.runs() == (settled,) and not memory.runs()
    reserve_submitting(other, reader)
