"""Client preprocessing owns its reservation before generating input files."""

from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting, forbidden, released_call
from tests._helpers import execution_configuration, configured_run

import kkrunner.client.file_session as file_session_module
import sys

import pytest


from kkrunner.execution import ExecutionStatus
from kkrunner import RunFileState
from kkrunner import ExecutionSpec, RunManager, RunState, RunStore, FileSpec

from kkrunner.runs import DuplicateSubmissionError
from kkrunner.runs.base import FailurePhase
from kkrunner.files import FileManifest


@pytest.mark.parametrize("stage", ["callback", "staging", "flush", "cancelled", "before_save", "after_save", "error_save", "cancel_save", "cancel_error_save", "remote_close", "remote_cancel"])
def test_failed_preparation_never_submits_and_releases_confirmed_reservation(tmp_path, monkeypatch, stage):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    import asyncio

    from types import SimpleNamespace
    from unittest.mock import Mock
    from kkrunner import MemoryRunStore
    from kkrunner.targets import SshTarget
    from kkrunner.files import FileMapping

    remote = stage.startswith("remote_")
    store = MemoryRunStore() if remote else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    output = SimpleNamespace(name=str(tmp_path / "out"), flush=Mock(), close=Mock()) if remote or stage == "flush" else "out"
    spec = ExecutionSpec.from_declarations(("true",), directory=tmp_path, output_file=output,
        error_file=output if stage == "flush" else None, input_files=(FileSpec("generated.inp", write=True),),
        mapping=FileMapping(tmp_path, "/remote") if remote else FileMapping())
    error = {"callback": ValueError, "after_save": KeyboardInterrupt,
             "error_save": RuntimeError, "cancel_save": asyncio.CancelledError}.get(stage, OSError)("preparation interrupted")
    entered, release = Event(), Event()

    def fail(*args, **kwargs):
        raise error

    unexpected = forbidden("Failed preparation reached native execution")

    save = store.save
    def interrupted(record, **kwargs):
        if stage == "before_save":
            raise error
        saved = save(record, **kwargs)
        if stage in ("after_save", "error_save"):
            raise error
        entered.set()
        assert release.wait(5)
        if stage == "cancel_error_save":
            raise error
        return saved

    saving = stage.endswith("save")
    cancelled = stage in ("cancelled", "remote_cancel") or stage.startswith("cancel_")
    run = configured_run(execution_configuration("direct" if stage == "flush" else "kkrunner",
        target=SshTarget("cluster") if remote else None), spec, tracked=manager,
        detached=True if remote else None, preprocess=unexpected if saving else fail if stage == "callback" else None)
    if remote:
        output.close.side_effect = run.cancel if cancelled else error
        monkeypatch.setattr(file_session_module, "prepare_submission",
            lambda record, **kwargs: ({"directory": record.execution.directory.target}, record.files))
    else:
        monkeypatch.setattr(file_session_module, "_flush_declared_handles" if stage == "flush" else "prepare_submission",
                            unexpected if saving else fail)
    monkeypatch.setattr(run, "_send_submission", unexpected)
    if saving:
        monkeypatch.setattr(store, "save", interrupted)
    if stage == "cancelled":
        monkeypatch.setattr("kkrunner.runs.run._close_distinct", lambda _: manager.attach(run.id).cancel())
    if stage.startswith("cancel_"):
        with ThreadPoolExecutor(max_workers=1) as pool:
            with released_call(pool, release.set, run.run) as pending:
                assert entered.wait(5)
                run.cancel()
                assert not pending.done()
            with pytest.raises(asyncio.CancelledError) as caught:
                pending.result(timeout=5)
            if stage == "cancel_error_save":
                assert caught.value.__cause__ is error
    else:
        with pytest.raises(asyncio.CancelledError if stage == "remote_cancel" else type(error)) as caught:
            if remote:
                run.submit(validate_inputs=unexpected)
            else:
                run.run()
        if stage != "remote_cancel":
            assert caught.value is error
    record = run.record
    assert (record.state, record.file_state) == ((RunState.CANCELLED, RunFileState.DONE)
                                                if cancelled else (RunState.NEW, RunFileState.FAILED))
    assert record.file_failure_phase == (None if cancelled else FailurePhase.FILES)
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
    assert not manager.conflicts(RunRecord.new(directory=record.execution.directory, target=record.execution.target,
                                               files=record.files if remote else spec.files))
    if remote or stage == "flush":
        run.close()
        run.close()
        output.close.assert_called_once_with()
    assert run._preprocess is None
    with store.observation_lock(record):
        pass


@pytest.mark.parametrize("mode, cancelled", [
    ("disk", False), ("memory", False), ("unbound", False),
    ("project", False), ("memory-owner", False), ("disk", True),
])
def test_preprocessing_recovery_and_scoped_reservations(tmp_path, monkeypatch, mode, cancelled):
    from kkrunner import MemoryRunStore, ProcessingPending
    from kkrunner.files import availability
    from kkrunner.projects import ProjectRepository
    from kkrunner.runs.conflicts import FileReservation

    disk, memory = RunStore(tmp_path / "runs"), MemoryRunStore()
    owner = memory if mode == "memory-owner" else disk
    tracked = RunManager(owner)
    save = {
        "memory-owner": lambda: RunManager(disk, conflict_stores=(memory,)),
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
    record = RunRecord.new(store=owner, directory=local, files=plan)
    foreign = RunManager(MemoryRunStore())
    unrelated = foreign.store.save(RunRecord.new(directory=local, run_id=record.id))
    proposed = RunRecord.new(directory=local, files=plan)
    output = local / "stdout[1].log"
    output.write_text("preexisting")
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions",
                        lambda *_: pytest.fail("No producer was launched"))
    with owner.observation_lock(record):
        snapshot = abandoned = tracked.reserve(record)
        if cancelled:
            abandoned = abandoned.update_native(ExecutionStatus(RunState.CANCELLED))
        assert foreign.refresh((abandoned,)) == (abandoned,)
        assert save.conflicts(reader) == (abandoned,)
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(tracked, proposed)
        with pytest.raises(DuplicateSubmissionError):
            with save.preprocessing_reservation(scope_plan, local_root=local):
                pytest.fail("Conflicting preprocessing must not enter")
        with pytest.raises(RuntimeError, match="live client"):
            tracked.collect_files(abandoned)
    assert owner.get(record.id) == abandoned
    if cancelled:
        with pytest.raises(ProcessingPending, match="requires refresh"):
            tracked.attach(abandoned).wait()
        assert owner.get(record.id) == abandoned
    settled, = tracked.refresh((snapshot,))
    assert (settled.state, settled.file_state, settled.file_failure_phase) == (
        (RunState.CANCELLED, RunFileState.DONE, None) if cancelled else
        (RunState.NEW, RunFileState.FAILED, FailurePhase.FILES))
    assert settled.execution.backend_id is None and not settled.is_active
    assert settled.files.outputs.stdout.availability_state == "skipped"
    assert settled.files.outputs.captured_at is None and output.read_text() == "preexisting"
    if cancelled:
        assert tracked.attach(settled).wait().state == RunState.CANCELLED
    else:
        with pytest.raises(RuntimeError, match="preprocessing was interrupted"):
            tracked.attach(settled).wait()
    assert not tracked.conflicts(proposed)

    def assert_history():
        assert owner.runs() == (settled,)
        assert not (disk if owner is memory else memory).runs() and not other.store.runs()
        assert foreign.store.get(unrelated.id) == unrelated
    from kkrunner.files import versions
    monkeypatch.setattr(versions, "observe_file_contents",
                        lambda *a, **k: pytest.fail("Reservation observed file contents"))
    for fails in ((False, True) if mode == "disk" and not cancelled else (False,)):
        from contextlib import nullcontext
        with pytest.raises(ValueError, match="bad input") if fails else nullcontext():
            with save.preprocessing_reservation(scope_plan, local_root=local):
                scope, = other.conflicts(reader)
                assert isinstance(scope, FileReservation)
                if not fails:
                    for path, expected in ((local / "read.inp", True), (local / "stdout[1].log", True),
                            (local / "future.out", False), (local / "future.cache", False),
                            (local / "one.aux", True), (tmp_path / "project1/one.aux", False)):
                        candidate = RunRecord.new(directory=local, files=FileManifest.from_declarations(
                            directory=local, output_file=path))
                        assert bool(other.conflicts(candidate)) is expected
                assert_history()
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
    assert_history()
    if mode in ("disk", "memory", "memory-owner"):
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
        assert_history()
    reserve_submitting(other, reader)
