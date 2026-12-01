"""Client preprocessing owns its reservation before generating input files."""

from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from tests._helpers import execution_configuration, configured_run

import kkrunner.client.file_session as file_session_module
from kkrunner import FilePlan
import sys
from pathlib import Path
from dataclasses import replace

import pytest

from ._helpers import save_snapshot

from kkrunner.execution import ExecutionStatus
from kkrunner import RunFileState
from kkrunner import ExecutionSpec, RunManager, RunState, RunStore, FileSpec

from kkrunner.runs import DuplicateSubmissionError
from kkrunner.runs.base import FailurePhase
from kkrunner.files import FileManifest


def test_preprocessing_reserves_generated_input_before_writing(tmp_path):
    store = tmp_path / "runs"
    manager = RunManager(RunStore(store))
    other = RunManager(RunStore(store))
    input_file = tmp_path / "generated.inp"
    client = execution_configuration()
    spec = ExecutionSpec(
        (sys.executable, "-c", "from pathlib import Path; print(Path('generated.inp').read_text())"),
        file_plan=FilePlan(directory=tmp_path, input_file=FileSpec(input_file, write=True), output_file="out"),
    )
    competitor_spec = replace(spec, file_plan=replace(spec.file_plan, output_file="other.out", input_file=input_file))
    competitor = configured_run(client, competitor_spec, tracked=other)

    def preprocess():
        assert run.file_state == RunFileState.PREPROCESSING
        assert run.record.file_state == RunFileState.PREPROCESSING
        assert other.refresh((run.record,))[0].file_state == RunFileState.PREPROCESSING
        assert not input_file.exists()
        with pytest.raises(DuplicateSubmissionError):
            competitor.run()
        input_file.write_text("generated")

    run = configured_run(client, spec, tracked=manager, preprocess=preprocess)
    assert not input_file.exists()
    run.run()
    assert run.state == RunState.FINISHED
    assert (tmp_path / "out").read_text().strip() == "generated"
    assert manager.store.get(run.id).files.input.write


@pytest.mark.parametrize("tracked", [False, True])
def test_preprocessing_failure_never_submits_and_releases_reservation(tmp_path, tracked, monkeypatch):
    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else None
    client = execution_configuration()
    spec = ExecutionSpec(
        (sys.executable, "-c", "pass"),
        file_plan=FilePlan(
        directory=tmp_path,
        output_file="out",
        input_files=(FileSpec("generated.inp", write=True),),
    ),
    )

    def preprocess():
        raise ValueError("invalid input")

    run = configured_run(client, spec, tracked=manager if tracked else False, preprocess=preprocess)

    with monkeypatch.context() as patch:
        patch.setattr(file_session_module, "prepare_submission", lambda *a, **k: pytest.fail("Preprocessing failure must not stage files"))
        with pytest.raises(ValueError, match="invalid input"):
            run.run()
    assert run.backend_id is None
    assert run.refresh() == RunState.NEW
    assert run.file_state == RunFileState.FAILED
    assert run.record.file_failure_phase == FailurePhase.PREPROCESSING
    assert run.record.file_message == "invalid input"
    assert run.record.message is None
    if tracked:
        record = manager.store.get(run.id)
        assert record.file_state == RunFileState.FAILED
        assert record.file_failure_phase == FailurePhase.PREPROCESSING
        assert record.files.outputs.captured_at is None
        assert record.files.outputs.stdout.availability_state == "skipped"
    assert not (tmp_path / "out").exists()
    replacement = configured_run(client, replace(spec, file_plan=replace(spec.file_plan, input_files=())), tracked=manager if tracked else False)
    replacement.run()
    assert replacement.state == RunState.FINISHED


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("error_type", [OSError, KeyboardInterrupt])
def test_interrupted_reservation_adopts_only_confirmed_history(tmp_path, monkeypatch, committed, error_type):
    from kkrunner import Run

    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    failure = error_type("reservation interrupted")

    def unexpected(*args, **kwargs):
        pytest.fail("A failed reservation cannot preprocess, stage or submit")

    run = Run.create(
        ExecutionSpec(("unused",), file_plan=FilePlan(directory=tmp_path, output_file="out")),
        backend="kkrunner", tracked=manager, preprocess=unexpected,
    )
    save = store.save

    def interrupted(record):
        if committed:
            save(record)
        raise failure

    with monkeypatch.context() as patch:
        patch.setattr(store, "save", interrupted)
        patch.setattr(file_session_module, "prepare_submission", unexpected)
        patch.setattr(run, "_submit_native", unexpected)
        with pytest.raises(error_type) as caught:
            run.submit()
    assert caught.value is failure
    assert run.state is RunState.NEW
    assert run.file_state is RunFileState.FAILED
    assert run.record.file_failure_phase is FailurePhase.PREPROCESSING
    assert run.backend_id is None
    if committed:
        assert store.get(run.id) == run.record
        assert run.record.store is store
        assert not store.runs(active=True)
    else:
        assert not store.runs()
        assert run.record.store is None
    with store.observation_lock(run.record):
        pass


@pytest.mark.parametrize("cancelled", [False, True])
def test_orphan_preprocessing_is_recovered_without_backend_query(tmp_path, monkeypatch, cancelled):
    from kkrunner.execution import ExecutionStatus

    manager = RunManager(RunStore(tmp_path / "runs"))
    files = FileManifest.from_plan(FilePlan(directory=tmp_path, output_file="out"))
    record = RunRecord.new(store=manager.store, directory=tmp_path, files=files)
    output = tmp_path / "out"
    output.write_text("preexisting")
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions",
                        lambda *_: pytest.fail("No producer was launched"))
    with manager.store.observation_lock(record):
        reserved = manager.reserve(record)
        if cancelled:
            reserved = reserved.update_native(ExecutionStatus(RunState.CANCELLED))
        assert manager.refresh((reserved,))[0].file_state == RunFileState.PREPROCESSING
    if cancelled:
        from kkrunner import ProcessingPending

        with pytest.raises(ProcessingPending, match="requires refresh"):
            manager.attach(reserved).wait()
        assert manager.store.get(record.id) == reserved
    recovered, = manager.refresh((reserved,))
    assert recovered == manager.store.get(record.id)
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


def test_memory_preprocessing_conflicts_with_disk_without_disk_history(tmp_path):
    from kkrunner import MemoryRunStore

    disk = RunStore(tmp_path / "runs")
    memory = MemoryRunStore()
    ephemeral = RunManager(memory, conflict_stores=(disk,))
    disk_manager = RunManager(disk, conflict_stores=(memory,))
    spec = ExecutionSpec(
        (sys.executable, "-c", "pass"),
        file_plan=FilePlan(directory=tmp_path, output_file="out", input_files=(FileSpec("input", write=True),)),
    )
    client = execution_configuration()
    competitor = configured_run(client, replace(spec, file_plan=replace(spec.file_plan, input_files=())), tracked=disk_manager)

    def preprocess():
        assert run.record.store is memory
        assert run.file_state == RunFileState.PREPROCESSING
        assert not disk.runs()
        with pytest.raises(DuplicateSubmissionError):
            competitor.run()

    run = configured_run(client, spec, tracked=ephemeral, preprocess=preprocess)
    run.run()
    assert run.state == RunState.FINISHED
    assert not disk.runs()
    assert memory.get(run.id).state == RunState.FINISHED


@pytest.mark.parametrize("memory_manager", [False, True])
def test_save_only_reservation_is_memory_only(tmp_path, memory_manager):
    from kkrunner import MemoryRunStore

    disk = RunStore(tmp_path / "runs")
    memory = MemoryRunStore()
    save = RunManager(memory, conflict_stores=(disk,)) if memory_manager else RunManager(disk)
    other = RunManager(RunStore(tmp_path / "independent"))
    spec = ExecutionSpec(
        argv=(),
        file_plan=FilePlan(directory=tmp_path, input_files=(FileSpec("input", write=True),)),
    )
    reader = RunRecord.new(store=other.store, directory=tmp_path, files=FileManifest.from_plan(
        ExecutionSpec(argv=(), file_plan=FilePlan(directory=tmp_path, input_file="input")).file_plan))
    with save.preprocessing_reservation(spec.file_plan):
        assert not memory.runs()
        assert not disk.runs()
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(other, reader)
        with pytest.raises(DuplicateSubmissionError):
            with other.preprocessing_reservation(spec.file_plan):
                pytest.fail("Conflicting save-only operation entered")
        (tmp_path / "input").write_text("prepared")
    assert not other.conflicts(reader)
    assert not memory.runs()
    assert not disk.runs()
    with pytest.raises(ValueError, match="bad input"):
        with save.preprocessing_reservation(spec.file_plan):
            raise ValueError("bad input")
    assert not other.conflicts(reader)
    reserve_submitting(other, reader)


def test_staging_of_preprocessed_run_does_not_appear_as_native_submission(tmp_path, monkeypatch):
    manager = RunManager(RunStore(tmp_path / "runs"))
    other = RunManager(RunStore(tmp_path / "runs"))
    run = configured_run(execution_configuration(), ExecutionSpec(
        (sys.executable, "-c", "pass"),
        file_plan=FilePlan(directory=tmp_path, input_files=(FileSpec("input", write=True),)),
    ), tracked=manager, preprocess=lambda: (tmp_path / "input").write_text("prepared"))
    prepare = file_session_module.prepare_submission

    def observe(endpoint, manifest, directory, **kwargs):
        assert manifest == run.record.files
        assert run.record.file_state == RunFileState.PREPROCESSING
        assert other.refresh((run.record,))[0].file_state == RunFileState.PREPROCESSING
        return prepare(endpoint, manifest, directory, **kwargs)

    monkeypatch.setattr(file_session_module, "prepare_submission", observe)
    run.run()
    assert run.state == RunState.FINISHED


def test_save_only_is_not_an_observable_run(tmp_path):
    from kkrunner import MemoryRunStore
    from kkrunner.runs.conflicts import FileReservation
    manager = RunManager(MemoryRunStore())
    spec = ExecutionSpec(
        argv=(),
        file_plan=FilePlan(directory=tmp_path, input_files=(FileSpec("input", write=True),)),
    )
    proposed = RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest.from_plan(spec.file_plan))
    with manager.preprocessing_reservation(spec.file_plan):
        active, = manager.conflicts(proposed)
        assert isinstance(active, FileReservation)
        assert manager.refresh() == ()
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(manager, proposed)
    assert not manager.conflicts(proposed)


@pytest.mark.parametrize("memory", [False, True])
def test_live_preprocessing_cannot_be_manually_overridden(tmp_path, memory):
    from kkrunner import MemoryRunStore
    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    spec = ExecutionSpec(
        argv=(),
        file_plan=FilePlan(directory=tmp_path, input_files=(FileSpec("input", write=True),)),
    )
    record = RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest.from_plan(spec.file_plan))
    proposed = RunRecord.new(store=manager.store, directory=tmp_path, files=record.files)
    with store.observation_lock(record):
        reserved = manager.reserve(record)
        with pytest.raises(RuntimeError, match="live client"):
            manager.forget(reserved, force=True)
        assert manager.conflicts(proposed) == (reserved,)
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(manager, proposed)
        with pytest.raises(RuntimeError, match="live client"):
            manager.collect_files(reserved)
        assert manager.conflicts(proposed) == (reserved,)
    recovered, = manager.refresh((reserved,))
    assert recovered.state == RunState.NEW
    assert recovered.file_state == RunFileState.FAILED
    assert recovered.file_failure_phase == FailurePhase.PREPROCESSING
    assert not manager.conflicts(proposed)
    reserve_submitting(manager, proposed)


def test_scoped_save_does_not_accumulate_history_or_locks(tmp_path):
    from kkrunner import MemoryRunStore
    store = MemoryRunStore()
    manager = RunManager(store)
    spec = ExecutionSpec(
        argv=(),
        file_plan=FilePlan(directory=tmp_path, input_files=(FileSpec("input", write=True),)),
    )
    proposed = RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest.from_plan(spec.file_plan))
    for _ in range(10):
        with manager.preprocessing_reservation(spec.file_plan):
            assert not store.runs()
            (active,) = manager.conflicts(proposed)
        assert not manager.conflicts(proposed)
        assert active not in manager.conflicts(proposed)
    assert not store.runs()


def test_staging_failure_is_preprocessing_even_without_callback(tmp_path, monkeypatch):
    manager = RunManager(RunStore(tmp_path / "runs"))
    run = configured_run(execution_configuration(), ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=tmp_path)), tracked=manager)

    def reject(endpoint, manifest, directory, **kwargs):
        assert manifest == run.record.files
        assert run.record.file_state == RunFileState.PREPROCESSING
        raise OSError("staging failed")
    monkeypatch.setattr(file_session_module, "prepare_submission", reject)
    with pytest.raises(OSError, match="staging failed"):
        run.run()
    assert run.record.file_failure_phase == FailurePhase.PREPROCESSING


def test_backend_terminal_observation_cannot_finish_live_run(tmp_path):
    from kkrunner.execution import ExecutionStatus
    from kkrunner.backends import SupervisedBackend

    manager = RunManager(RunStore(tmp_path / "runs"))
    client = execution_configuration(SupervisedBackend)
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, target=client.target,
                                backend=client.backend))
    active = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                                execution=record.execution.submitted("job"))
    with manager.store.observation_lock(active):
        ended = active.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
        assert ended.state == RunState.FINISHED
        assert ended.file_state == RunFileState.DISCOVERING
        assert ended.is_active
        assert ended.files == active.files
        assert active.update_native(ExecutionStatus(RunState.CANCELLED)) == ended
        assert manager.store.get(active.id) == ended


def test_writable_input_aliases_merge_and_stream_flush_is_reserved(tmp_path):
    with (tmp_path / "input").open("w+") as handle:
        spec = ExecutionSpec(
            argv=(),
            file_plan=FilePlan(
            directory=tmp_path,
            input_file=handle,
            stdin=handle,
            input_files=(FileSpec("input", write=True),),
        ),
        )
        manifest = FileManifest.from_plan(spec.file_plan)
        assert len(manifest.inputs) == 1
        assert manifest.inputs[0] is manifest.input
        assert manifest.input is manifest.stdin
        assert manifest.input.write is True
        assert manifest.stdin.write is True
        ordinary = FileManifest.from_plan(replace(spec.file_plan, input_files=()))
        assert ordinary.input.write is True


@pytest.mark.parametrize("role", ["input_file", "stdin", "output_file", "error_file"])
def test_rejected_run_does_not_flush_or_close_borrowed_file(tmp_path, role):
    path = tmp_path / "shared"
    path.write_text("original")
    manager = RunManager(RunStore(tmp_path / "runs"))
    reserved = RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest.from_plan(
        ExecutionSpec(argv=(), file_plan=FilePlan(directory=tmp_path, input_file="shared")).file_plan))
    with path.open("r+") as stream:
        stream.write("buffered")
        with manager.store.observation_lock(reserved):
            reserved = manager.reserve(reserved)
            run = configured_run(execution_configuration(), ExecutionSpec(
                argv=(sys.executable, "-c", "pass"),
                file_plan=FilePlan(directory=tmp_path, **{role: stream}),
            ), tracked=manager)
            assert path.read_text() == "original"
            with pytest.raises(DuplicateSubmissionError):
                run.run()
            run.close()
            assert not stream.closed
            assert path.read_text() == "original"
        save_snapshot(reserved, state=RunState.FAILED, file_state=RunFileState.DONE)


def test_unbound_project_manager_can_reserve_save_only_files(tmp_path):
    from kkrunner.projects import ProjectRepository

    store = RunStore(tmp_path / "runs")
    manager = RunManager(project_repository=ProjectRepository(tmp_path / "projects", run_store=store))
    spec = ExecutionSpec(
        argv=(),
        file_plan=FilePlan(directory=tmp_path, input_files=(FileSpec("input", write=True),)),
    )
    with manager.preprocessing_reservation(spec.file_plan):
        assert not store.runs()
        (tmp_path / "input").write_text("prepared")
    assert not store.runs()



def test_save_only_without_default_store_respects_conflict_store(tmp_path):
    disk = RunStore(tmp_path / "runs")
    tracked = RunManager(disk)
    save = RunManager(conflict_stores=(disk,))
    spec = ExecutionSpec(
        argv=(),
        file_plan=FilePlan(directory=tmp_path, input_files=(FileSpec("input", write=True),)),
    )
    proposed = RunRecord.new(store=save.store, directory=tmp_path, files=FileManifest.from_plan(spec.file_plan))
    active = reserve_submitting(tracked, RunRecord.new(store=tracked.store, directory=tmp_path, files=proposed.files))
    assert save.conflicts(proposed) == (active,)
    bound = RunRecord.new(store=tracked.store, directory=tmp_path, files=proposed.files)
    assert RunManager().conflicts(bound) == (active,)
    with pytest.raises(DuplicateSubmissionError):
        with save.preprocessing_reservation(spec.file_plan):
            pytest.fail("Conflicting preprocessing must not be entered")
    save_snapshot(active, state=RunState.FAILED, file_state=RunFileState.DONE)
    with save.preprocessing_reservation(spec.file_plan):
        assert len(save.conflicts(proposed)) == 1
        (tmp_path / "input").write_text("prepared")
    assert not save.conflicts(proposed)
    assert (tmp_path / "input").read_text() == "prepared"
    assert len(disk.runs()) == 1


def test_save_only_does_not_recover_conflicting_abandoned_preprocessing(tmp_path):
    from kkrunner import MemoryRunStore

    disk = RunStore(tmp_path / "runs")
    save = RunManager(MemoryRunStore(), conflict_stores=(disk,))
    persistent = RunManager(disk)
    spec = ExecutionSpec(
        argv=(),
        file_plan=FilePlan(directory=tmp_path, input_files=(FileSpec("input", write=True),)),
    )
    abandoned = persistent.reserve(RunRecord.new(store=persistent.store,
        directory=tmp_path, files=FileManifest.from_plan(spec.file_plan),
    ))

    with pytest.raises(DuplicateSubmissionError):
        with save.preprocessing_reservation(spec.file_plan):
            pytest.fail("Conflicting preprocessing must not be entered")
    assert disk.get(abandoned.id) == abandoned
    assert not save.store.runs()
    assert persistent.refresh((abandoned,))[0].file_state == RunFileState.FAILED
    with save.preprocessing_reservation(spec.file_plan):
        (tmp_path / "input").write_text("prepared")



def test_untracked_preprocessing_does_not_create_run_history(tmp_path):
    source = tmp_path / "input.txt"
    output = tmp_path / "out.txt"
    spec = ExecutionSpec(
        (sys.executable, "-c", "from pathlib import Path; print(Path('input.txt').read_text())"),
        file_plan=FilePlan(directory=tmp_path, input_files=(FileSpec("input.txt", write=True),), output_file=output),
    )
    run = configured_run(execution_configuration(), spec, preprocess=lambda: source.write_text("prepared"))
    assert run.record.store is None
    assert run.run().return_code == 0
    assert output.read_text().strip() == "prepared"
    assert run.record.store is None
    assert run.record.file_state == RunFileState.DONE
    assert run.record.state == RunState.FINISHED


def test_save_only_reservation_does_not_synchronize_files(tmp_path, monkeypatch):
    from kkrunner import MemoryRunStore
    from kkrunner.files import availability

    manager = RunManager(MemoryRunStore())
    spec = ExecutionSpec(
        argv=(),
        file_plan=FilePlan(
        directory=tmp_path,
        input_file=FileSpec("input[1]", write=True),
        output_file="stdout[1].log",
        output_files=(FileSpec("*.aux", kind="pattern", write=True),),
    ),
    )
    monkeypatch.setattr(availability, "sync_file_data",
                        lambda path: pytest.fail(f"Reservation synchronized {path}"))
    with manager.preprocessing_reservation(spec.file_plan):
        for name in ("input[1]", "stdout[1].log", "one.aux"):
            (tmp_path / name).write_text(name)
    assert not manager.store.runs()
    assert (tmp_path / "input[1]").read_text() == "input[1]"


def test_file_reference_scope_excludes_temporary_reservations_and_deduplicates_stores(tmp_path):
    disk = RunStore(tmp_path / "runs")
    peer = RunStore(disk.directory)
    manager = RunManager(disk, conflict_stores=(peer,))
    saved = RunRecord.new(store=manager.store, directory=tmp_path)
    disk.save(saved)
    spec = ExecutionSpec(
        argv=(),
        file_plan=FilePlan(directory=tmp_path, input_files=(FileSpec("input", write=True),)),
    )
    with RunManager().preprocessing_reservation(spec.file_plan):
        records = manager.file_reference_records()
        assert records == (saved,)
        assert len(disk.runs()) == 1
    assert tuple(record.id for record in manager.file_reference_records()) == (saved.id,)


def test_untracked_completion_keeps_one_record_without_registering(tmp_path, monkeypatch):
    from kkrunner import MemoryRunStore

    def unexpected(*args, **kwargs):
        pytest.fail("Untracked execution must not access any store")

    monkeypatch.setattr(MemoryRunStore, "save", unexpected)
    monkeypatch.setattr(RunStore, "save", unexpected)
    monkeypatch.setattr(RunManager, "get_default", unexpected)
    def preprocess():
        assert run.record.file_state == run.file_state == RunFileState.PREPROCESSING
        assert run.record.store is None

    def process(outcome):
        assert run.record.file_state == run.file_state == RunFileState.POSTPROCESSING
        return outcome.return_code

    run = configured_run(execution_configuration(), 
        ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=tmp_path)),
        preprocess=preprocess, process_result=process,
    )
    identity = run.id
    assert run.run() == 0
    assert run.record.id == identity
    assert run.record.store is None
    assert run.record.state == RunState.FINISHED
    assert run.record.file_state == RunFileState.POSTPROCESSED


def test_rejected_tracked_submission_remains_a_local_record(tmp_path, monkeypatch):
    manager = RunManager(RunStore(tmp_path / "runs"))
    spec = ExecutionSpec(
        (sys.executable, "-c", "pass"),
        file_plan=FilePlan(directory=tmp_path, output_file="out"),
    )
    existing = reserve_submitting(manager, RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest.from_plan(spec.file_plan)))
    run = configured_run(execution_configuration(), spec, tracked=manager)
    monkeypatch.setattr(manager, "refresh", lambda *_: pytest.fail("Submission must not refresh conflicts"))
    with pytest.raises(DuplicateSubmissionError):
        run.run()
    assert run.record.store is None
    assert run.record.state == RunState.NEW
    assert run.record.file_state == RunFileState.FAILED
    assert run.record.file_failure_phase == FailurePhase.PREPROCESSING
    assert manager.store.runs() == (existing,)


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("during_callback", [False, True])
def test_processing_rejects_changed_captured_output(tmp_path, monkeypatch, tracked, during_callback):
    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else False
    output = tmp_path / "out"
    spec = ExecutionSpec(
        (sys.executable, "-c", "print('original')"),
        file_plan=FilePlan(directory=tmp_path, output_file=output),
    )

    def process(outcome):
        assert during_callback, "Processor must not receive changed captured output"
        assert outcome.output_file == str(output)
        assert output.read_text() == "original\n"
        output.write_text("changed by processor")
        return outcome

    run = configured_run(execution_configuration(), spec, tracked=manager, process_result=process)
    if not during_callback:
        set_state = run._set_file_state

        def change_after_capture(file_state, **kwargs):
            record = set_state(file_state, **kwargs)
            if file_state == RunFileState.READY:
                output.write_text("changed after capture")
            return record

        monkeypatch.setattr(run, "_set_file_state", change_after_capture)
    exception, message = ((RuntimeError, "changed during postprocessing") if during_callback
                          else (ValueError, "unchanged captured artifacts"))
    with pytest.raises(exception, match=message):
        run.run()
    assert run.file_state == RunFileState.FAILED
    assert run.record.file_failure_phase == FailurePhase.POSTPROCESSING
    assert run.record.state == RunState.FINISHED
    if tracked:
        assert manager.store.get(run.id) == run.record


@pytest.mark.parametrize("memory", [False, True])
def test_scoped_reservation_conflicts_and_releases_on_exception(tmp_path, memory):
    from kkrunner import MemoryRunStore

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    scoped = RunManager(conflict_stores=(store,))
    spec = ExecutionSpec(
        argv=(),
        file_plan=FilePlan(directory=tmp_path, input_files=(FileSpec("input", write=True),)),
    )
    proposed = RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest.from_plan(spec.file_plan))
    active = reserve_submitting(manager, proposed)
    with pytest.raises(DuplicateSubmissionError):
        with scoped.preprocessing_reservation(spec.file_plan):
            pytest.fail("Conflicting preprocessing reservation entered")
    manager.forget(active, force=True)
    with pytest.raises(RuntimeError, match="preprocessing failed"):
        with scoped.preprocessing_reservation(spec.file_plan):
            with pytest.raises(DuplicateSubmissionError):
                reserve_submitting(manager, proposed)
            raise RuntimeError("preprocessing failed")
    assert not store.runs()
    assert reserve_submitting(manager, proposed).store is store


@pytest.mark.parametrize("tracked", ["none", "memory", "disk"])
def test_application_files_outlive_run(tmp_path, tracked):
    from kkrunner import MemoryRunStore
    manager = (False if tracked == "none" else
               RunManager(MemoryRunStore() if tracked == "memory" else RunStore(tmp_path / "runs")))
    output = tmp_path / "out"
    run = configured_run(execution_configuration(), 
        ExecutionSpec(
            (sys.executable, "-c", "print('result')"),
            file_plan=FilePlan(directory=tmp_path, output_file=output),
        ),
        tracked=manager,
        process_result=lambda outcome: outcome.output_file,
    )
    result_path = run.run()
    run.close()
    assert Path(result_path).read_text().strip() == "result"
    assert run.file_state == RunFileState.POSTPROCESSED
    output.unlink()  # The application decides when its files are no longer needed.


@pytest.mark.parametrize("outcome", ["success", "processing", "parser-error", "preprocessing-error"])
def test_completion_publishes_files_before_releasing_reservation(tmp_path, outcome):
    manager = RunManager(RunStore(tmp_path / "runs"))
    other = RunManager(RunStore(tmp_path / "runs"))
    spec = ExecutionSpec(
        (sys.executable, "-c", "print('result')"),
        file_plan=FilePlan(directory=tmp_path, output_file="out"),
    )
    proposed = RunRecord.new(store=other.store, directory=tmp_path, files=FileManifest.from_plan(spec.file_plan))
    seen = []

    def preprocess():
        current = manager.store.get(run.id)
        assert current.is_active
        assert other.conflicts(proposed) == (current,)
        if outcome == "preprocessing-error":
            raise ValueError("preprocessing error")

    def process(result):
        current = manager.store.get(run.id)
        assert current.is_active
        assert other.conflicts(proposed) == (current,)
        assert (tmp_path / "out").read_text().strip() == "result"
        if outcome == "parser-error":
            raise ValueError("parser error")
        return result

    def completed(result):
        current = manager.store.get(run.id)
        seen.append(current.file_state)

    run = configured_run(execution_configuration(), spec, tracked=manager, preprocess=preprocess,
        process_result=process if outcome in ("processing", "parser-error") else None,
        callback=completed,
    )
    if outcome.endswith("-error"):
        with pytest.raises(ValueError, match="error"):
            run.run()
    else:
        run.run()
    current = manager.store.get(run.id)
    assert current.file_state == (RunFileState.FAILED if outcome.endswith("-error") else
                                  RunFileState.POSTPROCESSED if outcome == "processing" else RunFileState.DONE)
    assert not other.conflicts(proposed)
    if outcome != "preprocessing-error":
        assert seen == [current.file_state]
        assert (tmp_path / "out").exists()


@pytest.mark.parametrize("memory", [False, True])
def test_scoped_reservation_released_on_activation_lock_exit_failure(tmp_path, monkeypatch, memory):
    from contextlib import contextmanager
    from kkrunner import MemoryRunStore

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    plan = FilePlan(directory=tmp_path, input_files=(FileSpec("input", write=True),))
    candidate = RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest.from_plan(plan))
    original = store.submission_lock

    @contextmanager
    def interrupted():
        with original():
            yield
        raise KeyboardInterrupt("activation interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(store, "submission_lock", interrupted)
        with pytest.raises(KeyboardInterrupt, match="activation interrupted"):
            with manager.preprocessing_reservation(plan):
                pytest.fail("Activation did not complete")

    assert not manager.conflicts(candidate)
    assert not store.runs()
    assert reserve_submitting(manager, candidate).store is store


@pytest.mark.parametrize("memory", [False, True])
def test_attach_transfers_file_ownership_only_on_success(tmp_path, monkeypatch, memory):
    from kkrunner import MemoryRunStore, Run
    from kkrunner.backends import SupervisedBackend

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    client = execution_configuration(SupervisedBackend)
    record = store.save(RunRecord.new(store=manager.store, directory=tmp_path, target=client.target,
                                           backend=client.backend))
    active = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                           execution=record.execution.submitted("job"))
    owner = store.observation_lock(active)

    def unexpected(*args, **kwargs):
        pytest.fail("Attachment must not query the backend")

    def interrupted(*args, **kwargs):
        assert not owner.acquire(blocking=False)
        raise KeyboardInterrupt("construction interrupted")

    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", unexpected)
    with monkeypatch.context() as patch:
        patch.setattr(Run, "__init__", interrupted)
        with pytest.raises(KeyboardInterrupt, match="construction interrupted"):
            manager.attach(active)
    attached = manager.attach(active)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(Run, "__init__", lambda *a, **k: pytest.fail("Files already owned"))
            with pytest.raises(RuntimeError, match="live client"):
                manager.attach(active)
    finally:
        attached.close()

    reopened = manager.attach(active)
    reopened.close()
