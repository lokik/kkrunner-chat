"""Run membership, cross-project reservations and administrative reassignment."""
from __future__ import annotations
from kkrunner.runs.records import RunRecord
from tests._helpers import execution_configuration, configured_run

from kkrunner.files import OutputFiles

from ._helpers import dated_id, save_snapshot
from kkrunner.execution import ExecutionStatus

from dataclasses import replace

import pytest

from tests._helpers import capture_output_fixture
from kkrunner import RunFileState
from kkrunner import RunState
from kkrunner.projects import ProjectRepository, ProjectRepositoryError
from kkrunner.runs.manager import RunManager, DuplicateSubmissionError
from kkrunner import RunStore, ExecutionSpec, Run
from tests._helpers import reserve_submitting
from kkrunner.projects.repository import ProjectDeleteError
from kkrunner.files import FileEntry, FileManifest
from kkrunner.backends import SupervisedBackend
import sys


def _run(store, directory, *, project_id, state=RunState.FINISHED):
    manager = RunManager(store)
    record = RunRecord.new(store=manager.store,
        directory=directory, project_id=project_id,
        metadata={"ase2sprkkr": {"task": "SCF"}},
    )
    record = store.save(record)
    return store.update(record, lambda current: replace(current, state=state, file_state=RunFileState.DONE if state.is_terminal else RunFileState.WAITING))


def test_move_running_and_completed_runs_preserves_live_status_updates(tmp_path):
    projects = ProjectRepository(tmp_path / "projects")
    first = projects.create("First")
    second = projects.create("Second")
    store = projects.run_store
    done = _run(store, tmp_path, project_id=first.id)
    running = _run(store, tmp_path, project_id=first.id, state=RunState.RUNNING)

    moved = projects.reassign_runs((done.id, running.id), second.id,
                                  expected_project_ids={done.id: first.id, running.id: first.id})
    for original, updated in zip((done, running), moved):
        assert updated.project_id == second.id
        assert (updated.id, updated.created_at, updated.execution, updated.files, updated.metadata) == (
            original.id, original.created_at, original.execution, original.files, original.metadata)
        assert store.get(updated.id) == updated
    assert store.get(running.id).state == RunState.RUNNING

    # A live monitor may hold a stale pre-move snapshot. Its lifecycle update
    # must merge the latest record without reverting the new project identity.
    completed = RunManager(store).collect_files(
        running.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    )
    assert completed.project_id == second.id
    assert completed.state == RunState.FINISHED
    assert store.get(running.id).project_id == second.id


def test_move_prevalidates_stale_selection_before_writing(tmp_path):
    projects = ProjectRepository(tmp_path / "projects")
    first = projects.create("First")
    second = projects.create("Second")
    store = projects.run_store
    done = _run(store, tmp_path, project_id=first.id)
    stale = _run(store, tmp_path, project_id=first.id)
    projects.reassign_runs((stale.id,), second.id)
    ids = (done.id, stale.id)
    with pytest.raises(ProjectRepositoryError, match="moved by another"):
        projects.reassign_runs(ids, None, expected_project_ids=dict.fromkeys(ids, first.id))
    assert store.get(done.id) == done
    assert store.get(stale.id).project_id == second.id


def test_move_prevalidates_missing_project_and_run_then_releases_lock(tmp_path):
    projects = ProjectRepository(tmp_path / "projects")
    first = projects.create("First")
    second = projects.create("Second")
    store = projects.run_store
    original = _run(store, tmp_path, project_id=first.id)

    with pytest.raises((FileNotFoundError, KeyError)):
        projects.reassign_runs((original.id,), "123456781234123412341234567890ab")
    assert store.get(original.id) == original
    with pytest.raises(FileNotFoundError):
        projects.reassign_runs((original.id, dated_id("missing")), second.id)
    assert store.get(original.id) == original
    moved, = projects.reassign_runs((original.id,), second.id)
    assert moved.project_id == second.id
    projects.reassign_runs((original.id,), None)
    assert store.get(original.id).project_id is None


def test_project_move_during_preprocessing_does_not_invalidate_submission(tmp_path):
    projects = ProjectRepository(tmp_path / "projects")
    first = projects.create("First")
    second = projects.create("Second")
    import sys

    from kkrunner import ExecutionSpec

    manager = RunManager(project_repository=projects)

    def preprocess():
        assert run.record.file_state == RunFileState.PREPROCESSING
        projects.reassign_runs((run.id,), second.id)

    run = configured_run(execution_configuration(), 
        ExecutionSpec.from_declarations((sys.executable, "-c", "pass"),directory=tmp_path),
        tracked=manager, project_id=first.id, preprocess=preprocess,
    )
    run.run()
    assert run.state == RunState.FINISHED
    assert projects.run_store.get(run.id).project_id == second.id


@pytest.mark.parametrize("fails", [False, True])
def test_project_move_during_result_processing_preserves_outcome(tmp_path, fails):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.runs import FailurePhase

    projects = ProjectRepository(tmp_path / "projects")
    first = projects.create("First")
    second = projects.create("Second")
    manager = RunManager(projects.run_store)
    output = tmp_path / "stdout"
    output.write_text("answer")
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, project_id=first.id, processing_required=True,
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(local_path=str(output)),), stdout_index=0)),
    ))
    pending = save_snapshot(
        record,
        state=RunState.FINISHED,
        file_state=RunFileState.POSTPROCESSING,
        return_code=0,
        execution=record.execution.submitted("native"),
        files=capture_output_fixture(record.files),
    )

    def process(outcome):
        projects.reassign_runs((pending.id,), second.id)
        if fails:
            raise ValueError("parser error")
        return "parsed"

    if fails:
        with pytest.raises(ValueError, match="parser error"):
            manager.retry_postprocessing(pending, process)
    else:
        assert manager.retry_postprocessing(pending, process) == "parsed"
    current = manager.store.get(pending.id)
    assert current.project_id == second.id
    assert current.state == RunState.FINISHED
    assert current.file_state == (RunFileState.FAILED if fails else RunFileState.POSTPROCESSED)
    assert current.file_failure_phase == (FailurePhase.POSTPROCESSING if fails else None)
    assert current.return_code == 0



def test_historical_retry_after_project_move_uses_current_membership(tmp_path, monkeypatch):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.runs import FailurePhase

    projects = ProjectRepository(tmp_path / "projects")
    root = projects.create("Root")
    first = projects.create("First", parent_id=root.id)
    second = projects.create("Second", parent_id=root.id)
    manager = RunManager(project_repository=projects)
    output = tmp_path / "stdout"
    output.write_text("answer")
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, project_id=first.id, processing_required=True,
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(local_path=str(output)),), stdout_index=0)),
    ))
    failed = save_snapshot(
        record,
        state=RunState.FINISHED,
        return_code=0,
        file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.POSTPROCESSING,
        execution=record.execution.submitted("native"),
        files=capture_output_fixture(record.files),
    )
    reserve = manager._reactivate_file_reservation

    def move_before_reserve(snapshot, file_state, **kwargs):
        projects.reassign_runs((snapshot.id,), second.id)
        projects.delete(first.id, expected_generation=first.generation)
        return reserve(snapshot, file_state, **kwargs)

    monkeypatch.setattr(manager, "_reactivate_file_reservation", move_before_reserve)
    assert manager.retry_postprocessing(failed, lambda outcome: "parsed") == "parsed"
    current = manager.store.get(failed.id)
    assert current.project_id == second.id
    assert current.state == RunState.FINISHED
    assert current.file_state == RunFileState.POSTPROCESSED
    assert current.return_code == 0


def test_run_is_durable_in_project_namespace_before_backend_submit(tmp_path, monkeypatch):
    projects = ProjectRepository(tmp_path / "projects")
    project = projects.create("Project")
    manager = RunManager(project_repository=projects)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "backend-state"))
    run = Run.create(
        ExecutionSpec.from_declarations((sys.executable, "-c", "print(42)"), directory=tmp_path, output_file="project.out"),
        backend=SupervisedBackend, tracked=manager, project_id=project.id,
        process_result=lambda outcome: outcome,
        metadata={"test": {"task": "DOS", "input_definition": "DOS"}},
    )
    submission_key = run.record.execution.submission_key
    submit = run._submit_native
    observed = []

    def observe(record, request, **options):
        # Read the durable namespace as a separate application client.
        stored = ProjectRepository(projects.directory).run_store.get(run.id)
        observed.append(stored.state)
        assert stored.project_id == project.id
        assert stored.execution.submission_key == submission_key
        return submit(record, request, **options)

    monkeypatch.setattr(run, "_submit_native", observe)
    assert run.run().return_code == 0
    assert submission_key == run.record.execution.submission_key
    assert submission_key != run.id
    assert observed == [RunState.SUBMITTING]
    stored = manager.store.get(run.id)
    assert stored.project_id == project.id
    assert stored.metadata["test"]["input_definition"] == "DOS"
    assert stored.execution.backend_id == run.backend_id
    assert run.backend_id is not None
    assert manager.store.directory == tmp_path / "projects_runs"
    assert (tmp_path / "project.out").read_text() == "42\n"


@pytest.mark.parametrize("create_before_delete", [True, False])
def test_deleted_project_cannot_reserve_a_new_run(tmp_path, create_before_delete, monkeypatch):
    projects = ProjectRepository(tmp_path / "projects")
    root = projects.create("Root")
    project = projects.create("Child", parent_id=root.id)
    manager = RunManager(project_repository=projects)

    def create_run():
        return Run.create(
            ExecutionSpec.from_declarations((sys.executable, "-c", "pass"), directory=tmp_path),
            backend=SupervisedBackend, tracked=manager, project_id=project.id,
        )

    if create_before_delete:
        run = create_run()
    ProjectRepository(projects.directory).delete(
        project.id, expected_generation=project.generation,
    )
    if not create_before_delete:
        run = create_run()
    monkeypatch.setattr(run, "_submit_native", lambda *args, **kwargs: pytest.fail("Deleted project reached native submission"))
    with pytest.raises(KeyError):
        run.submit()
    assert manager.store.runs() == ()


def test_project_is_required_only_for_new_tracked_reservation(tmp_path):
    from uuid import UUID
    from kkrunner import RunStore
    from kkrunner.runs import RunRecord
    from tests._helpers import reserve_submitting

    projects = ProjectRepository(tmp_path / "projects", run_store=RunStore(tmp_path / "runs"))
    manager = RunManager(project_repository=projects)
    with pytest.raises(ValueError, match="existing project"):
        reserve_submitting(manager, RunRecord.new(store=manager.store, directory=tmp_path))
    with pytest.raises(KeyError):
        reserve_submitting(manager, RunRecord.new(store=manager.store, directory=tmp_path, project_id="0" * 32))
    assert not manager.store.runs()
    first = projects.create("First")
    second = projects.create("Second")
    for project in (first, second):
        record = reserve_submitting(manager, RunRecord.new(store=manager.store, directory=tmp_path, project_id=str(UUID(project.id))))
        assert record.project_id == project.id
    assert {record.project_id for record in manager.store.runs()} == {first.id, second.id}


@pytest.mark.parametrize("custom, unknown", [(False, False), (True, True)])
def test_projects_share_file_reservations_and_delete_only_owned_history(tmp_path, custom, unknown):
    store = RunStore(tmp_path / "custom-runs") if custom else None
    projects = ProjectRepository(tmp_path / "projects", run_store=store)
    root = projects.create("Root")
    first = projects.create("First", parent_id=root.id)
    second = projects.create("Second", parent_id=root.id)
    manager = RunManager(project_repository=projects)
    if custom:
        assert manager.store is store
    path = tmp_path / "shared.out"
    producer = RunRecord.new(store=manager.store, project_id=first.id, directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(path),), stdout_index=0)))
    reader = RunRecord.new(store=manager.store, project_id=second.id, directory=tmp_path,
        files=FileManifest(input_declarations=(FileEntry(path),)))
    active = reserve_submitting(manager, producer)
    if unknown:
        active = active.update_native(ExecutionStatus(RunState.UNKNOWN))
    with pytest.raises(DuplicateSubmissionError):
        reserve_submitting(manager, reader)
    with pytest.raises(ProjectDeleteError, match="active"):
        projects.delete(first.id, expected_generation=first.generation)
    ended = save_snapshot(active, state=RunState.FAILED, file_state=RunFileState.DONE)
    reader = reserve_submitting(manager, reader)
    projects.delete(first.id, expected_generation=first.generation)
    assert manager.store.runs() == (reader,)
    with pytest.raises(FileNotFoundError):
        manager.store.get(ended.id)
    save_snapshot(reader, state=RunState.FINISHED, file_state=RunFileState.DONE)
    projects.delete(second.id, expected_generation=second.generation)
    assert manager.store.runs() == ()
    if custom:
        assert not (tmp_path / "projects_runs").exists()


@pytest.mark.parametrize("blocked", ["owner", "filesystem"])
def test_failed_project_deletion_preserves_project_and_history(tmp_path, monkeypatch, blocked):
    projects = ProjectRepository(tmp_path / "projects")
    root = projects.create("Root")
    project = projects.create("Child", parent_id=root.id)
    manager = RunManager(project_repository=projects)
    record = save_snapshot(manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path / "work", project_id=project.id)),
        state=RunState.FAILED, file_state=RunFileState.DONE)
    def delete():
        projects.delete(project.id, expected_generation=project.generation)
    if blocked == "owner":
        with manager.store.observation_lock(record):
            with pytest.raises(ProjectDeleteError, match="client owns"):
                delete()
    else:
        path = manager.store._path(record)
        unlink = type(path).unlink
        def fail(self, *args, **kwargs):
            if self == path:
                raise OSError("history is read-only")
            return unlink(self, *args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(type(path), "unlink", fail)
            with pytest.raises(ProjectRepositoryError):
                delete()
    assert projects.project(project.id) == project
    assert manager.store.get(record.id) == record
    delete()
    assert manager.store.runs() == ()


def test_project_manager_rejects_a_different_store(tmp_path):
    projects = ProjectRepository(tmp_path / "projects")
    with pytest.raises(ValueError, match="same run store"):
        RunManager(RunStore(tmp_path / "other"), project_repository=projects)
