"""Run membership, cross-project reservations and administrative reassignment."""
from __future__ import annotations
from kkrunner.runs.records import RunRecord

from kkrunner.files import OutputFiles

from ._helpers import dated_id, save_snapshot
from kkrunner.execution import ExecutionStatus

from dataclasses import replace

import pytest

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
    return store._update(record, lambda current: replace(current, state=state, file_state=RunFileState.DONE if state.is_terminal else RunFileState.WAITING))


def test_move_running_and_completed_runs_preserves_live_status_updates(tmp_path):
    projects = ProjectRepository(tmp_path / "projects")
    first = projects.create("First")
    second = projects.create("Second")
    store = projects.run_store
    done = _run(store, tmp_path, project_id=first.id)
    running = _run(store, tmp_path, project_id=first.id, state=RunState.RUNNING)

    ids = (done.id, running.id)
    with pytest.raises((FileNotFoundError, KeyError)):
        projects.reassign_runs(ids, "123456781234123412341234567890ab")
    with pytest.raises(FileNotFoundError):
        projects.reassign_runs((done.id, dated_id("missing")), second.id)
    assert (store.get(done.id), store.get(running.id)) == (done, running)
    moved = projects.reassign_runs(ids, second.id, expected_project_ids=dict.fromkeys(ids, first.id))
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
    projects.reassign_runs((done.id,), first.id)
    with pytest.raises(ProjectRepositoryError, match="moved by another"):
        projects.reassign_runs(ids, None, expected_project_ids=dict.fromkeys(ids, first.id))
    assert store.get(done.id).project_id == first.id
    projects.reassign_runs((done.id,), None)
    assert store.get(done.id).project_id is None


def test_run_is_durable_in_project_namespace_before_backend_submit(tmp_path, monkeypatch):
    from uuid import UUID

    projects = ProjectRepository(tmp_path / "projects")
    first, project = projects.create("First"), projects.create("Project")
    with pytest.raises(ValueError, match="same run store"):
        RunManager(RunStore(tmp_path / "other"), project_repository=projects)
    manager = RunManager(project_repository=projects)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "backend-state"))
    with pytest.raises(ValueError, match="existing project"):
        reserve_submitting(manager, RunRecord.new(directory=tmp_path))
    with pytest.raises(KeyError):
        reserve_submitting(manager, RunRecord.new(directory=tmp_path, project_id="0" * 32))
    deleted = projects.create("Deleted", parent_id=first.id)
    invalid = Run.create(ExecutionSpec.from_declarations((sys.executable, "-c", "pass"), directory=tmp_path),
                         backend=SupervisedBackend, tracked=manager, project_id=deleted.id)
    ProjectRepository(projects.directory).delete(deleted.id, expected_generation=deleted.generation)
    monkeypatch.setattr(invalid, "_submit_native", lambda *a, **k: pytest.fail("Deleted project reached native submission"))
    with pytest.raises(KeyError):
        invalid.submit()
    assert not manager.store.runs()

    def preprocess():
        assert run.record.file_state == RunFileState.PREPROCESSING
        projects.reassign_runs((run.id,), project.id)

    run = Run.create(
        ExecutionSpec.from_declarations((sys.executable, "-c", "print(42)"), directory=tmp_path, output_file="project.out"),
        backend=SupervisedBackend, tracked=manager, project_id=str(UUID(first.id)),
        preprocess=preprocess, process_result=lambda outcome: outcome,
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
    record = reserve_submitting(manager, RunRecord.new(directory=tmp_path, project_id=str(UUID(first.id))))
    assert record.project_id == first.id
    assert {record.project_id for record in manager.store.runs()} == {first.id, project.id}


@pytest.mark.parametrize("custom, unknown, blocked", [(False, False, "owner"), (True, True, "filesystem")])
def test_projects_share_file_reservations_and_delete_only_owned_history(tmp_path, monkeypatch, custom, unknown, blocked):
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

    def delete():
        projects.delete(first.id, expected_generation=first.generation)

    if blocked == "owner":
        with manager.store.observation_lock(ended):
            with pytest.raises(ProjectDeleteError, match="client owns"):
                delete()
    else:
        path = manager.store._path(ended)
        unlink = type(path).unlink

        def fail(self, *args, **kwargs):
            if self == path:
                raise OSError("history is read-only")
            return unlink(self, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(type(path), "unlink", fail)
            with pytest.raises(ProjectRepositoryError):
                delete()
    assert projects.project(first.id) == first
    assert manager.store.get(ended.id) == ended
    delete()
    assert manager.store.runs() == (reader,)
    with pytest.raises(FileNotFoundError):
        manager.store.get(ended.id)
    save_snapshot(reader, state=RunState.FINISHED, file_state=RunFileState.DONE)
    projects.delete(second.id, expected_generation=second.generation)
    assert manager.store.runs() == ()
    if custom:
        assert not (tmp_path / "projects_runs").exists()
