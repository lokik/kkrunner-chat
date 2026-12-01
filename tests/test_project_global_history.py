from kkrunner.execution import ExecutionStatus
"""Global run history and cross-project namespace regression tests."""

from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from dataclasses import replace
from kkrunner.files import OutputFiles

import pytest

from ._helpers import save_snapshot

from kkrunner import RunFileState
from kkrunner.files import FileEntry, FileManifest
from kkrunner.runs.manager import RunManager
from kkrunner.projects.repository import ProjectDeleteError, ProjectRepository
from kkrunner.runs.base import RunState
from kkrunner.runs.manager import DuplicateSubmissionError
from kkrunner.runs.records import RunStore


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("unknown", [False, True])
def test_projects_share_history_and_conflicts_and_delete_only_their_terminal_runs(tmp_path, custom, unknown):
    store = RunStore(tmp_path / "custom-runs") if custom else None
    projects = ProjectRepository(tmp_path / "projects", run_store=store)
    root = projects.create("Root")
    first = projects.create("First", parent_id=root.id)
    second = projects.create("Second", parent_id=root.id)
    manager = RunManager(project_repository=projects)
    if custom:
        assert manager.store is store
    path = tmp_path / "shared.out"
    first_record = RunRecord.new(store=manager.store, project_id=first.id, directory=tmp_path / "work",
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(path),), stdout_index=0)),
        metadata={"test": {"task": "SCF"}}, processing_required=True)
    second_record = RunRecord.new(store=manager.store, project_id=second.id, directory=tmp_path / "work",
        files=FileManifest(input_declarations=(FileEntry(path),)), metadata={"test": {"task": "DOS"}}, processing_required=True)
    active = reserve_submitting(manager, first_record)
    if unknown:
        active = active.update_native(ExecutionStatus(RunState.UNKNOWN))
    with pytest.raises(DuplicateSubmissionError):
        reserve_submitting(manager, second_record)
    with pytest.raises(ProjectDeleteError, match="active"):
        projects.delete(first.id, expected_generation=first.generation)
    assert manager.store.get(active.id) == active
    settled = save_snapshot(active, state=RunState.FAILED, file_state=RunFileState.DONE)
    second_record = reserve_submitting(manager, second_record)
    assert {r.project_id for r in manager.store.runs()} == {first.id, second.id}
    moved, = projects.reassign_runs((settled.id,), second.id)
    projects.delete(first.id, expected_generation=first.generation)
    assert manager.store.get(moved.id) == moved and moved.project_id == second.id
    save_snapshot(second_record, state=RunState.FINISHED, file_state=RunFileState.DONE)
    projects.delete(second.id, expected_generation=second.generation)
    assert manager.store.runs() == ()
    with pytest.raises(FileNotFoundError):
        manager.store.update(moved, lambda record: record)
    if custom:
        assert not (tmp_path / "projects_runs").exists()


def test_failed_history_deletion_keeps_project(tmp_path, monkeypatch):
    from kkrunner.projects.repository import ProjectRepositoryError

    projects = ProjectRepository(tmp_path / "projects")
    root = projects.create("Root")
    project = projects.create("Child", parent_id=root.id)
    manager = RunManager(project_repository=projects)
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path / "work", project_id=project.id))
    record = save_snapshot(record, state=RunState.FAILED, file_state=RunFileState.DONE)
    # A filesystem error during history removal must not remove its owner.
    path = manager.store._path(record)
    unlink = type(path).unlink

    def fail_unlink(self, *args, **kwargs):
        if self == path:
            raise OSError("history is read-only")
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(type(path), "unlink", fail_unlink)
    with pytest.raises(ProjectRepositoryError):
        projects.delete(project.id, expected_generation=project.generation)
    assert projects.project(project.id) == project
    assert manager.store.get(record.id).state == RunState.FAILED


def test_project_deletion_respects_live_client_ownership(tmp_path):
    projects = ProjectRepository(tmp_path / "projects")
    root = projects.create("Root")
    project = projects.create("Child", parent_id=root.id)
    manager = RunManager(project_repository=projects)
    record = save_snapshot(
        manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path / "work", project_id=project.id)),
        state=RunState.FAILED,
        file_state=RunFileState.DONE,
    )
    with manager.store.observation_lock(record):
        with pytest.raises(ProjectDeleteError, match="client owns"):
            projects.delete(project.id, expected_generation=project.generation)
        assert projects.project(project.id) == project
        assert manager.store.get(record.id) == record
    projects.delete(project.id, expected_generation=project.generation)
    assert manager.store.runs() == ()


def test_project_manager_rejects_a_different_store(tmp_path):
    projects = ProjectRepository(tmp_path / "projects")
    with pytest.raises(ValueError, match="same run store"):
        RunManager(RunStore(tmp_path / "other"), project_repository=projects)
