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


def test_invalid_project_membership_is_rejected_before_backend_submit(tmp_path, monkeypatch):
    projects = ProjectRepository(tmp_path / "projects")
    first = projects.create("First")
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
    reader = reserve_submitting(manager, reader).update_native(ExecutionStatus(RunState.RUNNING), backend_id="reader")
    ids = (ended.id, reader.id)
    previous = {ended.id: first.id, reader.id: second.id}
    with pytest.raises(KeyError):
        projects.reassign_runs(ids, "123456781234123412341234567890ab")
    with pytest.raises(FileNotFoundError):
        projects.reassign_runs((ended.id, dated_id("missing")), second.id)
    assert tuple(manager.store.get(id) for id in ids) == (ended, reader)
    moved = projects.reassign_runs(ids, second.id, expected_project_ids=previous)
    for original, updated in zip((ended, reader), moved):
        assert updated.project_id == second.id
        assert replace(updated, project_id=original.project_id, updated_at=original.updated_at) == original
    with pytest.raises(ProjectRepositoryError, match="moved by another"):
        projects.reassign_runs(ids, None, expected_project_ids=previous)
    detached, = projects.reassign_runs((ended.id,), None)
    assert detached.project_id is None
    ended, = projects.reassign_runs((ended.id,), first.id)
    # A running record observed before reassignment retains its current membership.
    reader, = projects.reassign_runs((reader.id,), first.id)
    stale = reader
    reader, = projects.reassign_runs((reader.id,), second.id)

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
    completed = manager.collect_files(stale.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)))
    assert completed.project_id == second.id and completed.state == RunState.FINISHED
    projects.delete(second.id, expected_generation=second.generation)
    assert manager.store.runs() == ()
    if custom:
        assert not (tmp_path / "projects_runs").exists()
