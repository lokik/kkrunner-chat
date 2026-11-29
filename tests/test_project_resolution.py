"""Project validation belongs to new run reservation, not record construction."""

from uuid import UUID

import pytest

from kkrunner import RunManager, RunStore
from kkrunner.projects import ProjectRepository


def test_project_is_required_only_for_new_tracked_reservation(tmp_path):
    projects = ProjectRepository(tmp_path / "projects", run_store=RunStore(tmp_path / "runs"))
    manager = RunManager(project_repository=projects)
    with pytest.raises(ValueError, match="existing project"):
        manager.reserve(manager.new_record(directory=tmp_path))
    with pytest.raises(KeyError):
        manager.reserve(manager.new_record(directory=tmp_path, project_id="0" * 32))
    assert not manager.store.runs()
    first = projects.create("First")
    second = projects.create("Second")
    for project in (first, second):
        record = manager.reserve(manager.new_record(directory=tmp_path, project_id=str(UUID(project.id))))
        assert record.project_id == project.id
    assert {record.project_id for record in manager.store.runs()} == {first.id, second.id}
