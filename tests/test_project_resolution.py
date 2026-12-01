"""Project validation belongs to new run reservation, not record construction."""

from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from uuid import UUID

import pytest

from kkrunner import RunManager, RunStore
from kkrunner.projects import ProjectRepository


def test_project_is_required_only_for_new_tracked_reservation(tmp_path):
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
