"""Project-bound manager resolution is independent of applications."""

import pytest

from kkrunner import RunStore
from kkrunner.projects import ProjectRunManager, ProjectRepository
from kkrunner.projects.resolution import resolve_project_manager


def _manager(tmp_path):
    return ProjectRunManager(
        project_repository=ProjectRepository(tmp_path / "projects", run_store=RunStore(tmp_path / "runs"))
    )


def test_persistence_requires_an_existing_project(tmp_path):
    manager = _manager(tmp_path)
    assert resolve_project_manager(None) is None
    assert resolve_project_manager(False) is None
    with pytest.raises(TypeError):
        resolve_project_manager(True)
    with pytest.raises(ValueError, match="bound to a project"):
        resolve_project_manager(manager)
    with pytest.raises(ValueError, match="must belong to an existing project"):
        manager.new_record()


def test_project_manager_cannot_be_rebound(tmp_path):
    manager = _manager(tmp_path)
    first = manager.projects.create("First")
    second = manager.projects.create("Second")
    bound = manager.for_project(first)
    assert bound.project_id == first.id
    assert bound.for_project(first.id) is bound
    assert manager.for_project(first.id).project_id == first.id
    with pytest.raises(ValueError, match="Cannot replace"):
        bound.for_project(second)
    with pytest.raises(KeyError):
        manager.for_project("00000000000000000000000000000000")


def test_explicit_run_manager_does_not_require_a_project():
    from kkrunner import MemoryRunStore, RunManager
    manager = RunManager(MemoryRunStore())
    assert resolve_project_manager(manager) is manager
