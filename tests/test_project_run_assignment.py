"""Project membership is the run-store namespace, not a reference list."""

import sys

import pytest

from kkrunner import ExecutionSpec, Run, RunManager, RunState
from kkrunner.backends import SupervisedBackend
from kkrunner.projects import ProjectRepository


def test_run_is_durable_in_project_namespace_before_backend_submit(tmp_path, monkeypatch):
    projects = ProjectRepository(tmp_path / "projects")
    project = projects.create("Project")
    manager = RunManager(project_repository=projects)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "backend-state"))
    run = Run.create(
        ExecutionSpec.from_declarations((sys.executable, "-c", "pass"), directory=tmp_path),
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
    assert not hasattr(projects.project(project.id), "persistent_refs")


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
