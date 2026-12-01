"""Project membership is the run-store namespace, not a reference list."""

from tests._helpers import execution_configuration, configured_run

from kkrunner import FilePlan
from types import SimpleNamespace

from tests._helpers import inject_native_operations

import pytest

from kkrunner.backends import SupervisedBackend
from kkrunner.execution import ExecutionStatus

from kkrunner.projects import ProjectRepository
from kkrunner import ExecutionSpec, RunManager, RunState

class _Runner:
    can_stop_observation = True

    def __init__(self):
        self.state = RunState.NEW
        self.result = SimpleNamespace(return_code=0)
        self.exception = None
        self.failure_phase = None
        self.failure_message = None
        self.return_code = 0
        self.submit_calls = 0
        self.on_submit = None

    def submit(self, record, request, **options):
        self.submit_calls += 1
        if self.on_submit:
            self.on_submit()
        self.state = RunState.FINISHED
        return "native-1", self.status("native-1"), None

    def configure_detached(self, detached):
        pass

    def configure_observation(self, **observation):
        pass

    def status(self, backend_id):
        return ExecutionStatus(self.state, return_code=self.return_code)

    async def cancel(self, backend_id):
        self.state = RunState.CANCELLED
        return self.status(backend_id)

    async def _observe(self, record, **options):
        return self.status(record.execution.backend_id), None, None

    def close(self):
        return None, None

class _Executor:
    def __init__(self):
        self.__dict__.update(vars(execution_configuration(SupervisedBackend)))

    def acknowledge_submission(self, record):
        return False

    def create_run(self, spec, **kwargs):
        run = configured_run(self, spec, **kwargs)
        self.run_id = run.record.execution.submission_key
        self.runner = _Runner()
        self.runner.spec = spec
        inject_native_operations(run, self.runner)
        return run

def _fixture(tmp_path):
    projects = ProjectRepository(tmp_path / "projects")
    project = projects.create("Project")
    manager = RunManager(project_repository=projects)
    return (manager, projects, project)

def test_run_is_durable_in_project_namespace_before_backend_submit(tmp_path):
    manager, projects, project = _fixture(tmp_path)
    executor = _Executor()
    run = executor.create_run(
        ExecutionSpec(("unused",), file_plan=FilePlan(directory=str(tmp_path))), tracked=manager, project_id=project.id,
        process_result=lambda outcome: outcome,
        metadata={"test": {"task": "DOS", "input_definition": "DOS"}},
    )
    observed = []
    executor.runner.on_submit = lambda: observed.append(manager.store.get(run.id).state)
    run.submit()
    assert executor.run_id == run.record.execution.submission_key
    assert executor.run_id != run.id
    assert observed == [RunState.SUBMITTING]
    stored = manager.store.get(run.id)
    assert stored.project_id == project.id
    assert stored.metadata["test"]["input_definition"] == "DOS"
    assert stored.execution.backend_id == "native-1"
    assert manager.store.directory == tmp_path / "projects_runs"
    assert not hasattr(projects.project(project.id), "persistent_refs")

@pytest.mark.parametrize("create_before_delete", [True, False])
def test_deleted_project_cannot_reserve_a_new_run(tmp_path, create_before_delete):
    projects = ProjectRepository(tmp_path / "projects")
    root = projects.create("Root")
    project = projects.create("Child", parent_id=root.id)
    manager = RunManager(project_repository=projects)
    executor = _Executor()

    def create_run():
        return executor.create_run(
            ExecutionSpec(("unused",), file_plan=FilePlan(directory=str(tmp_path))), tracked=manager, project_id=project.id,
        )

    if create_before_delete:
        run = create_run()
    # A separate repository instance represents another application client.
    ProjectRepository(projects.directory).delete(
        project.id, expected_generation=project.generation,
    )
    if not create_before_delete:
        run = create_run()
    with pytest.raises(KeyError):
        run.submit()
    assert executor.runner.submit_calls == 0
    assert manager.store.runs() == ()
