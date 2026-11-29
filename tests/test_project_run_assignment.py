"""Project membership is the run-store namespace, not a reference list."""

from types import SimpleNamespace

import pytest

from kkrunner.backends import SupervisedBackend
from kkrunner.backends.contracts import JobStatus
from kkrunner.client import ExecutionClient
from kkrunner.projects import ProjectRunManager, ProjectRepository
from kkrunner import ExecutionSpec, RunState


class _Runner:
    def __init__(self):
        self.state = RunState.NEW
        self.backend_id = None
        self.result = SimpleNamespace(return_code=0)
        self.exception = None
        self.failure_phase = None
        self.failure_message = None
        self.return_code = 0
        self.output_error = None
        self.submit_calls = 0
        self.on_submit = None

    async def submit_async(self, *, on_submitted=None):
        self.submit_calls += 1
        if self.on_submit:
            self.on_submit()
        self.backend_id = "native-1"
        self.state = RunState.FINISHED
        if on_submitted is not None:
            await on_submitted()
        return self.status()

    def configure_detached(self, detached):
        pass

    def configure_submission(self, request, **observation):
        pass

    def status(self):
        return JobStatus(self.state, return_code=self.return_code)

    def cancel(self):
        self.state = RunState.CANCELLED

    def add_output_listener(self, callback):
        pass

    def add_output_error_listener(self, callback):
        pass


class _Executor(ExecutionClient):
    def __init__(self):
        super().__init__(SupervisedBackend)

    async def acknowledge_submission_async(self, record):
        return False

    def create_run_parts(self, spec, *, submission_key=None, callback=None):
        part_job, part_files = super().create_run_parts(spec, submission_key=submission_key, callback=callback)
        self.run_id = submission_key
        self.runner = _Runner()
        self.runner.spec = spec
        part_job = self.runner
        return part_job, part_files


def _fixture(tmp_path):
    projects = ProjectRepository(tmp_path / "projects")
    project = projects.create("Project")
    manager = ProjectRunManager(project_repository=projects).for_project(project)
    return (manager, projects, project)


def test_run_is_durable_in_project_namespace_before_backend_submit(tmp_path):
    manager, projects, project = _fixture(tmp_path)
    executor = _Executor()
    run = executor.create_run(
        ExecutionSpec(("unused",), directory=str(tmp_path)), tracked=manager,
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
    assert stored.metadata["test"]["input_definition"] == "DOS"
    assert stored.execution.backend_id == "native-1"
    assert manager.store.directory == tmp_path / "projects_runs"
    assert not hasattr(projects.project(project.id), "persistent_refs")


@pytest.mark.parametrize("explicit", (False, True), ids=("missing", "invalid"))
def test_project_must_exist_before_backend_is_created(tmp_path, explicit):
    projects = ProjectRepository(tmp_path / "projects")
    manager = ProjectRunManager(project_repository=projects)
    executor = _Executor()
    errors = (KeyError, ValueError) if explicit else ValueError
    message = None if explicit else "existing project"
    with pytest.raises(errors, match=message):
        selected = manager.for_project("missing") if explicit else manager
        executor.create_run(
            ExecutionSpec(("unused",), directory=str(tmp_path)), tracked=selected,
            process_result=lambda outcome: outcome,
            metadata={"test": {"task": "DOS"}},
        )
    assert not hasattr(executor, "runner")


@pytest.mark.parametrize("create_before_delete", [True, False])
def test_deleted_project_cannot_reserve_a_new_run(tmp_path, create_before_delete):
    projects = ProjectRepository(tmp_path / "projects")
    root = projects.create("Root")
    project = projects.create("Child", parent_id=root.id)
    manager = ProjectRunManager(project_repository=projects, project=project)
    executor = _Executor()

    def create_run():
        return executor.create_run(
            ExecutionSpec(("unused",), directory=str(tmp_path)), tracked=manager,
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
