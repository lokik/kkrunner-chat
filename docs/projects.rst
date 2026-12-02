Group runs in projects
========================

Projects are optional. :class:`~kkrunner.projects.ProjectRepository` stores project names,
hierarchy and working directories. A :class:`~kkrunner.RunManager` configured
with a project repository reserves new runs for their explicit ``project_id``. Project definitions and run
records have separate stores.

.. testcode::

   import sys
   import tempfile
   from pathlib import Path
   from kkrunner import ExecutionSpec, RunStore, RunManager
   from kkrunner.backends import SupervisedBackend
   from kkrunner import Run
   from kkrunner.projects import ProjectRepository

   workspace = tempfile.TemporaryDirectory()
   directory = Path(workspace.name)
   projects = ProjectRepository(directory / "projects", run_store=RunStore(directory / "runs"))
   project = projects.create("Example", directory=directory)
   manager = RunManager(project_repository=projects)
   run = Run.create(
       ExecutionSpec.from_declarations([sys.executable, "-c", "pass"], directory=directory), backend=SupervisedBackend, tracked=manager, project_id=project.id,
   )
   print(run.run().return_code)
   print(manager.store.get(run.id).project_id == project.id)

.. testoutput::

   0
   True

.. testcleanup::

   workspace.cleanup()

Reuse the same manager for every project in the repository. The project is
chosen per run and its existence is checked under the submission lock.
Explicitly supplied stores are shared across projects; file reservations still
prevent conflicting runs in different projects.

Project working directories retain their absolute lexical pathname, including symbolic links.
Actual filesystem identity is established by the calculation's file preparation.
Project snapshots are immutable. ``project.modify(...)`` returns an edited
snapshot; persist it using ``repository.save(edited)``. Its generation is the expected generation.
Stale generations raise :class:`~kkrunner.projects.ProjectConflictError`. Deleting a root,
a project with children, or a project with active runs raises
:class:`~kkrunner.projects.ProjectDeleteError`. Read ``projects()`` to obtain the
current on-disk snapshot, including changes made by other processes. The
application decides when to reload its view.

For application integration, retain the application's existing project repository
location and pass it explicitly. Choosing a new run-record namespace must not
silently move or hide existing project definitions.
