"""Tests for persistent KKRunner projects."""

from __future__ import annotations

import json
import multiprocessing
import time

import pytest

from kkrunner.projects.repository import (
    Project,
    ProjectConflictError,
    ProjectDeleteError,
    ProjectRepository,
    ProjectRepositoryError,
)

ROOT_A = "11111111111111111111111111111111"
ROOT_B = "22222222222222222222222222222222"
CHILD = "33333333333333333333333333333333"


def _write_project(directory, project_id, **values):
    data = {"schema_version": 2, "id": project_id, "generation": 1, "name": project_id, "parent_id": None}
    data.update(values)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{project_id}.json").write_text(json.dumps(data), encoding="utf-8")


def _save_while_locked(directory, project_id, started, finished):
    repository = ProjectRepository(directory)
    project = repository.project(project_id).modify(name="Worker")
    started.set()
    repository.save(project, expected_generation=project.generation)
    finished.set()


def test_project_modify_updates_multiple_attributes_without_changing_generation():
    project = Project(id=ROOT_A, generation=7, name="Original")
    edited = project.modify(name=" Renamed ", parent_id=ROOT_B)
    assert edited.generation == 7
    assert edited.name == "Renamed"
    assert edited.parent_id == ROOT_B
    assert project.name == "Original"


def test_project_rejects_invalid_local_edits():
    project = Project(id=ROOT_A, generation=1, name="Project")
    with pytest.raises(ValueError, match="name"):
        project.modify(name=" ")
    with pytest.raises(ValueError, match="own parent"):
        project.modify(parent_id=project.id)



def test_relative_repository_keeps_projects_and_run_store_in_same_namespace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    repository = ProjectRepository("projects")
    project = repository.create("Original")
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)

    assert repository.project(project.id) == project
    saved = repository.save(project.modify(name="Updated"), expected_generation=project.generation)
    assert ProjectRepository(tmp_path / "projects").project(project.id) == saved
    assert repository.run_store.directory == tmp_path.resolve() / "projects_runs"
    assert not (other / "projects").exists()



def test_create_project_reads_only_its_parent(tmp_path, monkeypatch):
    repository = ProjectRepository(tmp_path / "projects")
    parent = repository.create("Parent")
    def unexpected():
        pytest.fail("Creating a new project cannot introduce a hierarchy cycle")
    monkeypatch.setattr(repository, "_read_projects", unexpected)
    from uuid import UUID

    root = repository.create("Another root")
    child = repository.create("Child", parent_id=str(UUID(parent.id)).upper())
    assert repository.project(root.id) == root
    assert repository.project(child.id).parent_id == parent.id
    with pytest.raises(KeyError):
        repository.create("Orphan", parent_id="123456781234123412341234567890ab")
    with pytest.raises(ValueError, match="Invalid project UUID"):
        repository.create("Invalid", parent_id="../outside")
    assert {path.stem for path in repository.directory.glob("*.json")} == {parent.id, root.id, child.id}


def test_repository_uses_one_generation_checked_json_per_project(tmp_path):
    repository = ProjectRepository(tmp_path / "projects")
    parent = repository.create("Parent")
    child = repository.create("Child", parent_id=parent.id)
    json_files = sorted(repository.directory.glob("*.json"))
    assert [path.stem for path in json_files] == sorted([parent.id, child.id])
    assert repository.project(child.id).parent_id == parent.id
    assert json.loads(repository._json_path(child.id).read_text(encoding="utf-8")) == {
        "schema_version": 2,
        "id": child.id,
        "generation": 1,
        "name": "Child",
        "parent_id": parent.id,
        "directory": None,
    }
    # Constructing a Project already canonicalizes external UUID spellings.
    from uuid import UUID
    edited = Project(id=str(UUID(parent.id)).upper(), generation=parent.generation, name="Renamed")
    saved = repository.save(edited, expected_generation=parent.generation)
    assert saved.id == parent.id
    assert repository.project(parent.id) == saved
    assert saved.generation == 2
    assert saved.name == "Renamed"



def test_unchanged_save_preserves_generation(tmp_path):
    directory = tmp_path / "projects"
    repository = ProjectRepository(directory)
    parent = repository.create("Parent")
    original = repository.create("Original", parent_id=parent.id, directory=tmp_path / "work")
    path = repository._json_path(original.id)
    previous = path.stat()

    assert repository.save(original, expected_generation=original.generation) == original
    assert path.stat().st_ino == previous.st_ino
    assert path.stat().st_mtime_ns == previous.st_mtime_ns

    writer = ProjectRepository(directory)
    renamed = writer.save(original.modify(name="Renamed"), expected_generation=original.generation)
    with pytest.raises(ProjectConflictError):
        repository.save(original, expected_generation=original.generation)

    # Overwriting with the same contents is also a no-op, even when the
    # caller's generation is older.
    assert repository.save(original.modify(name="Renamed"),
                           expected_generation=original.generation, overwrite=True) == renamed
    assert set(repository.projects()) == {parent, renamed}


def test_stale_save_conflicts_and_explicit_overwrite_replaces_snapshot(tmp_path):
    repository = ProjectRepository(tmp_path / "projects")
    original = repository.create("Original")
    stale = repository.project(original.id).modify(name="Stale name")
    renamed = repository.save(original.modify(name="Renamed elsewhere"), expected_generation=original.generation)
    with pytest.raises(ProjectConflictError) as exc_info:
        repository.save(stale, expected_generation=original.generation)
    assert exc_info.value.current == renamed
    overwritten = repository.save(stale, expected_generation=original.generation, overwrite=True)
    assert overwritten.name == "Stale name"
    assert overwritten.generation == renamed.generation + 1


def test_move_validates_parent_and_rejects_cycles(tmp_path):
    directory = tmp_path / "projects"
    _write_project(directory, ROOT_A, name="A")
    _write_project(directory, ROOT_B, name="B")
    _write_project(directory, CHILD, name="Child", parent_id=ROOT_A)
    repository = ProjectRepository(directory)
    child = repository.project(CHILD)
    moved = repository.save(child.modify(parent_id=ROOT_B), expected_generation=child.generation)
    assert moved.parent_id == ROOT_B
    root = repository.project(ROOT_B)
    with pytest.raises(ProjectRepositoryError, match="cycle"):
        repository.save(root.modify(parent_id=CHILD), expected_generation=root.generation)


def test_delete_rejects_root_and_project_with_children(tmp_path):
    repository = ProjectRepository(tmp_path / "projects")
    root = repository.create("Root")
    parent = repository.create("Parent", parent_id=root.id)
    child = repository.create("Child", parent_id=parent.id)
    with pytest.raises(ProjectDeleteError, match="Root"):
        repository.delete(root.id, expected_generation=root.generation)
    with pytest.raises(ProjectDeleteError, match="child"):
        repository.delete(parent.id, expected_generation=parent.generation)
    repository.delete(child.id, expected_generation=child.generation)
    with pytest.raises(KeyError):
        repository.project(child.id)


def test_explicit_read_returns_external_project_change(tmp_path):
    directory = tmp_path / "projects"
    first = ProjectRepository(directory)
    project = first.create("Original")
    second = ProjectRepository(directory)
    second_snapshot = second.project(project.id)
    second.save(second_snapshot.modify(name="Elsewhere"), expected_generation=second_snapshot.generation)
    assert first.project(project.id).name == "Elsewhere"
    assert first.projects()[0].name == "Elsewhere"


def test_repository_lock_serializes_generation_check_and_write(tmp_path):
    if multiprocessing.get_start_method(allow_none=True) == "spawn":
        pytest.skip("lock timing test relies on inherited process primitives")
    repository = ProjectRepository(tmp_path / "projects")
    project = repository.create("Original")
    started = multiprocessing.Event()
    finished = multiprocessing.Event()
    with repository._hierarchy_lock():
        process = multiprocessing.Process(
            target=_save_while_locked, args=(repository.directory, project.id, started, finished)
        )
        process.start()
        assert started.wait(timeout=2)
        time.sleep(0.1)
        assert not finished.is_set()
    process.join(timeout=3)
    assert process.exitcode == 0
    assert finished.is_set()
    assert repository.project(project.id).name == "Worker"


def test_directory_is_optional_and_legacy_project_json_remains_readable(tmp_path):
    directory = tmp_path / "projects"
    _write_project(directory, ROOT_A, name="Legacy")
    repository = ProjectRepository(directory)
    old = repository.project(ROOT_A)
    assert old.directory is None
    changed = old.modify(directory=tmp_path / "calculations")
    assert changed.generation == old.generation
    assert changed.directory == str((tmp_path / "calculations").resolve())
    saved = repository.save(changed, expected_generation=old.generation)
    assert saved.generation == 2
    assert repository.project(ROOT_A).directory == changed.directory
    unassigned = repository.save(saved.modify(directory=None), expected_generation=saved.generation)
    assert unassigned.directory is None
    assert repository.project(ROOT_A).directory is None


def test_creating_project_with_directory_persists_it(tmp_path):
    repository = ProjectRepository(tmp_path / "projects")
    root = repository.create("Root", directory=tmp_path / "root")
    child = repository.create("Child", parent_id=root.id, directory=tmp_path / "child")
    assert repository.project(root.id).directory == str((tmp_path / "root").resolve())
    assert repository.project(child.id).directory == str((tmp_path / "child").resolve())
    assert repository.project(child.id).parent_id == root.id


def test_project_directory_input_validation_and_normalization(tmp_path):
    project = Project(id=ROOT_A, generation=1, name="Test")
    assert project.modify(directory="  ").directory is None
    assert project.modify(directory=tmp_path / "folder").directory == str((tmp_path / "folder").resolve())
    with pytest.raises(TypeError, match="directory"):
        project.modify(directory=123)


def test_modify_omitted_fields_are_preserved_and_none_clears_optional_fields(tmp_path):
    project = Project(id=CHILD, generation=4, name="Child", parent_id=ROOT_A, directory=tmp_path / "work")
    assert project.modify() is project
    assert project.modify(name="Child") is project
    assert project.modify(directory=tmp_path / "work") is project
    renamed = project.modify(name="Renamed")
    assert renamed.parent_id == ROOT_A
    assert renamed.directory == project.directory
    assert renamed.generation == project.generation
    cleared = project.modify(parent_id=None, directory=None)
    assert cleared.name == "Child"
    assert cleared.parent_id is None
    assert cleared.directory is None
    assert cleared.generation == project.generation
    assert project.parent_id == ROOT_A
    assert project.directory == str((tmp_path / "work").resolve())


def test_modify_all_changeable_attributes_in_one_call(tmp_path):
    original = Project(id=CHILD, generation=3, name="Original", parent_id=ROOT_A)
    changed = original.modify(name="Updated", parent_id=ROOT_B, directory=tmp_path / "results")
    assert changed.name == "Updated"
    assert changed.parent_id == ROOT_B
    assert changed.directory == str((tmp_path / "results").resolve())
    assert changed.generation == 3
    assert original.directory is None


def test_empty_repository_listing_does_not_create_directory(tmp_path):
    directory = tmp_path / "projects"
    repository = ProjectRepository(directory)
    assert repository.projects() == ()
    assert not directory.exists()


def test_forest_listing_serializes_with_hierarchy_changes(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    writer = ProjectRepository(tmp_path / "projects")
    reader = ProjectRepository(writer.directory)
    parent = writer.create("Parent")
    child = writer.create("Child", parent_id=parent.id)
    started, finished = Event(), Event()

    def read():
        started.set()
        try:
            return reader.projects()
        finally:
            finished.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with writer._hierarchy_lock():
            future = pool.submit(read)
            assert started.wait(2)
            assert not finished.wait(0.1)
            # Simulate the metadata publication of a leaf deletion while
            # holding the same hierarchy lock as delete().
            writer._json_path(child.id).unlink()
        assert future.result(timeout=3) == (parent,)


def test_move_checks_only_new_parent_chain(tmp_path, monkeypatch):
    repository = ProjectRepository(tmp_path / "projects")
    root = repository.create("Root")
    parent = repository.create("Parent", parent_id=root.id)
    child = repository.create("Child")
    grandchild = repository.create("Grandchild", parent_id=child.id)

    def unexpected():
        pytest.fail("A move only needs to read its proposed ancestors")

    monkeypatch.setattr(repository, "_read_projects", unexpected)
    moved = repository.save(child.modify(parent_id=parent.id), expected_generation=child.generation)
    assert moved.parent_id == parent.id
    with pytest.raises(ProjectRepositoryError, match="cycle"):
        repository.save(root.modify(parent_id=grandchild.id), expected_generation=root.generation)
    with pytest.raises(ProjectRepositoryError, match="missing parent"):
        repository.save(moved.modify(parent_id=CHILD), expected_generation=moved.generation)
    # Detaching a child does not require checking any other project.
    detached = repository.save(moved.modify(parent_id=None), expected_generation=moved.generation)
    assert detached.parent_id is None


def test_project_mutation_reports_hierarchy_lock_failure_without_writing(tmp_path, monkeypatch):
    from kkrunner.support.file_locks import FileLock

    repository = ProjectRepository(tmp_path / "projects")
    project = repository.create("Original")

    def denied(self, *, blocking=True):
        raise PermissionError("lock denied")

    monkeypatch.setattr(FileLock, "acquire", denied)
    with pytest.raises(ProjectRepositoryError, match="Cannot lock project repository") as exc:
        repository.save(project.modify(name="Changed"), expected_generation=project.generation)
    assert isinstance(exc.value.__cause__, PermissionError)
    assert repository.project(project.id) == project


def test_delete_leaf_does_not_depend_on_unrelated_hierarchy_validity(tmp_path):
    repository = ProjectRepository(tmp_path / "projects")
    root = repository.create("Root")
    parent = repository.create("Parent", parent_id=root.id)
    leaf = repository.create("Leaf", parent_id=parent.id)
    # A broken, unrelated parent link must not prevent a safe leaf deletion.
    _write_project(repository.directory, ROOT_A, parent_id=ROOT_B)
    with pytest.raises(ProjectRepositoryError, match="missing parent"):
        repository.projects()
    with pytest.raises(ProjectDeleteError, match="child"):
        repository.delete(parent.id, expected_generation=parent.generation)
    repository.delete(leaf.id, expected_generation=leaf.generation)
    with pytest.raises(KeyError):
        repository.project(leaf.id)
    assert repository.project(parent.id) == parent
    assert repository.project(ROOT_A).parent_id == ROOT_B


def test_hierarchy_validation_is_not_limited_by_python_recursion_depth():
    from kkrunner.projects.repository import validate_hierarchy

    # Leaf first forces a walk through the entire parent chain.
    projects = tuple(
        Project(id=f"{i:032x}", generation=1, name=str(i),
                parent_id=f"{i + 1:032x}" if i < 2500 else None)
        for i in range(1, 2501)
    )
    validate_hierarchy(projects)
    validate_hierarchy((*projects, Project(id=ROOT_A, generation=1, name="Branch",
                                          parent_id=projects[0].id)))
    with pytest.raises(ProjectRepositoryError, match="cycle"):
        validate_hierarchy((*projects[:-1], projects[-1].modify(parent_id=projects[0].id)))
    with pytest.raises(ProjectRepositoryError, match="missing parent"):
        validate_hierarchy(projects[:-1])
    with pytest.raises(ProjectRepositoryError, match="Duplicate project id"):
        validate_hierarchy((*projects, projects[0]))


@pytest.mark.parametrize("field", ["name", "parent_id", "directory"])
def test_each_project_content_change_advances_generation_once(tmp_path, monkeypatch, field):
    repository = ProjectRepository(tmp_path / "projects")
    parent = repository.create("Parent")
    original = repository.create("Original")
    changes = {"name": "Renamed", "parent_id": parent.id, "directory": tmp_path / "work"}
    edited = original.modify(**{field: changes[field]})
    saved = repository.save(edited, expected_generation=original.generation)
    assert saved.generation == original.generation + 1
    assert getattr(saved, field) == getattr(edited, field)
    assert repository.project(original.id) == saved

    def unexpected(*args, **kwargs):
        pytest.fail("Identical project content must not be written again")

    monkeypatch.setattr(repository, "_write", unexpected)
    assert repository.save(edited, expected_generation=original.generation, overwrite=True) == saved
    assert repository.save(saved, expected_generation=saved.generation) == saved


def test_project_serialization_uses_declared_schema_for_subclasses(tmp_path):
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class ExtendedProject(Project):
        client_note: str = "not persistent"

    repository = ProjectRepository(tmp_path / "projects")
    original = repository.create("Original")
    edited = ExtendedProject(original.id, original.generation, "Renamed")
    saved = repository.save(edited, expected_generation=original.generation)
    expected = Project(original.id, original.generation + 1, "Renamed")
    assert saved.generation == expected.generation
    assert repository.project(original.id) == expected
    assert repository.projects() == (expected,)
    assert json.loads(repository._json_path(original.id).read_text(encoding="utf-8")) == {
        "schema_version": 2, "id": expected.id, "generation": expected.generation,
        "name": expected.name, "parent_id": None, "directory": None,
    }
