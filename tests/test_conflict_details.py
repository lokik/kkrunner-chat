"""Collision reporting exposes exact (or conservatively overlapping) file paths."""
from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from tests._helpers import named_outputs
import pytest

from kkrunner import RunManager, RunStore
from kkrunner.files import FileEntry, FileManifest, OutputFiles
from kkrunner.runs.conflicts import FileReference, conflicting_files, submission_conflicts


@pytest.mark.parametrize("memory, filesystem", [(False, "host"), (True, "shared"), (False, "separate")])
def test_reservations_report_all_conflicts_and_skip_history_for_empty_footprints(tmp_path, monkeypatch, memory, filesystem):
    from kkrunner import MemoryRunStore
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget
    from kkrunner.runs import DuplicateSubmissionError

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)

    key = None if filesystem == "host" else "shared"
    def record(*names, host="cluster", filesystem_id=key):
        return RunRecord.new(store=store, directory=tmp_path, remote_directory="/work",
            target=SshTarget(host), files=FileManifest(
                outputs=OutputFiles(uncollected=tuple(FileEntry(remote_path="/work/" + name) for name in names)),
                mapping=FileMapping(tmp_path, "/work", filesystem_id=filesystem_id)))

    first = reserve_submitting(manager, record("first.out", "another.out"))
    second = reserve_submitting(manager, record("second.out"))
    third = reserve_submitting(manager, record("third.out", host="other",
        filesystem_id=key if filesystem == "shared" else "other" if key else None))
    fourth = reserve_submitting(manager, record("fourth.out", host="user@CLUSTER",
        filesystem_id="other" if filesystem == "separate" else key))
    reserve_submitting(manager, record("unrelated.out"))
    candidate = record("first.out", "another.out", "second.out", "third.out", "fourth.out")
    expected = (first, second, third, fourth) if filesystem == "shared" else (first, second, fourth) if filesystem == "host" else (first, second)
    with pytest.raises(DuplicateSubmissionError) as error:
        reserve_submitting(manager, candidate)
    assert {r.key for r in error.value.conflicts} == {r.key for r in manager.conflicts(candidate)} == {r.key for r in expected}
    assert manager.conflicts(first) == ()
    assert len(conflicting_files(candidate, first)) == 2
    assert error.value.file_conflicts == {r.key: conflicting_files(candidate, r) for r in expected}

    monkeypatch.setattr(store, "active_records", lambda *a, **k: pytest.fail("Empty footprint scanned history"))
    empty = RunRecord.new(store=store, directory=tmp_path)
    assert manager.conflicts(empty) == ()
    assert store.get(reserve_submitting(manager, empty).id).id == empty.id


@pytest.mark.parametrize("left_kind, left, right_kind, right, expected", [
    ("pattern", "nested/**/*.dat", "stream", "nested/one.dat", True),
    ("pattern", "nested/*.dat", "stream", "nested/deep/one.dat", False),
    ("pattern", "nested/**/*.dat", "stream", "nested/deep/one.dat", True),
    ("directory", "tree", "stream", "tree/.hidden/deep.dat", True),
    ("stream", "result[1].log", "stream", "result1.log", False),
    ("stream", "result[1].log", "stream", "result[1].log", True),
    ("stream", "result*.log", "stream", "result2.log", False),
    ("stream", "result[1].log", "pattern", "result*.log", True),
    ("directory", "tree[1]", "pattern", "tree*/**/*.dat", True),
    ("directory", "tree[1]", "pattern", "tree[1]/*.dat", False),
    ("directory", "tree[1]", "pattern", "tree[[]1]/**/*.dat", True),
    ("directory", "tree[1]", "pattern", "tree[[]1]/.hidden/*.dat", True),
    ("directory", "tree[1]", "file", "tree[1]/.hidden/data", True),
    ("directory", "tree[1]", "file", "tree1/data", False),
    ("directory", "tree[1]", "directory", "tree[1]/nested", True),
    ("directory", "tree[1]", "directory", "tree2", False),
    ("directory", "tree[1]", "directory", ".", True),
    ("pattern", "spectrum-*.dat", "pattern", "spectrum-?.dat", True),
    ("pattern", "bsf-*.dat", "pattern", "dos-*.dat", False),
    ("pattern", "project[[]1]/*.dat", "pattern", "project[[]2]/*.dat", False),
    ("pattern", "project[*]/*.dat", "pattern", "project[?]/*.dat", False),
    ("pattern", "project[*]/*.dat", "pattern", "project[*]/result*.dat", True),
    ("pattern", "literal", "pattern", "literal-extra", False),
])
def test_reference_overlaps_preserves_literal_and_expanded_path_semantics(
    tmp_path, left_kind, left, right_kind, right, expected,
):
    def reference(kind, name):
        return FileReference(str(tmp_path / name), pattern=kind == "pattern", directory=kind == "directory")

    first, second = reference(left_kind, left), reference(right_kind, right)
    assert first.overlaps(second) == expected
    assert second.overlaps(first) == expected


@pytest.mark.parametrize("memory, directory, root, with_files", [
    (False, None, None, False), (True, "/work", None, True),
    (False, None, "/work", True), (True, "~/work", "/work", False),
    (False, "/work", "~/work", True), (True, "/work/../work", "/work", True),
    (False, "/work", "/scratch/../work", False),
    (False, "/work", "/work//job", False), (True, "/work", "noncanonical-local", False),
])
def test_remote_file_namespace_is_validated_at_history_and_reservation_boundaries(
    tmp_path, memory, directory, root, with_files,
):
    from kkrunner import MemoryRunStore
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = RunRecord.new(
        directory=tmp_path, target=SshTarget("cluster"),
        remote_directory=directory,
        files=FileManifest(
            outputs=named_outputs(stdout=FileEntry(
                tmp_path / "result", "/work/result" if root else None) if with_files else None),
            mapping=(FileMapping(tmp_path / ".." / tmp_path.name, "/work") if root == "noncanonical-local"
                     else FileMapping(tmp_path, root) if root else None)),
    )
    for operation in (manager.conflicts, manager.reserve, store.save):
        with pytest.raises(ValueError, match="committed file mapping and working directory"):
            operation(record)
    with pytest.raises(ValueError, match="committed file mapping and working directory"):
        RunRecord.from_dict(record.to_dict())
    assert store.runs() == ()


@pytest.mark.parametrize("scoped", [False, True])
def test_conflict_scan_refreshes_aliases_between_scans(tmp_path, scoped):
    from kkrunner import MemoryRunStore
    from kkrunner.runs import DuplicateSubmissionError

    manager = RunManager(MemoryRunStore() if scoped else RunStore(tmp_path / "runs"))
    first, second, alias = (tmp_path / name for name in ("first", "second", "alias"))
    if scoped:
        first.mkdir()
        second.mkdir()
    alias.symlink_to(first, target_is_directory=scoped)

    def record(path):
        files = (FileManifest(input_declarations=(FileEntry(local_path=str(path / "file")),))
                 if scoped else FileManifest(outputs=OutputFiles(declarations=(FileEntry(str(path)),), stdout_index=0)))
        return RunRecord.new(store=manager.store, directory=tmp_path, files=files)

    def retarget():
        alias.unlink()
        alias.symlink_to(second, target_is_directory=scoped)

    if scoped:
        with manager.file_mutation((FileEntry(local_path=str(alias), kind="directory"),)):
            with pytest.raises(DuplicateSubmissionError) as error:
                reserve_submitting(manager, record(first))
            scope, = error.value.conflicts
            assert manager.file_reference_records() == ()
            assert not manager.conflicts(record(second))
            retarget()
            assert not manager.conflicts(record(first))
            assert manager.conflicts(record(second)) == (scope,)
        assert not manager.conflicts(record(second))
    else:
        first, second = reserve_submitting(manager, record(first)), reserve_submitting(manager, record(second))
        candidate = record(alias)
        assert manager.conflicts(candidate) == (first,)
        alias.unlink()
        alias.symlink_to(tmp_path / "second")
        with pytest.raises(DuplicateSubmissionError) as error:
            reserve_submitting(manager, candidate)
        assert error.value.conflicts == (second,)


@pytest.mark.parametrize("path, pattern, hidden, prefix, expected", [
    ("tree/a.dat", "tree/*.dat", False, False, True),
    ("tree/nested/a.dat", "tree/*.dat", False, False, False),
    ("tree/.a.dat", "tree/*.dat", False, False, False),
    ("tree/.a.dat", "tree/*.dat", True, False, True),
    ("tree/.a.dat", "tree/.*.dat", False, False, True),
    ("tree", "tree/*/a.dat", False, True, True),
    ("tree/.hidden", "tree/*/a.dat", False, True, False),
    ("tree/.hidden", "tree/*/a.dat", True, True, True),
    ("tree/a.dat/extra", "tree/*.dat", True, True, False),
    ("tree/a.dat", "tree/**/a.dat", False, False, True),
    ("tree/x/y/a.dat", "tree/**/a.dat", False, False, True),
    ("tree/.hidden/a.dat", "tree/**/a.dat", False, False, False),
    ("tree/x/y", "tree/**/a.dat", False, True, True),
])
def test_component_matching_preserves_glob_and_prefix_semantics(path, pattern, hidden, prefix, expected):
    from kkrunner.files.paths import path_matches

    assert path_matches(path, pattern, include_hidden=hidden, prefix=prefix) is expected


@pytest.mark.parametrize("location, fails, force", [("local", False, False), ("remote", True, False), ("local", False, True)])
def test_destructive_scope_protects_only_selected_namespace_in_both_directions(tmp_path, location, fails, force):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from dataclasses import replace
    from kkrunner import RunFileState, RunState
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget
    from kkrunner.runs import DuplicateSubmissionError

    store = RunStore(tmp_path / "runs")
    remote = location != "local"
    peer = RunManager(RunStore(store.directory))
    manager = RunManager(RunStore(tmp_path / "independent") if remote else store)
    owner = store.save(replace(RunRecord.new(store=store, directory=tmp_path, remote_directory="/work",
        target=SshTarget("alias"), files=FileManifest(mapping=FileMapping(tmp_path, "/work", filesystem_id="fs"))),
        state=RunState.FINISHED, file_state=RunFileState.DONE, return_code=0)) if remote else None
    path = "/work/tree[1]" if remote else str(tmp_path / "tree[1]")
    entry = FileEntry(remote_path=path, kind="directory") if remote else FileEntry(path, kind="directory")

    def record(name, *, read=False, same_namespace=True):
        target = SshTarget("cluster") if remote else None
        member = FileEntry(remote_path="/work/" + name) if remote else FileEntry(tmp_path / name)
        files = FileManifest(input_declarations=(member,) if read else (), outputs=OutputFiles(declarations=() if read else (member,)),
            mapping=FileMapping(tmp_path, "/work", filesystem_id="fs" if same_namespace else "other") if remote else None)
        return RunRecord.new(store=peer.store, directory=tmp_path, remote_directory="/work" if remote else None,
                             target=target, files=files)

    def scope():
        return manager.file_mutation((entry,), remote_of=owner) if remote else manager.file_mutation((entry,))

    invalid = FileEntry(remote_path="relative") if remote else FileEntry(local_path="relative")
    with pytest.raises(ValueError, match="canonical absolute paths"):
        with manager.file_mutation((invalid,), remote_of=owner):
            pytest.fail("An unprepared name cannot be reserved")

    reader = record("tree[1]/input", read=True)
    writer = record("tree[1]/result")
    unrelated = record("tree1/result")
    active = reserve_submitting(peer, reader)
    if remote:
        with manager.file_mutation((FileEntry(remote_path="/work/unrelated"),), remote_of=owner):
            assert not manager.conflicts(active)
    with pytest.raises(DuplicateSubmissionError) as error:
        with scope():
            pytest.fail("Cannot mutate a parent of active input")
    assert error.value.conflicts == (active,)
    peer.forget(active, force=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(OSError, match="mutation failed") if fails else nullcontext():
            with scope():
                assert peer.file_reference_records() == ((owner,) if remote else ())
                for candidate in (reader, writer):
                    with pytest.raises(DuplicateSubmissionError):
                        pool.submit(peer.reserve, candidate).result(timeout=5)
                assert pool.submit(peer.reserve, unrelated).result(timeout=5).id == unrelated.id
                assert set(record.key for record in peer.file_reference_records()) == set(record.key for record in peer.store.runs())
                if remote:
                    assert not peer.conflicts(record("tree[1]/result", same_namespace=False))
                    # An unrelated local pathname is not a target namespace.
                    local = RunRecord.new(directory=tmp_path, files=FileManifest(
                        outputs=OutputFiles(declarations=(FileEntry(tmp_path / "tree[1]/result"),))))
                    assert not peer.conflicts(local)
                if force:
                    reservation, = peer.conflicts(writer)
                    assert manager.forget(reservation, force=True) == reservation
                    assert pool.submit(peer.reserve, writer).result(timeout=5).id == writer.id
                if fails:
                    raise OSError("mutation failed")
        if not force:
            assert pool.submit(peer.reserve, writer).result(timeout=5).id == writer.id


@pytest.mark.parametrize("materialized, filesystem", [
    (False, "local"), (True, "local"), (True, "separate"), (True, "shared"),
])
def test_processing_reserves_only_selected_content_and_directory_members(tmp_path, materialized, filesystem):
    from dataclasses import replace
    from kkrunner import RunFileState, RunState
    from kkrunner.files.versions import FileVersion
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget

    def entry(name, **kwargs):
        return FileEntry(tmp_path / name, "/work/" + name if filesystem != "local" else None, **kwargs)

    def versioned(name, **kwargs):
        return entry(name, version=FileVersion(None), **kwargs)

    actual = tmp_path / "actual"
    actual.mkdir()
    (tmp_path / "tree[1]").symlink_to(actual, target_is_directory=True)
    (tmp_path / "input-dir").mkdir()
    (tmp_path / "literal-dir").mkdir()
    (tmp_path / "input-alias").symlink_to(tmp_path / "literal-dir", target_is_directory=True)
    (tmp_path / "input-alias/data[1]").symlink_to(tmp_path / "actual-file")
    inputs = (versioned("input"), entry("input-dir", kind="directory", availability_state="available"),
              versioned("input-alias/data[1]"), entry("unused"))
    # Before materialization, even a version on a declaration is not captured input evidence.
    files = FileManifest(input_declarations=None if materialized else inputs,
        input_members=inputs if materialized else (),
        outputs=named_outputs(
            (versioned("output"), entry("tree[1]", kind="directory", availability_state="available"),
             entry("missing-dir", kind="directory", availability_state="skipped")),
            uncollected=(versioned("scratch"),),
            caches=(entry("cache-dir", kind="directory"), entry("cache[1].dat", availability_state="available"),
                    FileEntry(remote_path="/remote/only")),
            stdout=versioned("stdout"), captured_at="2026-12-01T12:00:00+00:00", concrete=True))
    manager = RunManager(RunStore(tmp_path / "runs"))
    execution = {}
    if filesystem != "local":
        execution = dict(target=SshTarget("cluster"), remote_directory="/work")
        files = replace(files, mapping=FileMapping(tmp_path, "/work", filesystem_id="fs",
                                                   shared_filesystem=filesystem == "shared"))
    record = replace(RunRecord.new(store=manager.store, directory=tmp_path, files=files, processing_required=True, **execution),
                     state=RunState.FINISHED, file_state=RunFileState.READY)
    for name, expected in (("input", materialized), ("input-dir/child", materialized), ("unused", False),
                           ("input-alias/data[1]", materialized), ("literal-dir/data[1]", materialized),
                           ("actual-file", materialized), ("literal-dir/data1", False),
                           ("output", True), ("stdout", True), ("scratch", False),
                           ("tree[1]/child", True), ("actual/child", True), ("tree1/child", False),
                           ("missing-dir/child", False), ("cache-dir/child", True), ("cache[1].dat", True)):
        writer = RunRecord.new(store=manager.store, directory=tmp_path,
                                    files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(tmp_path / name),), stdout_index=0)))
        assert submission_conflicts(record, writer) is expected
        assert submission_conflicts(writer, record) is expected
        if filesystem != "local":
            remote_writer = RunRecord.new(store=manager.store,
                directory=tmp_path / "other", target=SshTarget("peer"), remote_directory="/work",
                files=FileManifest(
                    outputs=OutputFiles(declarations=(FileEntry(remote_path="/work/" + name),)),
                    mapping=FileMapping(tmp_path / "other", "/work", filesystem_id="fs")),
            )
            # Target namespace is lexical; aliases are resolved only for local paths.
            remote_expected = expected and filesystem == "shared" and name not in ("actual-file", "actual/child", "literal-dir/data[1]")
            assert submission_conflicts(record, remote_writer) is remote_expected


@pytest.mark.parametrize("mapping_root", ["alias", "parent", "none", "escaped"])
def test_literal_mapping_root_alias_has_same_exclusion_and_reservation_semantics(tmp_path, mapping_root):
    import glob
    from kkrunner.files import FileMapping
    from kkrunner.files.availability import output_exclusion
    from kkrunner.files.snapshots import check_destination
    from kkrunner.targets import SshTarget

    actual = tmp_path / "project[1]"
    actual.mkdir()
    alias = tmp_path / ("mount[2]" if mapping_root == "escaped" else "mount")
    alias.symlink_to(actual, target_is_directory=True)
    root = alias if mapping_root == "alias" else tmp_path
    prefix = glob.escape(str(alias)) if mapping_root == "escaped" else str(alias)
    files = FileManifest(
        mapping=None if mapping_root == "none" else FileMapping(root, "/work"),
        outputs=OutputFiles(caches=(FileEntry(prefix + "/result*.dat", kind="pattern"),)),
    )
    record = RunRecord.new(directory=alias, files=files)
    excluded = output_exclusion(files, files.inputs)
    source = tmp_path / "snapshot-source"
    for path, expected in ((alias / "result.dat", True),
                           (actual / "result.dat", True),
                           (tmp_path / "project1" / "result.dat", False),
                           (actual / "other.dat", False)):
        writer = RunRecord.new(directory=tmp_path, files=FileManifest(
            outputs=OutputFiles(declarations=(FileEntry(path),)),
        ))
        assert submission_conflicts(record, writer) is expected
        assert excluded(path) is expected
        if expected:
            with pytest.raises(ValueError, match="overlaps"):
                check_destination(files, source, path)
        else:
            assert check_destination(files, source, path) == path

    # Independent of the local alias spelling; exercise the remote root matrix only once.
    if mapping_root != "alias":
        return
    for shared in (False, True):
        mapping = FileMapping(actual, "/work[1]", filesystem_id="fs", shared_filesystem=shared)
        owner = RunRecord.new(directory=actual, remote_directory="/work[1]", target=SshTarget("cluster"),
            files=FileManifest(mapping=mapping, outputs=OutputFiles(declarations=(
                FileEntry(actual / "*.dat", "/work[1]/*.dat", kind="pattern"),))))
        for remote_root, expected in (("/work[1]", True), ("/work1", False)):
            writer = RunRecord.new(directory=actual, remote_directory="/work[1]", target=SshTarget("peer"),
                files=FileManifest(mapping=mapping, outputs=OutputFiles(declarations=(
                    FileEntry(remote_path=remote_root + "/new.dat"),))))
            assert submission_conflicts(owner, writer) is expected
            assert submission_conflicts(writer, owner) is expected
