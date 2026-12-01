"""Collision reporting exposes exact (or conservatively overlapping) file paths."""
from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from kkrunner import FilePlan
import pytest

from kkrunner import RunManager, RunStore
from kkrunner.files import FileEntry, FileManifest, OutputFiles
from kkrunner.runs.conflicts import FileReference, conflicting_files, file_reference_overlaps, submission_conflicts


def test_file_conflict_details_include_access_and_path(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    first = RunRecord.new(store=manager.store,
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(stdout=FileEntry(str(tmp_path / "shared.out")))),
    )
    second = RunRecord.new(store=manager.store,
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(stdout=FileEntry(str(tmp_path / "shared.out")))),
    )
    details = conflicting_files(first, second)
    assert submission_conflicts(first, second)
    assert len(details) == 1
    item = details[0]
    assert item.namespace == "local"
    assert item.first_path == item.second_path == str(tmp_path / "shared.out")
    assert item.first_access == item.second_access == "write"


def test_rejected_reservation_reports_all_conflicting_runs(tmp_path):
    from kkrunner.runs import DuplicateSubmissionError

    manager = RunManager(RunStore(tmp_path / "runs"))

    def record(*names):
        return RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest(
            outputs=OutputFiles(tuple(FileEntry(str(tmp_path / name)) for name in names)),
        ))

    first = reserve_submitting(manager, record("first.out", "another.out"))
    second = reserve_submitting(manager, record("second.out"))
    reserve_submitting(manager, record("unrelated.out"))
    candidate = record("first.out", "another.out", "second.out")

    with pytest.raises(DuplicateSubmissionError) as error:
        reserve_submitting(manager, candidate)

    assert set(r.key for r in error.value.conflicts) == {first.key, second.key}
    assert error.value.conflicts == manager.conflicts(candidate) == (first, second)
    assert manager.conflicts(first) == ()
    assert len(conflicting_files(candidate, first)) == 2
    assert error.value.file_conflicts == {
        r.key: conflicting_files(candidate, r) for r in (first, second)
    }


@pytest.mark.parametrize("memory", [False, True])
def test_empty_reservation_does_not_read_active_history(tmp_path, monkeypatch, memory):
    from kkrunner.runs.memory_store import MemoryRunStore

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    reserve_submitting(manager, RunRecord.new(store=manager.store,
        directory=tmp_path, files=FileManifest(outputs=OutputFiles(stdout=FileEntry(str(tmp_path / "out")))),
    ))
    candidate = RunRecord.new(store=manager.store, directory=tmp_path)

    def unexpected(*args, **kwargs):
        pytest.fail("An empty file footprint must not enumerate active records")

    monkeypatch.setattr(store, "runs", unexpected)
    assert manager.conflicts(candidate) == ()
    reserved = reserve_submitting(manager, candidate)
    assert store.get(reserved.id) == reserved


def test_remote_only_footprint_still_checks_active_history(tmp_path):
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget

    manager = RunManager(RunStore(tmp_path / "runs"))

    def record():
        return RunRecord.new(store=manager.store,
            directory=tmp_path, remote_directory="/work", target=SshTarget("cluster"),
            files=FileManifest(
                outputs=OutputFiles((FileEntry(remote_path="/work/out", collect=False),)),
                mapping=FileMapping(str(tmp_path), "/work"),
            ),
        )

    active = reserve_submitting(manager, record())
    assert manager.conflicts(record()) == (active,)


@pytest.mark.parametrize("first_write,second_write,expected", [
    (False, False, False), (True, False, True),
    (False, True, True), (True, True, True),
])
@pytest.mark.parametrize("remote", [False, True])
def test_conflict_decision_and_details_share_access_rules(tmp_path, first_write, second_write, expected, remote):
    from kkrunner.files.manifest import FileMapping
    from kkrunner.runs.conflicts import conflicting_files, submission_conflicts
    from kkrunner.targets import SshTarget

    from kkrunner import MemoryRunStore
    from kkrunner.runs import DuplicateSubmissionError

    manager = RunManager(MemoryRunStore())
    records = []
    for index, write in enumerate((first_write, second_write)):
        local = tmp_path / str(index)
        target_path = "/work/result.dat" if remote else None
        entry = FileEntry((local if remote else tmp_path / "shared") / "result.dat", target_path)
        mapping = FileMapping(local, "/work") if remote else None
        files = FileManifest(
            inputs=() if write else (entry,),
            outputs=OutputFiles((entry,) if write else ()),
            mapping=mapping, input_sync="never",
        )
        records.append(RunRecord.new(
            store=manager.store, directory=local, files=files,
            target=SshTarget("cluster") if remote else None,
            remote_directory="/work" if remote else None,
        ))
    left, right = records
    details = conflicting_files(left, right)
    assert bool(details) == submission_conflicts(left, right) == expected
    assert submission_conflicts(right, left) == expected
    if expected:
        assert {detail.namespace for detail in details} == {"target" if remote else "local"}
        assert all(detail.first_access == "write" or detail.second_access == "write" for detail in details)
    active = reserve_submitting(manager, left)
    if expected:
        with pytest.raises(DuplicateSubmissionError) as error:
            reserve_submitting(manager, right)
        assert error.value.conflicts == (active,)
    else:
        assert reserve_submitting(manager, right).state.value == "submitting"


def test_unrelated_output_files_have_no_conflict_details(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    first = RunRecord.new(store=manager.store,
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(stdout=FileEntry(str(tmp_path / "first.out")))),
    )
    second = RunRecord.new(store=manager.store,
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(stdout=FileEntry(str(tmp_path / "second.out")))),
    )
    assert not submission_conflicts(first, second)
    assert conflicting_files(first, second) == ()


@pytest.mark.parametrize("path,reference,directory,expected", (
    ("/scratch/Fe.dos", FileReference("/scratch/*.dos", pattern=True), False, True),
    ("/scratch/Fe.dos", FileReference("/scratch/*.out", pattern=True), False, False),
    ("/scratch/job", FileReference("/scratch/job/*.dos", pattern=True), True, True),
    ("/scratch/job/a.dat", FileReference("/scratch/job", directory=True), False, True),
    ("/scratch/job", FileReference("/scratch/job2/a.dat"), True, False),
    ("/scratch/tree1", FileReference("/scratch/tree[1]", directory=True), True, False),
    ("/scratch/tree[1]", FileReference("/scratch/tree*/**/*.dat", pattern=True), True, True),
    ("/scratch/tree[1]", FileReference("/scratch/tree2/*.dat", pattern=True), True, False),
    ("/scratch/tree[1]", FileReference("/scratch/tree[1]/*.dat", pattern=True), True, False),
    ("/scratch/tree[1]", FileReference("/scratch/tree[[]1]/*.dat", pattern=True), True, True),
))
def test_cleanup_reference_overlap(path, reference, directory, expected):
    assert file_reference_overlaps(path, reference, directory=directory) == expected


@pytest.mark.parametrize("left_kind, left, right_kind, right, expected", [
    ("pattern", "nested/**/*.dat", "stream", "nested/one.dat", True),
    ("pattern", "nested/*.dat", "stream", "nested/deep/one.dat", False),
    ("pattern", "nested/**/*.dat", "stream", "nested/deep/one.dat", True),
    ("directory", "tree", "stream", "tree/.hidden/deep.dat", True),
    ("stream", "result[1].log", "stream", "result1.log", False),
    ("stream", "result[1].log", "stream", "result[1].log", True),
    ("stream", "result*.log", "stream", "result2.log", False),
    ("stream", "result?.log", "stream", "result?.log", True),
    ("stream", "result[1].log", "pattern", "result*.log", True),
    ("directory", "tree[1]/../tree2", "pattern", "tree[[]1]/**/*.dat", False),
    ("directory", "tree[1]", "pattern", "tree[[]1]/**/*.dat", True),
    ("directory", "tree[1]", "pattern", "tree[[]1]/.hidden/*.dat", True),
    ("directory", "tree[1]", "pattern", "tree1/**/*.dat", False),
    ("input", "input[1]", "stream", "input[1]", True),
    ("input", "input[1]", "stream", "input1", False),
    ("stream", "same.out", "file", "same.out", True),
    ("pattern", "spectrum-*.dat", "pattern", "spectrum-?.dat", True),
    ("pattern", "bsf-*.dat", "pattern", "dos-*.dat", False),
])
def test_reservations_preserve_literal_and_expanded_path_semantics(
    tmp_path, left_kind, left, right_kind, right, expected,
):
    from kkrunner import MemoryRunStore
    from kkrunner.runs import DuplicateSubmissionError

    manager = RunManager(MemoryRunStore())

    def record(kind, name):
        if kind == "input":
            files = FileManifest.from_plan(FilePlan(directory=tmp_path, input_file=name))
        else:
            outputs = (OutputFiles(stdout=FileEntry(tmp_path / name)) if kind == "stream"
                       else OutputFiles((FileEntry(tmp_path / name, kind=kind),)))
            files = FileManifest(outputs=outputs)
        return RunRecord.new(store=manager.store, directory=tmp_path, files=files)

    first, second = record(left_kind, left), record(right_kind, right)
    for a, b in ((first, second), (second, first)):
        assert submission_conflicts(a, b) == expected
        assert bool(conflicting_files(a, b)) == expected
    active = reserve_submitting(manager, first)
    if expected:
        with pytest.raises(DuplicateSubmissionError) as error:
            reserve_submitting(manager, second)
        assert error.value.conflicts == (active,)
    else:
        reserve_submitting(manager, second)


def test_distinct_local_paths_conflict_on_same_target_path(tmp_path):
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget

    manager = RunManager(RunStore(tmp_path / "runs"))

    def record(name):
        local = tmp_path / name
        return RunRecord.new(store=manager.store,
            directory=local, remote_directory="/work", target=SshTarget("cluster"),
            files=FileManifest(
                outputs=OutputFiles(stdout=FileEntry(str(local / "result"), "/work/result")),
                mapping=FileMapping(str(local), "/work"),
            ),
        )

    first, second = record("first"), record("second")
    assert submission_conflicts(first, second)
    details = conflicting_files(first, second)
    assert len(details) == 1
    assert details[0].namespace == "target"
    assert details[0].first_path == details[0].second_path == "/work/result"
    assert details[0].first_access == details[0].second_access == "write"


@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("directory,root", [
    (None, None), ("/work", None), (None, "/work"),
    ("~/work", "/work"), ("/work", "~/work"), ("/work/../work", "/work"),
    ("/work", "/scratch/../work"),
])
@pytest.mark.parametrize("with_files", [False, True])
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
            outputs=OutputFiles(stdout=FileEntry(
                tmp_path / "result", "/work/result" if root else None) if with_files else None),
            mapping=FileMapping(tmp_path, root) if root else None,
        ),
    )
    for operation in (manager.conflicts, manager.reserve, store.save):
        with pytest.raises(ValueError, match="committed file mapping and working directory"):
            operation(record)
    with pytest.raises(ValueError, match="committed file mapping and working directory"):
        RunRecord.from_dict(record.to_dict())
    assert store.runs() == ()


@pytest.mark.parametrize("state", ["DONE", "FAILED", "POSTPROCESSED"])
def test_terminal_files_are_references_not_reservations(tmp_path, state):
    from dataclasses import replace
    from kkrunner import RunFileState, RunState
    from kkrunner.runs.conflicts import referenced_paths

    path = tmp_path / "result"
    candidate = RunRecord.new(directory=tmp_path, files=FileManifest(
        outputs=OutputFiles((FileEntry(path),)),
    ))
    historical = replace(candidate, state=RunState.FINISHED, file_state=RunFileState[state])
    assert referenced_paths(historical, remote=False) == {FileReference(str(path))}
    assert not conflicting_files(candidate, historical)
    assert not conflicting_files(historical, candidate)


def test_literal_directory_reserves_its_tree_not_a_similarly_named_tree(tmp_path):
    from kkrunner.runs.conflicts import referenced_paths

    manager = RunManager(RunStore(tmp_path / "runs"))
    directory = tmp_path / "tree[1]"
    first = RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest(
        outputs=OutputFiles((FileEntry(str(directory), kind="directory"),))))
    references = referenced_paths(first)
    for path, expected in ((directory / ".hidden" / "data", True),
                           (tmp_path / "tree1" / "data", False)):
        second = RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest(
            outputs=OutputFiles(stdout=FileEntry(str(path)))))
        assert submission_conflicts(first, second) == expected
        assert any(file_reference_overlaps(str(path), ref) for ref in references) == expected


def test_directory_reservations_and_cleanup_agree_for_literal_names(tmp_path):
    from kkrunner.runs.conflicts import referenced_paths

    manager = RunManager(RunStore(tmp_path / "runs"))
    first = RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest(
        outputs=OutputFiles((FileEntry(tmp_path / "tree[1]", kind="directory"),))))
    for name, expected in (("tree1", False), ("tree[1]", True),
                           ("tree[1]/nested", True), ("tree[1]/../tree2", False),
                           (".", True)):
        path = tmp_path / name
        second = RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest(
            outputs=OutputFiles((FileEntry(path, kind="directory"),))))
        assert submission_conflicts(first, second) == expected
        assert submission_conflicts(second, first) == expected
        assert any(file_reference_overlaps(str(path), ref, directory=True)
                   for ref in referenced_paths(first, remote=False)) == expected


@pytest.mark.parametrize("policy", ["changed", "never"])
def test_cache_read_write_conflicts_respect_separate_filesystem_policy(tmp_path, policy):
    from kkrunner.files.manifest import FileMapping
    from kkrunner.targets import SshTarget

    manager = RunManager(RunStore(tmp_path / "runs"))
    entry = FileEntry(str(tmp_path / "cache.dat"), "/work/cache.dat")
    mapping = FileMapping(str(tmp_path), "/work")
    cached = RunRecord.new(store=manager.store,
        directory=tmp_path, remote_directory="/work", target=SshTarget("cluster"),
        files=FileManifest(outputs=OutputFiles(caches=(entry,)), mapping=mapping, output_sync=policy),
    )
    writer = RunRecord.new(store=manager.store,
        directory=tmp_path, remote_directory="/work", target=SshTarget("cluster"),
        files=FileManifest(outputs=OutputFiles((entry,)), mapping=FileMapping(str(tmp_path), "/work")),
    )
    expected = {("target", "read", "write"), ("target", "write", "write"),
                ("local", "read", "write")}
    if policy == "changed":
        expected.add(("local", "write", "write"))
    assert {(item.namespace, item.first_access, item.second_access)
            for item in conflicting_files(cached, writer)} == expected


def test_conflict_scan_refreshes_aliases_between_scans(tmp_path):
    from kkrunner.runs import DuplicateSubmissionError

    manager = RunManager(RunStore(tmp_path / "runs"))

    def record(path):
        return RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest(
            outputs=OutputFiles(stdout=FileEntry(str(path))),
        ))

    first_path, second_path = tmp_path / "first", tmp_path / "second"
    first = reserve_submitting(manager, record(first_path))
    second = reserve_submitting(manager, record(second_path))
    alias = tmp_path / "alias"
    alias.symlink_to(first_path)
    candidate = record(alias)
    assert manager.conflicts(candidate) == (first,)

    alias.unlink()
    alias.symlink_to(second_path)
    with pytest.raises(DuplicateSubmissionError) as error:
        reserve_submitting(manager, candidate)
    assert error.value.conflicts == (second,)


def test_conflict_scan_matches_target_host_aliases(tmp_path):
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget

    manager = RunManager(RunStore(tmp_path / "runs"))

    def record(name, host):
        local = tmp_path / name
        return RunRecord.new(store=manager.store,
            directory=local, remote_directory="/work", target=SshTarget(host),
            files=FileManifest(
                outputs=OutputFiles(stdout=FileEntry(str(local / "result"), "/work/result")),
                mapping=FileMapping(str(local), "/work"),
            ),
        )

    candidate = record("candidate", "cluster")
    first = record("first", "cluster")
    second = record("second", "other")
    third = record("third", "user@CLUSTER")
    from kkrunner.runs.conflicts import conflicting_runs

    assert [other for other, _ in conflicting_runs(
        candidate, (first, second, third),
    )] == [first, third]


def test_local_reservations_do_not_load_ssh(tmp_path):
    import subprocess
    import sys

    code = """
import sys
from pathlib import Path
from kkrunner import RunManager, RunStore
from kkrunner.files import FileEntry, FileManifest, OutputFiles
from kkrunner.runs.conflicts import filesystem_namespace
from kkrunner.runs.records import RunRecord

root = Path(sys.argv[1])
manager = RunManager(RunStore(root / "runs"))
files = FileManifest(outputs=OutputFiles(stdout=FileEntry(root / "shared.out")))
first = manager.reserve(RunRecord.new(store=manager.store, directory=root, files=files)).begin_submission()
second = RunRecord.new(store=manager.store, directory=root, files=files)
assert filesystem_namespace(first) == ("local",)
assert manager.conflicts(second) == (first,)
assert "kkrunner.targets.implementations.ssh.target" not in sys.modules

from kkrunner import SshTarget
remote = RunRecord.new(store=manager.store, directory=root, target=SshTarget("user@CLUSTER"),
                            remote_directory="/scratch")
assert filesystem_namespace(remote) == ("ssh", "cluster")
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True, timeout=10)


def test_history_reuses_projected_entry_aliases_for_captured_versions(tmp_path, monkeypatch):
    from kkrunner.files.versions import FileVersion
    from kkrunner.runs import conflicts

    actual = tmp_path / "actual"
    alias = tmp_path / "data[1]"
    alias.symlink_to(actual)
    record = RunRecord.new(store=None, directory=tmp_path, files=FileManifest(
        inputs_materialized=True, inputs=(FileEntry(alias, version=FileVersion(alias, None)),),
    ))
    original = conflicts.local_path_identities
    calls = []

    def project(path):
        calls.append(str(path))
        return original(path)

    monkeypatch.setattr(conflicts, "local_path_identities", project)
    assert conflicts.referenced_paths(record, remote=False) == {
        FileReference(str(alias)), FileReference(str(actual)),
    }
    assert calls == [str(alias)]


def test_history_relative_entry_has_one_captured_path(tmp_path, monkeypatch):
    from dataclasses import replace
    from kkrunner import RunFileState, RunState
    from kkrunner.files.versions import FileVersion
    from kkrunner.runs.conflicts import referenced_paths

    monkeypatch.chdir(tmp_path)
    captured = tmp_path / "data[1]"
    directory = tmp_path / "other"
    record = replace(
        RunRecord.new(store=None, directory=directory, files=FileManifest(
            inputs_materialized=True, inputs=(FileEntry("data[1]", version=FileVersion(captured, None)),),
            outputs=OutputFiles(captured_at="2026-11-29T12:00:00+00:00", materialized=True),
        )),
        state=RunState.FINISHED, file_state=RunFileState.READY,
    )
    declared = directory / "data[1]"
    assert referenced_paths(record, remote=False) == {FileReference(str(captured))}
    for path, expected in ((captured, True), (declared, False)):
        writer = RunRecord.new(store=None, directory=directory, files=FileManifest(
            outputs=OutputFiles(stdout=FileEntry(path)),
        ))
        assert submission_conflicts(record, writer) == expected
        assert submission_conflicts(writer, record) == expected


def test_captured_file_references_preserve_literal_directory_aliases(tmp_path):
    from dataclasses import replace

    from kkrunner import RunFileState, RunState
    from kkrunner.files.versions import FileVersion
    from kkrunner.runs.conflicts import referenced_paths

    actual = tmp_path / "actual"
    actual.mkdir()
    alias = tmp_path / "tree[1]"
    alias.symlink_to(actual, target_is_directory=True)
    literal = tmp_path / "data[1]"
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = replace(
        RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True, files=FileManifest(
            inputs_materialized=True, inputs=(FileEntry(literal, version=FileVersion(literal, None)),),
            outputs=OutputFiles((FileEntry(alias, kind="directory", availability_state="available"),),
                                captured_at="2026-11-29T12:00:00+00:00", materialized=True),
        )),
        state=RunState.FINISHED, file_state=RunFileState.READY,
    )
    assert referenced_paths(record, remote=False) == {
        FileReference(str(alias), directory=True),
        FileReference(str(actual), directory=True),
        FileReference(str(literal)),
    }

    for path, expected in ((alias / "child", True), (actual / "child", True),
                           (literal, True), (tmp_path / "data1", False)):
        writer = RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest(outputs=OutputFiles(stdout=FileEntry(path))))
        assert submission_conflicts(record, writer) == expected
        assert submission_conflicts(writer, record) == expected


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


def test_scoped_local_mutation_rechecks_aliases_and_directory_overlaps(tmp_path):
    from kkrunner import MemoryRunStore
    from kkrunner.runs import DuplicateSubmissionError

    manager = RunManager(MemoryRunStore())
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(first, target_is_directory=True)

    def reader(root):
        return RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest(
            inputs=(FileEntry(local_path=str(root / "file")),),
        ))

    with manager.file_mutation((FileEntry(local_path=str(alias), kind="directory"),)):
        with pytest.raises(DuplicateSubmissionError) as error:
            reserve_submitting(manager, reader(first))
        scope, = error.value.conflicts
        assert manager.file_reference_records() == ()
        assert not manager.conflicts(reader(second))
        alias.unlink()
        alias.symlink_to(second, target_is_directory=True)
        assert not manager.conflicts(reader(first))
        assert manager.conflicts(reader(second)) == (scope,)
    assert not manager.conflicts(reader(second))


def test_restore_reservation_has_only_source_reads_and_destination_writes(tmp_path, monkeypatch):
    from dataclasses import replace
    from kkrunner import MemoryRunStore, RunState, RunFileState
    from kkrunner.files import FileMapping
    from kkrunner.runs import files as run_files
    from kkrunner.targets import SshTarget

    manager = RunManager(MemoryRunStore())
    target = SshTarget("cluster")
    source = "/work/source"
    destination = str(tmp_path / "result")
    record = RunRecord.new(store=manager.store,
        directory=tmp_path, remote_directory="/work", target=target,
        files=FileManifest(
            outputs=OutputFiles((FileEntry(destination, source),)),
            mapping=FileMapping(str(tmp_path), "/work", filesystem_id="cluster-fs"),
        ),
    )
    record = manager.store.save(replace(
        record, state=RunState.FINISHED, file_state=RunFileState.DONE, return_code=0,
        execution=record.execution.submitted("historical"),
    ))

    def candidate(*, inputs=(), outputs=(), filesystem_id="cluster-fs"):
        return RunRecord.new(store=manager.store,
            directory=tmp_path, remote_directory="/work", target=target,
            files=FileManifest(inputs=inputs, outputs=OutputFiles(outputs),
                               input_sync="never",
                               mapping=FileMapping(str(tmp_path), "/work", filesystem_id=filesystem_id)),
        )

    reader = RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest(
        inputs=(FileEntry(local_path=destination),),
    ))
    writer = candidate(outputs=(FileEntry(remote_path=source),))
    observed = []

    def download(target, transfers, **kwargs):
        observed.append(transfers)
        assert tuple(transfers) == (destination,)
        assert transfers[destination][0] == source
        # Concurrent reads of the source are safe, writes are not.
        assert not manager.conflicts(candidate(inputs=(FileEntry(remote_path=source),)))
        scope, = manager.conflicts(writer)
        assert not manager.conflicts(candidate(outputs=(FileEntry(remote_path=source),),
                                               filesystem_id="other-fs"))
        assert manager.conflicts(reader) == (scope,)
        assert manager.file_reference_records() == (record,)

    monkeypatch.setattr(run_files, "download_result_files", download)
    assert manager.retrieve_result_files(record) == record
    assert len(observed) == 1
    assert not manager.conflicts(reader)
    assert not manager.conflicts(writer)


@pytest.mark.parametrize("directory, path", [(None, "/work/tree[1]"), ("/work", "tree[1]")])
def test_remote_mutation_reserves_paths_in_target_namespace(tmp_path, directory, path):
    from kkrunner import MemoryRunStore
    from kkrunner.files import FileMapping
    from kkrunner.runs import DuplicateSubmissionError
    from kkrunner.targets import SshTarget

    store = MemoryRunStore()
    manager = RunManager(store)
    owner = RunRecord.new(store=manager.store,
        directory=tmp_path, remote_directory=directory, target=SshTarget("cluster"),
        files=FileManifest(mapping=FileMapping(str(tmp_path), "/work", filesystem_id="cluster-fs")),
    )

    def writer(filesystem_id, name):
        return RunRecord.new(store=manager.store,
            directory=tmp_path, remote_directory="/work", target=SshTarget("cluster"),
            files=FileManifest(
                outputs=OutputFiles((FileEntry(remote_path=name),)),
                mapping=FileMapping(str(tmp_path), "/work", filesystem_id=filesystem_id),
            ),
        )

    matching = writer("cluster-fs", "/work/tree[1]/result")
    with manager.file_mutation((FileEntry(remote_path=path, kind="directory"),), remote_of=owner):
        assert len(manager.conflicts(matching)) == 1
        assert manager.file_reference_records() == ()
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(manager, matching)
        assert not manager.conflicts(writer("cluster-fs", "/work/tree1/result"))
        assert not manager.conflicts(writer("other-fs", "/work/tree[1]/result"))

    assert not manager.conflicts(matching)
    if directory is None:
        with pytest.raises(ValueError, match="target working directory"):
            with manager.file_mutation((FileEntry(remote_path="relative"),), remote_of=owner):
                pytest.fail("A relative path requires a known root")


def test_scoped_mutation_conflicts_with_tracked_access_in_both_directions(tmp_path):
    from kkrunner.runs import DuplicateSubmissionError

    # Different managers of the same store see the same tracked reservations,
    # and share the existing process-local operation scopes.
    first = RunManager(RunStore(tmp_path / "runs"))
    second = RunManager(RunStore(tmp_path / "runs"))
    entry = FileEntry(tmp_path / "input")
    def reader():
        return RunRecord.new(store=first.store, directory=tmp_path, files=FileManifest(inputs=(entry,)))

    with second.file_mutation((entry,)):
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(first, reader())
        reserve_submitting(first, RunRecord.new(store=first.store, directory=tmp_path, files=FileManifest(
            outputs=OutputFiles(stdout=FileEntry(tmp_path / "unrelated"))),
        ))

    active = reserve_submitting(first, reader())
    with pytest.raises(DuplicateSubmissionError) as error:
        with second.file_mutation((entry,)):
            pytest.fail("A tracked reader must exclude a destructive operation")
    assert error.value.conflicts == (active,)


@pytest.mark.parametrize("materialized", [False, True])
@pytest.mark.parametrize("filesystem", ["local", "separate", "shared"])
def test_processing_reserves_only_selected_content_and_directory_members(tmp_path, materialized, filesystem):
    from dataclasses import replace
    from kkrunner import RunFileState, RunState
    from kkrunner.files.versions import FileVersion
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget

    def entry(name, **kwargs):
        return FileEntry(tmp_path / name, "/work/" + name if filesystem != "local" else None, **kwargs)

    def versioned(name, **kwargs):
        return entry(name, version=FileVersion(tmp_path / name, None), **kwargs)

    inputs = (versioned("input"), entry("input-dir", kind="directory", availability_state="available"),
              entry("unused"))
    files = FileManifest(
        inputs_materialized=materialized, inputs=inputs,
        outputs=OutputFiles(
            (versioned("output"), versioned("scratch", collect=False),
             entry("missing-dir", kind="directory", availability_state="skipped")),
            caches=(entry("cache-dir", kind="directory"), entry("cache[1].dat", availability_state="available"),
                    FileEntry(remote_path="/remote/only")),
            stdout=versioned("stdout"), captured_at="2026-12-01T12:00:00+00:00", materialized=True,
        ),
    )
    manager = RunManager(RunStore(tmp_path / "runs"))
    execution = {}
    if filesystem != "local":
        execution = dict(target=SshTarget("cluster"), remote_directory="/work")
        files = replace(files, mapping=FileMapping(tmp_path, "/work", filesystem_id="fs",
                                                   shared_filesystem=filesystem == "shared"))
    record = replace(RunRecord.new(store=manager.store, directory=tmp_path, files=files, processing_required=True, **execution),
                     state=RunState.FINISHED, file_state=RunFileState.READY)
    for name, expected in (("input", materialized), ("input-dir/child", True), ("unused", False),
                           ("output", True), ("stdout", True), ("scratch", False),
                           ("missing-dir/child", False), ("cache-dir/child", True), ("cache[1].dat", True)):
        writer = RunRecord.new(store=manager.store, directory=tmp_path,
                                    files=FileManifest(outputs=OutputFiles(stdout=FileEntry(tmp_path / name))))
        assert submission_conflicts(record, writer) is expected
        assert submission_conflicts(writer, record) is expected
        if filesystem != "local":
            remote_writer = RunRecord.new(store=manager.store,
                directory=tmp_path / "other", target=SshTarget("peer"), remote_directory="/work",
                files=FileManifest(
                    outputs=OutputFiles((FileEntry(remote_path="/work/" + name),)),
                    mapping=FileMapping(tmp_path / "other", "/work", filesystem_id="fs"),
                ),
            )
            remote_expected = expected and filesystem == "shared"
            assert submission_conflicts(record, remote_writer) is remote_expected
            assert submission_conflicts(remote_writer, record) is remote_expected


@pytest.mark.parametrize("preprocessing", [False, True])
def test_empty_scoped_operations_need_no_store_transaction(tmp_path, monkeypatch, preprocessing):
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)

    def unexpected(*args, **kwargs):
        pytest.fail("A file operation without accesses must not acquire store locks")

    monkeypatch.setattr(store, "submission_lock", unexpected)
    scope = (manager.preprocessing_reservation(FilePlan(directory=tmp_path))
             if preprocessing else manager.file_mutation(()))
    with scope:
        assert manager.file_reference_records() == ()


@pytest.mark.parametrize("remote", [False, True])
def test_nonconflicting_readers_need_no_local_identity_queries(tmp_path, monkeypatch, remote):
    from kkrunner.runs import conflicts
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget

    manager = RunManager()
    path = tmp_path / "input"
    kwargs = {}
    files = FileManifest(inputs=(FileEntry(path),))
    if remote:
        kwargs = dict(target=SshTarget("cluster"), remote_directory="/work")
        files = FileManifest(
            inputs=(FileEntry(path, "/work/input"),),
            mapping=FileMapping(tmp_path, "/work"), input_sync="never",
        )

    def unexpected(path):
        pytest.fail(f"Read-only access triggered a local identity query: {path}")

    monkeypatch.setattr(conflicts, "local_path_identities", unexpected)
    first = RunRecord.new(store=manager.store, directory=tmp_path, files=files, **kwargs)
    second = RunRecord.new(store=manager.store, directory=tmp_path, files=files, **kwargs)
    assert conflicting_files(first, second) == ()
    assert not submission_conflicts(first, second)


def test_target_only_collision_does_not_resolve_unrelated_local_reads(tmp_path, monkeypatch):
    from kkrunner.runs import conflicts
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget

    manager = RunManager()

    def record(name):
        return RunRecord.new(store=manager.store,
            directory=tmp_path / name, remote_directory="/work", target=SshTarget("cluster"),
            files=FileManifest(
                inputs=(FileEntry(tmp_path / name / "input", "/work/input"),),
                outputs=OutputFiles((FileEntry(remote_path="/work/out"),)),
                mapping=FileMapping(tmp_path / name, "/work"), input_sync="never",
            ),
        )

    def unexpected(path):
        pytest.fail(f"Target-only collision triggered a local identity query: {path}")

    monkeypatch.setattr(conflicts, "local_path_identities", unexpected)
    first, second = record("first"), record("second")
    assert [(item.namespace, item.first_path, item.second_path)
            for item in conflicting_files(first, second)] == [("target", "/work/out", "/work/out")]
    assert submission_conflicts(first, second)


@pytest.mark.parametrize("shared", [False, True])
def test_mapping_root_is_literal_in_reservations_and_cleanup_references(tmp_path, shared):
    from kkrunner.files import FileMapping
    from kkrunner.runs.conflicts import referenced_paths
    from kkrunner.targets import SshTarget

    local = tmp_path / "mount[1]"
    remote = "/work/project[1]"
    manager = RunManager()
    mapping = FileMapping(local, remote, filesystem_id="fs", shared_filesystem=shared)
    record = RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=SshTarget("cluster"),
        files=FileManifest(
            mapping=mapping,
            outputs=OutputFiles((FileEntry(local / "*.dat", remote + "/*.dat", kind="pattern"),)),
        ),
    )
    for base, on_target in ((str(local), False), (remote, True)):
        refs = referenced_paths(record, remote=on_target)
        reference, = refs
        assert reference.path == base + "/*.dat"
        for root, expected in ((base, True), (base.replace("[1]", "1"), False)):
            name = root + "/result.dat"
            if on_target:
                writer = RunRecord.new(store=manager.store,
                    directory=tmp_path / "peer", remote_directory=remote, target=SshTarget("peer"),
                    files=FileManifest(
                        mapping=FileMapping(tmp_path / "peer", remote, filesystem_id="fs"),
                        outputs=OutputFiles((FileEntry(remote_path=name),)),
                    ),
                )
            else:
                writer = RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest(
                    outputs=OutputFiles((FileEntry(name),)),
                ))
            assert submission_conflicts(record, writer) is expected
            assert submission_conflicts(writer, record) is expected
            assert file_reference_overlaps(name, reference) is expected

def test_save_only_scope_uses_literal_configured_mapping_root(tmp_path):
    from kkrunner.files import FileMapping, FileSpec

    manager = RunManager()
    local = tmp_path / "project[1]"
    plan = FilePlan(directory=local, mapping=FileMapping(local, "/work"),
                    input_file="read.inp", output_file="standalone.out",
                    output_files=(FileSpec("*.dat", kind="pattern", write=True), "future.out"),
                    cache_files=("future.cache",))
    with manager.preprocessing_reservation(plan):
        for root, expected in ((local, True), (tmp_path / "project1", False)):
            writer = RunRecord.new(store=manager.store, directory=root, files=FileManifest(
                outputs=OutputFiles((FileEntry(root / "result.dat"),)),
            ))
            assert bool(manager.conflicts(writer)) is expected
        for name, expected in (("read.inp", True), ("standalone.out", True),
                               ("future.out", False), ("future.cache", False)):
            writer = RunRecord.new(directory=local, files=FileManifest(
                outputs=OutputFiles((FileEntry(local / name),)),
            ))
            assert bool(manager.conflicts(writer)) is expected
    assert not manager.conflicts(RunRecord.new(store=manager.store, directory=local, files=FileManifest(
        outputs=OutputFiles((FileEntry(local / "result.dat"),)),
    )))


def test_literal_mapping_root_alias_has_same_exclusion_and_reservation_semantics(tmp_path):
    from kkrunner.files import FileMapping
    from kkrunner.files.availability import output_exclusion
    from kkrunner.runs.conflicts import referenced_paths

    actual = tmp_path / "project[1]"
    actual.mkdir()
    alias = tmp_path / "mount"
    alias.symlink_to(actual, target_is_directory=True)
    files = FileManifest(
        mapping=FileMapping(alias, "/work"),
        outputs=OutputFiles(caches=(FileEntry(alias / "*.dat", kind="pattern"),)),
    )
    record = RunRecord.new(directory=alias, files=files)
    refs = referenced_paths(record, remote=False)
    excluded = output_exclusion(files)
    for path, expected in ((alias / "result.dat", True),
                           (actual / "result.dat", True),
                           (tmp_path / "project1" / "result.dat", False)):
        writer = RunRecord.new(directory=tmp_path, files=FileManifest(
            outputs=OutputFiles((FileEntry(path),)),
        ))
        assert submission_conflicts(record, writer) is expected
        assert submission_conflicts(writer, record) is expected
        assert any(file_reference_overlaps(str(path), ref) for ref in refs) is expected
        assert excluded(path) is expected
