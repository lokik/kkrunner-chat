from tests._helpers import named_outputs, ordinary_outputs
from ._helpers import input_version, input_versions
from tests._helpers import execution_configuration

from ._helpers import collect_fixture, discover_fixture, file_fixture
from ._helpers import mapped_file_session
import kkrunner.client.file_session as file_session_module
from kkrunner import FilePlan
import asyncio

import pytest

from kkrunner.files.manifest import FileSyncPolicy
from kkrunner.files import transport as file_transport, OutputFiles
from kkrunner.files.queries import query_files as _query_files
from kkrunner.runs.base import SubmissionNotStarted

from .test_remote import _OperationLoopbackTransport, _processed_run, _text_run, transfer_log


def test_remote_executor_expands_input_wildcards(tmp_path):
    workdir = tmp_path / "local" / "calculation"
    workdir.mkdir(parents=True)
    (workdir / "file-a.pot").write_text("a")
    (workdir / "file-b.pot").write_text("b")
    (workdir / "ignored.txt").write_text("ignored")
    executor, spec, _, remote_root = _text_run(
        tmp_path,
        declared_input_files=(workdir / "file*.pot",),
        code="import pathlib; print(':'.join(pathlib.Path(name).read_text() for name in ('file-a.pot', 'file-b.pot')))",
    )
    result = _processed_run(executor, spec).run()
    assert result.output == b"a:b\n"
    remote_workdir = remote_root / "calculation"
    assert (remote_workdir / "file-a.pot").read_text() == "a"
    assert (remote_workdir / "file-b.pot").read_text() == "b"
    assert not (remote_workdir / "ignored.txt").exists()


def test_remote_executor_rejects_unmatched_input_wildcard(tmp_path):
    workdir = tmp_path / "local" / "calculation"
    executor, spec, _, _ = _text_run(tmp_path, declared_input_files=(workdir / "missing*.pot",))
    try:
        _processed_run(executor, spec).run()
    except SubmissionNotStarted as exc:
        assert "input pattern did not match" in str(exc)
    else:
        raise AssertionError("unmatched input wildcard was accepted")


def test_remote_executor_downloads_output_wildcards_without_deleting_local_matches(tmp_path):
    workdir = tmp_path / "local" / "calculation"
    workdir.mkdir(parents=True)
    (workdir / "artifact-stale.dat").write_text("old local result")
    remote_workdir = tmp_path / "remote" / "calculation"
    remote_workdir.mkdir(parents=True)
    (remote_workdir / "artifact-stale.dat").write_text("stale")
    executor, spec, _, _ = _text_run(
        tmp_path,
        declared_output_files=(workdir / "artifact-*.dat",),
        code="import pathlib; pathlib.Path('artifact-a.dat').write_text('a'); pathlib.Path('artifact-b.dat').write_text('b'); print('done')",
    )
    result = _processed_run(executor, spec).run()
    assert result.return_code == 0
    assert (workdir / "artifact-a.dat").read_text() == "a"
    assert (workdir / "artifact-b.dat").read_text() == "b"
    assert (workdir / "artifact-stale.dat").read_text() == "old local result"
    assert not (remote_workdir / "artifact-stale.dat").exists()


def test_remote_executor_syncs_cache_wildcards_in_both_directions(tmp_path):
    workdir = tmp_path / "local" / "calculation"
    workdir.mkdir(parents=True)
    (workdir / "cache-a.dat").write_text("old")
    executor, spec, _, remote_root = _text_run(
        tmp_path,
        declared_cache_files=(workdir / "cache-*.dat",),
        code="import pathlib; a=pathlib.Path('cache-a.dat'); assert a.read_text() == 'old'; a.write_text('new'); pathlib.Path('cache-b.dat').write_text('created'); print('done')",
    )
    result = _processed_run(executor, spec).run()
    assert result.return_code == 0
    assert (workdir / "cache-a.dat").read_text() == "new"
    assert (workdir / "cache-b.dat").read_text() == "created"
    assert (remote_root / "calculation" / "cache-a.dat").read_text() == "new"
    assert (remote_root / "calculation" / "cache-b.dat").read_text() == "created"


def test_exact_and_wildcard_outputs_share_availability_tracking(tmp_path, transfer_log):
    transport = _OperationLoopbackTransport()
    workdir = tmp_path / "local" / "calculation"
    exact = workdir / "bands.dat"
    overlap = workdir / "part-a.dat"
    pattern = workdir / "part-*.dat"
    executor, spec, _, remote_root = _text_run(
        tmp_path,
        transport,
        declared_output_files=(exact, overlap, pattern),
        code="from pathlib import Path; Path('bands.dat').write_text('exact'); Path('part-a.dat').write_text('a'); Path('part-b.dat').write_text('b'); Path('part-c.dat').write_text('c')",
    )
    runner = _processed_run(executor, spec)
    runner.run()
    entries = {entry.local_path: entry for entry in ordinary_outputs(runner.record.files.outputs)}
    assert exact.read_text() == "exact"
    assert overlap.read_text() == "a"
    for name, expected in (("part-b.dat", "b"), ("part-c.dat", "c")):
        path = workdir / name
        assert path.read_text() == expected
        assert entries[str(path)].availability_state == "available"
        assert entries[str(path)].kind == "file"
    assert entries[str(exact)].availability_state == "available"
    assert entries[str(overlap)].availability_state == "available"
    assert entries[str(overlap)].kind == "file"
    assert str(pattern) not in entries
    assert set(entries) == {str(exact), str(overlap),
                            *(str(workdir / f"part-{name}.dat") for name in "bc")}
    remote_workdir = remote_root / "calculation"
    for name in ("bands.dat", "part-a.dat", "part-b.dat", "part-c.dat"):
        assert sum((src == remote_workdir / name for src, _ in transfer_log.downloads)) == 1


def test_concrete_results_share_observation_across_declarations(tmp_path, transfer_log):
    from kkrunner import RunState
    from kkrunner.execution import ExecutionStatus
    from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping
    from kkrunner.runs.model import WorkingDirectory

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    names = ("exact.dat", "part-a.dat", "part-b.dat", "tree/member.dat")
    for name in names:
        path = remote / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    calls = []

    class Target(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            if operation.resolve() is not _query_files:
                return super().call(operation, *args, **kwargs)
            sources = args[0]
            root = kwargs.get("root")
            sources = tuple(sources)
            if root is None:
                calls.append(sources)
            return super().call(operation, *args, **kwargs)

    files = FileManifest(
        outputs=OutputFiles((
            FileEntry(local / "exact.dat", remote / "exact.dat"),
            FileEntry(local / "part-*.dat", remote / "part-*.dat", kind="pattern"),
            FileEntry(local / "tree", remote / "tree", kind="tree"),
        )),
        mapping=FileMapping(local, remote), output_sync="always",
    )
    session = file_fixture(Target(), files)
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    discover_fixture(session, status)
    result = collect_fixture(session, status, sync=False)
    assert calls == [tuple(str(remote / name) for name in names)]
    assert [pairs for direction, pairs, _ in transfer_log.batches if direction == "get"] == [
        tuple((remote / name, local / name) for name in names)
    ]
    assert all((local / name).read_text() == name for name in names)
    assert {_path for _path, version in result.outputs.versions_by_path().items()} == {
        str(local / name) for name in names
    }


def test_exact_and_wildcard_caches_keep_individual_sync_states(tmp_path):
    workdir = tmp_path / "local" / "calculation"
    workdir.mkdir(parents=True)
    exact = workdir / "restart.dat"
    unchanged = workdir / "generated-base.dat"
    pattern = workdir / "generated-*.dat"
    exact.write_text("before")
    unchanged.write_text("unchanged")
    executor, spec, _, _ = _text_run(
        tmp_path,
        declared_cache_files=(exact, pattern),
        output_files=FileSyncPolicy.MISSING,
        code="from pathlib import Path; Path('restart.dat').write_text('after'); Path('generated-new.dat').write_text('new')",
    )
    runner = _processed_run(executor, spec)
    runner.run()
    entries = {entry.local_path: entry for entry in runner.record.files.outputs.caches}
    assert exact.read_text() == "before"
    assert unchanged.read_text() == "unchanged"
    assert (workdir / "generated-new.dat").read_text() == "new"
    assert entries[str(exact)].availability_state == "skipped"
    assert entries[str(unchanged)].availability_state == "skipped"
    assert str(pattern) not in entries
    new_entry = entries[str(workdir / "generated-new.dat")]
    assert new_entry.availability_state == "available"
    assert new_entry.kind == "file"


def test_remote_executor_tolerates_unmatched_optional_cache_wildcard(tmp_path):
    workdir = tmp_path / "local" / "calculation"
    cache_pattern = workdir / "not-present-*.pot"
    executor, spec, _, remote_root = _text_run(tmp_path, declared_cache_files=(cache_pattern,), code="print('done')")
    runner = _processed_run(executor, spec)
    result = runner.run()
    assert result.return_code == 0
    assert result.output == b"done\n"
    assert not tuple(workdir.glob("not-present-*.pot"))
    assert not tuple((remote_root / "calculation").glob("not-present-*.pot"))


def test_overlapping_exact_and_wildcard_caches_are_transferred_once(tmp_path, transfer_log):
    transport = _OperationLoopbackTransport()
    workdir = tmp_path / "local" / "calculation"
    workdir.mkdir(parents=True)
    exact = workdir / "restart-a.dat"
    exact.write_text("old")
    pattern = workdir / "restart-*.dat"
    executor, spec, _, remote_root = _text_run(
        tmp_path,
        transport,
        declared_cache_files=(exact, pattern),
        code="from pathlib import Path; Path('restart-a.dat').write_text('new'); Path('restart-b.dat').write_text('created')",
    )
    runner = _processed_run(executor, spec)
    runner.run()
    remote_a = remote_root / "calculation" / "restart-a.dat"
    remote_b = remote_root / "calculation" / "restart-b.dat"
    assert sum((src == remote_a for src, _ in transfer_log.downloads)) == 1
    assert sum((src == remote_b for src, _ in transfer_log.downloads)) == 1
    entries = {item.local_path: item for item in runner.record.files.outputs.caches}
    assert entries[str(exact)].availability_state == "available"
    assert str(pattern) not in entries
    assert exact.read_text() == "new"


def test_missing_optional_scf_startup_pattern_is_not_fatal(tmp_path):
    """Successful remote SCF need not emit the optional startup DOS."""
    from kkrunner import FileSpec

    workdir = tmp_path / "local" / "calculation"
    executor, spec, _, _ = _text_run(
        tmp_path, declared_output_files=(FileSpec(workdir / "*_SCFSTART.dos", kind="pattern", optional=True),), code="print('done')"
    )
    runner = _processed_run(executor, spec)
    result = runner.run()
    assert result.return_code == 0


@pytest.mark.parametrize("optional_first", [True, False])
@pytest.mark.parametrize("policy", [FileSyncPolicy.ALWAYS, FileSyncPolicy.MISSING])
@pytest.mark.parametrize("explicit_member", [False, True])
def test_overlapping_optional_and_required_wildcards_sync_each_file_once(
    tmp_path, optional_first, policy, explicit_member, transfer_log,
):
    """Distinct wildcard requirements must share one concrete-transfer set."""
    from kkrunner import FileSpec

    transport = _OperationLoopbackTransport()
    workdir = tmp_path / "local" / "calculation"
    optional = FileSpec(workdir / "part-*.dat", kind="pattern", optional=True)
    required = FileSpec(workdir / "part-a*.dat", kind="pattern")
    declarations = (optional, required) if optional_first else (required, optional)
    if explicit_member:
        # Exact paths must take precedence even when declared after globs.
        declarations += (workdir / "part-a.dat",)
    if policy == FileSyncPolicy.MISSING:
        workdir.mkdir(parents=True)
        (workdir / "part-a.dat").write_text("stale local copy")
    executor, spec, _, remote_root = _text_run(
        tmp_path,
        transport,
        declared_output_files=declarations,
        output_files=policy,
        code="from pathlib import Path; Path('part-a.dat').write_text('a'); Path('part-b.dat').write_text('b')",
    )
    runner = _processed_run(executor, spec)
    assert runner.run().return_code == 0
    for filename, expected in (("part-a.dat", "a"), ("part-b.dat", "b")):
        skipped = policy == FileSyncPolicy.MISSING and filename == "part-a.dat"
        assert (workdir / filename).read_text() == ("stale local copy" if skipped else expected)
        assert sum((source == remote_root / "calculation" / filename for source, _ in transfer_log.downloads)) == (0 if skipped else 1)
    entries = {item.local_path: item for item in ordinary_outputs(runner.record.files.outputs)}
    assert set(entries) == {str(workdir / "part-a.dat"), str(workdir / "part-b.dat")}
    assert all(entry.kind == "file" for entry in entries.values())
    first, second = (entries[str(workdir / name)] for name in ("part-a.dat", "part-b.dat"))
    assert not first.optional
    assert second.optional
    assert first.availability_state == ("skipped" if policy == FileSyncPolicy.MISSING else "available")
    assert second.availability_state == "available"
    assert not runner.record.files.outputs.failed_declarations


def test_missing_optional_exact_remote_output_is_not_fatal(tmp_path):
    """Manifest optionality applies equally to explicit filenames and globs."""
    from kkrunner import FileSpec

    workdir = tmp_path / "local" / "calculation"
    optional_file = workdir / "optional-result.dat"
    executor, spec, _, _ = _text_run(
        tmp_path, declared_output_files=(FileSpec(optional_file, optional=True),), code="print('done')"
    )
    runner = _processed_run(executor, spec)
    result = runner.run()
    assert result.return_code == 0
    entries = {entry.local_path: entry for entry in ordinary_outputs(runner.record.files.outputs)}
    assert entries[str(optional_file)].availability_state == "skipped"


@pytest.mark.parametrize("pattern", [False, True])
def test_remote_missing_optional_input_is_not_staged(tmp_path, pattern):
    """A declared optional input is not sent when neither side has it."""
    from kkrunner import FileSpec

    workdir = tmp_path / "local" / "calculation"
    pathname = "optional-*.pot" if pattern else "optional.pot"
    missing = workdir / pathname
    executor, spec, _, remote_root = _text_run(
        tmp_path, declared_input_files=(FileSpec(missing, kind="pattern" if pattern else "file", optional=True),), code="print('ok')"
    )
    runner = _processed_run(executor, spec)
    assert runner.run().return_code == 0
    assert not tuple((remote_root / "calculation").glob("optional*.pot"))


def test_mandatory_input_alias_cannot_be_made_optional(tmp_path):
    """A required input wins over an optional declaration of the same file."""
    from kkrunner import FileSpec

    workdir = tmp_path / "local" / "calculation"
    missing = workdir / "mandatory.pot"
    executor, spec, _, _ = _text_run(tmp_path, declared_input_files=(FileSpec(missing, optional=True), missing))
    with pytest.raises(ValueError, match="Conflicting optionality"):
        _processed_run(executor, spec).run()


def test_remote_collects_exact_cache_created_during_run(tmp_path, transfer_log):
    """An absent cache is not an input, but can become a new output."""
    transport = _OperationLoopbackTransport()
    workdir = tmp_path / "local" / "calculation"
    cache_file = workdir / "fresh-cache.dat"
    executor, spec, _, remote_root = _text_run(
        tmp_path,
        transport,
        declared_cache_files=(cache_file,),
        code="from pathlib import Path; Path('fresh-cache.dat').write_text('fresh')",
    )
    runner = _processed_run(executor, spec)
    assert runner.run().return_code == 0
    assert cache_file.read_text() == "fresh"
    remote_cache = remote_root / "calculation" / "fresh-cache.dat"
    assert all((source != cache_file for source, _ in transfer_log.uploads))
    assert sum((source == remote_cache for source, _ in transfer_log.downloads)) == 1
    entries = {entry.local_path: entry for entry in runner.record.files.outputs.caches}
    assert entries[str(cache_file)].availability_state == "available"


def test_regular_inputs_share_one_exact_batch_with_wildcards(tmp_path, transfer_log):
    from pathlib import Path

    workdir = tmp_path / "local" / "calculation"
    workdir.mkdir(parents=True)
    for name in ("tau-one.dat", "tau-two.dat"):
        (workdir / name).write_text(name)
    (workdir / "explicit.dat").write_text("explicit")
    executor, spec, _, remote_root = _text_run(
        tmp_path, _OperationLoopbackTransport(), declared_input_files=(workdir / "explicit.dat",),
        declared_cache_files=(workdir / "tau-*.dat",),
        code="from pathlib import Path; [p.write_text('updated') for p in Path('.').glob('tau-*.dat')]",
    )
    _processed_run(executor, spec).run()
    names = ("tau-one.dat", "tau-two.dat")
    expected = {(workdir / name, remote_root / "calculation" / name) for name in names}
    batches = transfer_log.batches
    assert [kind for kind, _, _ in batches] == ["put", "get", "get"]
    assert not any(Path(path).name.startswith("tau-") for path in batches[0][2]["digest"])
    assert {tuple(map(Path, pair)) for pair in batches[0][1]} == expected | {
        (workdir / name, remote_root / "calculation" / name)
        for name in ("input.txt", "explicit.dat")
    }
    assert {tuple(map(Path, pair)) for pair in batches[1][1]} == {
        (remote_root / "calculation" / "output.txt", workdir / "output.txt")
    }
    assert {tuple(map(Path, pair)) for pair in batches[2][1]} == {(remote, local) for local, remote in expected}
    assert all((workdir / name).read_text() == "updated" for name in names)


def test_never_policy_does_not_claim_missing_wildcard_copies_are_available(tmp_path, transfer_log):
    transport = _OperationLoopbackTransport()
    workdir = tmp_path / "local" / "calculation"
    pattern = workdir / "result-*.dat"
    executor, spec, _, _ = _text_run(
        tmp_path, transport, declared_output_files=(pattern,), output_files="never",
        code="from pathlib import Path; Path('result-a.dat').write_text('remote')",
    )
    runner = _processed_run(executor, spec)
    assert runner.run().return_code == 0
    assert not (workdir / "result-a.dat").exists()
    assert transfer_log.downloads == []
    states = {entry.local_path: entry.availability_state for entry in ordinary_outputs(runner.record.files.outputs)}
    assert str(pattern) not in states
    assert states[str(workdir / "result-a.dat")] == "skipped"


def test_retry_does_not_publish_disappeared_wildcard_child(tmp_path):
    from kkrunner import RunState
    from kkrunner.runs.model import WorkingDirectory
    from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping
    from kkrunner.execution import ExecutionStatus


    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    stale = local / "result-old.dat"
    stale.write_text("unrelated old local data")
    (remote / "result-new.dat").write_text("current result")

    # A previous attempt froze membership but failed to retrieve the old
    # child. A retry must not substitute a newly created remote member.
    files = FileManifest(
        outputs=OutputFiles((
            FileEntry(str(stale), str(remote / stale.name), optional=True,
                      availability_state="pending"),
            FileEntry(str(local / "result-new.dat"), str(remote / "result-new.dat"), optional=True, availability_state="pending"),
        )),
        mapping=FileMapping(str(local), str(remote)),
    )
    (remote / "result-late.dat").write_text("not in the frozen set")
    session = file_fixture(
        _OperationLoopbackTransport(), files.with_outputs(files.outputs.freeze()))
    files = collect_fixture(session, ExecutionStatus(RunState.FINISHED, return_code=0))
    assert files.outputs.captured_at is not None
    assert files.outputs.first_failed_file is None
    assert stale.read_text() == "unrelated old local data"
    assert (local / "result-new.dat").read_text() == "current result"
    assert not (local / "result-late.dat").exists()
    assert tuple(Path(_path).name for _path, version in files.outputs.versions_by_path().items()) == ("result-new.dat",)


@pytest.mark.parametrize("kind", ["output", "cache"])
def test_mapped_wildcard_retires_original_declaration(tmp_path, kind):
    workdir = tmp_path / "local" / "calculation"
    workdir.mkdir(parents=True)
    (workdir / "alias").symlink_to(workdir, target_is_directory=True)
    pattern = workdir / "alias" / "part-*.dat"
    executor, spec, _, _ = _text_run(
        tmp_path, **{f"declared_{kind}_files": (pattern,)},
        code="from pathlib import Path; Path('part-one.dat').write_text('result')",
    )
    run = _processed_run(executor, spec)
    assert run.run().return_code == 0
    entries = ordinary_outputs(run.record.files.outputs) if kind == "output" else run.record.files.outputs.caches
    declared = {entry.local_path: entry for entry in entries if entry.local_path is not None}
    assert str(pattern) not in declared
    assert str(workdir / "part-*.dat") not in declared
    concrete = workdir / "part-one.dat"
    assert declared[str(concrete)].kind == "file"
    assert concrete.read_text() == "result"


def test_all_local_patterns_are_resolved_before_upload(tmp_path, transfer_log):
    transport = _OperationLoopbackTransport()
    workdir = tmp_path / "local" / "calculation"
    workdir.mkdir(parents=True)
    (workdir / "present-a.dat").write_text("input")
    executor, spec, _, _ = _text_run(
        tmp_path, transport,
        declared_input_files=(workdir / "present-*.dat", workdir / "missing-*.dat"),
    )
    with pytest.raises(SubmissionNotStarted, match="input pattern did not match"):
        _processed_run(executor, spec).run()
    assert transfer_log.uploads == []



def test_staged_literal_wildcard_member_is_protected_during_output_cleanup(tmp_path):
    from kkrunner.files.availability import prepare_target_outputs

    workdir = tmp_path / "local" / "calculation"
    workdir.mkdir(parents=True)
    original = workdir / "file[1].dat"
    original.write_text("input")
    remote_workdir = tmp_path / "remote" / "calculation"
    remote_workdir.mkdir(parents=True)
    stale = remote_workdir / "file1.dat"
    stale.write_text("stale")
    client, spec, _, _ = _text_run(
        tmp_path, declared_input_files=("file*.dat",),
        declared_output_files=("*.dat",),
    )
    staging_directory, session = mapped_file_session(client, spec.file_plan)
    request, staged_files = file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec)
    prepare_target_outputs(request)
    assert (remote_workdir / original.name).read_text() == "input"
    assert not stale.exists()
    assert input_version(staged_files, original).is_current(original)



def test_literal_cache_member_does_not_exclude_another_output(tmp_path):
    workdir = tmp_path / "local" / "calculation"
    workdir.mkdir(parents=True)
    (workdir / "cache[1].dat").write_text("cache")
    client, spec, _, _ = _text_run(
        tmp_path, declared_cache_files=("cache[[]1].dat",),
        declared_output_files=("cache*.dat",),
        code="from pathlib import Path; Path('cache1.dat').write_text('result')",
    )
    run = _processed_run(client, spec)
    assert run.run().return_code == 0
    assert (workdir / "cache1.dat").read_text() == "result"
    assert (workdir / "cache[1].dat").read_text() == "cache"
    assert "cache1.dat" in {Path(path).name for path in run.record.files.outputs.versions_by_path()}
    assert "cache[1].dat" not in {Path(path).name for path in run.record.files.outputs.versions_by_path()}



@pytest.mark.parametrize("role", ["output_file", "error_file"])
def test_remote_named_stream_is_transferred_and_captured_literally(tmp_path, role):
    from dataclasses import replace

    client, spec, workdir, _ = _text_run(
        tmp_path, code=("print('literal stream')" if role == "output_file"
                        else "import sys; print('literal stream', file=sys.stderr)"),
    )
    source = workdir / "stdout[1].log"
    plan = replace(spec.file_plan, output_file=None, output_files=(), **(
        {"error_file": source} if role == "error_file" else {}
    ))
    if role == "output_file":
        plan = replace(plan, output_file=source)
    spec = replace(spec, file_plan=plan)
    (workdir / "stdout1.log").write_text("unrelated")
    run = _processed_run(client, spec)
    assert run.run().return_code == 0
    assert source.read_text() == "literal stream\n"
    assert (workdir / "stdout1.log").read_text() == "unrelated"
    assert run.state.value == "finished", (run.record.failure_phase, run.record.message)
    stream = run.record.files.outputs.stdout if role == "output_file" else run.record.files.outputs.stderr
    assert stream.local_path == str(source), run.record.files
    assert stream.availability_state == "available", run.record.files
    assert run.record.files.outputs.captured_at is not None, run.record.files
    assert tuple(Path(path) for path in run.record.files.outputs.versions_by_path()) == (source,), run.record.files


def test_input_pattern_maps_exact_names_and_rejects_symlink_members(tmp_path):
    from kkrunner.files.manifest import FileEntry, FileMapping
    from kkrunner.files.paths import discovered_paths
    from kkrunner.files.queries import discover_members

    root = tmp_path.resolve() / "local"
    directory = root / "nested"
    directory.mkdir(parents=True)
    source = directory / "file[1].dat"
    source.write_text("input")
    mapping = FileMapping(root, "/remote")
    pattern = FileEntry(local_path=str(directory / "*.dat"), remote_path="/remote/nested/*.dat", kind="pattern")
    def expand():
        members, = discover_members([(pattern.local_path, "pattern")],
                                    root=root, reject_file_aliases=True)
        return [(discovered_paths(pattern, path, map_other=mapping.map_local), kind)
                for path, kind in members]

    assert expand() == [((str(source), "/remote/nested/file[1].dat"), "file")]

    alias = directory / "alias.dat"
    alias.symlink_to(source)
    with pytest.raises(ValueError, match="symbolic-link alias"):
        expand()
    alias.unlink()
    outside = tmp_path / "outside.dat"
    outside.write_text("outside")
    alias.symlink_to(outside)
    with pytest.raises(ValueError, match="outside source root"):
        expand()


def test_remote_unmapping_respects_root_and_local_symlinks(tmp_path):
    from kkrunner.targets import SshTarget
    from kkrunner.files import FileMapping

    root = tmp_path.resolve() / "local"
    root.mkdir()
    from kkrunner.files.manifest import FileMapping
    mapping = FileMapping(root, "/remote")
    assert mapping.map_remote("/remote") == root
    assert mapping.map_remote("/remote/nested/../file") == root / "file"
    for path in ("/remote-other/file", "/remote/../file"):
        with pytest.raises(ValueError, match="outside mapped root"):
            mapping.map_remote(path)
    with pytest.raises(ValueError, match="must be absolute"):
        mapping.map_remote("relative")
    with pytest.raises(ValueError, match="outside mapped root"):
        FileMapping(root, "remote").map_remote("/remote/file")

    (root / "alias").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="outside mapped root"):
        mapping.map_remote("/remote/alias/file")


@pytest.mark.parametrize("policy", [FileSyncPolicy.CHANGED, FileSyncPolicy.MISSING])
@pytest.mark.parametrize("local_copy", ["absent", "present", "both-present", "during-query", "during-recheck"])
def test_wildcard_output_hashes_only_members_needing_comparison(tmp_path, policy, local_copy):
    work = tmp_path / "local" / "calculation"
    work.mkdir(parents=True)
    first, second = work / "part-a.dat", work / "part-b.dat"
    remote = tmp_path / "remote" / "calculation"
    first_remote, second_remote = str(remote / first.name), str(remote / second.name)
    paths = {first_remote, second_remote}
    calls = []

    if local_copy in ("present", "both-present"):
        first.write_text("x")
    if local_copy == "both-present":
        second.write_text("x")

    class Observed(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            if operation.resolve() is not _query_files:
                return super().call(operation, *args, **kwargs)
            sources = args[0]
            root = kwargs.get("root")
            digest = kwargs.get("digest", False)
            result = super().call(operation, *args, **kwargs)
            selected = set(sources) & paths
            if root is None and selected:
                calls.append((selected, {path: size for path, size in digest.items() if path in paths}
                              if isinstance(digest, dict) else digest))
                if local_copy in ("during-query", "during-recheck") and not digest and first_remote in sources:
                    first.write_text("x")
                if local_copy == "during-recheck" and digest and first_remote in sources:
                    second.write_text("x")
            return result

    client, spec, _, _ = _text_run(
        tmp_path, Observed(), declared_output_files=(work / "part-*.dat",),
        output_files=policy,
        code="from pathlib import Path; Path('part-a.dat').write_text('a'); Path('part-b.dat').write_text('b')",
    )
    runner = _processed_run(client, spec)
    assert runner.run().return_code == 0
    assert calls == {
        "absent": [(paths, False)],
        "present": [(paths, {first_remote: 1})],
        "both-present": [(paths, {first_remote: 1, second_remote: 1})],
        "during-query": [(paths, False), ({first_remote}, True)],
        "during-recheck": [(paths, False), ({first_remote}, True), ({second_remote}, True)],
    }[local_copy]
    preserved = local_copy != "absent" and policy == FileSyncPolicy.MISSING
    assert first.read_text() == ("x" if preserved else "a")
    second_preserved = local_copy in ("both-present", "during-recheck") and policy == FileSyncPolicy.MISSING
    assert second.read_text() == ("x" if second_preserved else "b")
    entries = {entry.local_path: entry.availability_state for entry in ordinary_outputs(runner.record.files.outputs)}
    assert entries[str(first)] == ("skipped" if preserved else "available")
    assert entries[str(second)] == ("skipped" if second_preserved else "available")


@pytest.mark.parametrize("present", [True, False])
def test_mapped_output_aliases_share_one_remote_pattern_observation(tmp_path, present):
    from kkrunner.runs.model import WorkingDirectory
    from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping
    from kkrunner.execution import ExecutionStatus, RunState

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    (local / "alias").symlink_to(local, target_is_directory=True)
    if present:
        (remote / "part-one.dat").write_text("result")
    pattern = str(remote / "part-*.dat")
    declarations = tuple(str(path / "part-*.dat") for path in (local, local / "alias"))
    calls = []

    class Observed(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            from kkrunner.files.queries import discover_members
            if operation.resolve() is discover_members:
                calls.append(tuple(path for path, _ in args[0]))
            return super().call(operation, *args, **kwargs)

    files = FileManifest(outputs=OutputFiles(tuple(FileEntry(path, pattern, kind="pattern", optional=index == 0, availability_state="pending")
                                       for index, path in enumerate(declarations))),
                         mapping=FileMapping(str(local), str(remote)))
    session = file_fixture(Observed(), files)
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    if not present:
        with pytest.raises(FileNotFoundError, match="did not match any files"):
            discover_fixture(session, status)
        assert calls == [(pattern,)]
        assert session.files.outputs.first_failed_file is not None
        assert not ordinary_outputs(session.files.outputs)
        assert all(entry.kind == "pattern" for entry in session.files.outputs.failed_declarations)
        return
    discover_fixture(session, status)
    member = str(local / "part-one.dat")
    assert calls == [(pattern,)]
    concrete = [entry for entry in ordinary_outputs(session.files.outputs) if entry.kind == "file"]
    assert [entry.local_path for entry in concrete] == [member]
    assert not concrete[0].optional
    assert not any(entry.is_pattern() for entry in ordinary_outputs(session.files.outputs))
    assert session.files.outputs.first_failed_file is None


@pytest.mark.parametrize("present", (False, True))
def test_mapped_input_aliases_share_one_pattern_observation(tmp_path, monkeypatch, present):
    from kkrunner import FileSpec
    from kkrunner.files import availability

    local = tmp_path / "local" / "calculation"
    local.mkdir(parents=True)
    (local / "alias").symlink_to(local, target_is_directory=True)
    if present:
        (local / "part-one.dat").write_text("input")
    calls = []
    expand = availability.discover_members

    def observe(requests, **kwargs):
        calls.append(tuple(requests))
        return expand(requests, **kwargs)

    monkeypatch.setattr(availability, "discover_members", observe)
    executor, spec, _, remote_root = _text_run(
        tmp_path, declared_input_files=(
            FileSpec(local / "part-*.dat", kind="pattern", optional=True),
            local / "alias" / "part-*.dat",
            local / "part-o*.dat",
        ),
    )
    staging_directory, session = mapped_file_session(executor, spec.file_plan)
    if present:
        _, staged_files = file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec, sync=False)
        member = local / "part-one.dat"
        assert input_version(staged_files, member) is not None
        assert (remote_root / "calculation" / member.name).read_text() == "input"
    else:
        with pytest.raises(SubmissionNotStarted, match="input pattern did not match"):
            file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec, sync=False)
    assert calls == [((str(local / "part-*.dat"), "pattern"),
                      (str(local / "part-o*.dat"), "pattern"))]


def test_remote_result_selection_keeps_only_mapped_collectable_entries(tmp_path):
    from kkrunner.runs.model import WorkingDirectory
    from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    stream = FileEntry(local / "stdout[1].log", remote / "stdout[1].log")
    output = FileEntry(local / "result-*.dat", remote / "result-*.dat", kind="pattern")
    cache = FileEntry(local / "cache-*.dat", remote / "cache-*.dat", kind="pattern")
    files = FileManifest( outputs=named_outputs((
        output, FileEntry(local / "ignored-*.dat", remote / "ignored-*.dat", kind="pattern", collect=False),
        FileEntry(local / "unmapped-*.dat", kind="pattern"),
    ), caches=(cache, FileEntry(remote_path=remote / "cache-old.dat")), stdout=stream, stderr=stream),
        mapping=FileMapping(local, remote))
    assert tuple((role, tuple(entries)) for role, entries in files.outputs.result_groups(remote=True)) == (
        ("output", (stream, stream, output)), ("cache", (cache,)),
    )
    assert not stream.is_pattern()


@pytest.mark.parametrize("remote", [False, True])
def test_input_wildcard_members_are_frozen_even_without_content_digests(tmp_path, remote):
    from kkrunner import ExecutionSpec
    from kkrunner.targets import LocalTarget
    from kkrunner.files import FileMapping

    local = tmp_path / "local"
    local.mkdir()
    source = local / "file[1].dat"
    source.write_text("input")
    pattern = local / "file*.dat"
    target = _OperationLoopbackTransport() if remote else LocalTarget()
    spec = ExecutionSpec(
        argv=("ignored",),
        file_plan=FilePlan(
        directory=local,
        input_files=(pattern,),
        mapping=FileMapping(local_root=local, remote_root=tmp_path / "remote"),
    ),
    )
    staging_directory, session = mapped_file_session(execution_configuration(target=target), spec.file_plan)
    _, staged_files = file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec, sync=False, digest_inputs=False)
    files = staged_files
    member, = files.inputs
    assert member.local_path == str(source)
    assert member.kind == "file"
    assert member.availability_state == "available"
    assert not member.is_pattern()
    assert all(version.digest is None for version in input_versions(files))
    if remote:
        assert member.remote_path == str(tmp_path / "remote" / source.name)


@pytest.mark.parametrize("tree", [False, True])
def test_remote_collection_requires_concrete_manifest(tmp_path, tree):
    from kkrunner.execution import ExecutionStatus, RunState
    from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping
    from kkrunner.runs.model import WorkingDirectory

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    name = "tree" if tree else "part-*.dat"
    parent = remote / "tree" if tree else remote
    parent.mkdir(exist_ok=True)
    (parent / "part-first.dat").write_text("first")
    files = FileManifest(outputs=OutputFiles((FileEntry(local / name, remote / name,
                                            kind="tree" if tree else "pattern"),)),
                         mapping=FileMapping(local, remote), output_sync="always")
    session = file_fixture(_OperationLoopbackTransport(),
                          files)
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    with pytest.raises(ValueError, match="materialized output membership"):
        collect_fixture(session, status, sync=False)
    discover_fixture(session, status)
    assert all(entry.kind in ("file", "directory")
               for entry in ordinary_outputs(session.files.outputs))
    (parent / "part-later.dat").write_text("later")
    captured = collect_fixture(session, status, sync=False)
    destination = local / "tree" if tree else local
    assert (destination / "part-first.dat").read_text() == "first"
    assert not (destination / "part-later.dat").exists()
    assert {Path(_path) for _path, version in captured.outputs.versions_by_path().items()} == {destination / "part-first.dat"}
