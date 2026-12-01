"""Shared staging uses a single filesystem and retains the remote execution paths."""

from kkrunner.runs.records import RunRecord
from tests._helpers import ordinary_outputs
from ._helpers import input_version, input_versions
from tests._helpers import execution_configuration

import kkrunner.client.file_session as file_session_module
from kkrunner import FilePlan
from kkrunner.files import OutputFiles
from ._helpers import attached_file_fixture
from ._helpers import mapped_file_session, discover_and_collect

import asyncio
from dataclasses import asdict
from pathlib import Path

import pytest

from ._helpers import save_snapshot

from kkrunner import RunFileState
from kkrunner import ExecutionSpec, RunState, FileSpec
from kkrunner.targets import LocalTarget
from kkrunner.files import FileMapping
from kkrunner.files.manifest import FileManifest
from kkrunner.runs.base import SubmissionNotStarted
from kkrunner.execution import ExecutionStatus


class SharedMount(LocalTarget):
    """Loopback target exposing the same files at a different root."""

    is_local = False
    supports_file_transfer = True

    def run(self, argv, **kwargs):
        assert argv[:3] == ("mkdir", "-p", "--")
        Path(argv[3]).mkdir(parents=True, exist_ok=True)

    def call(self, *args, **kwargs):
        pytest.fail("Shared files must not be hashed remotely")

    async def call_async(self, *args, **kwargs):
        pytest.fail("Shared files must not be hashed remotely")

    def call_stream(self, *args, **kwargs):
        pytest.fail("Shared files must not be transferred")


def test_shared_filesystem_staging_and_finalization(tmp_path):
    from dataclasses import replace
    from kkrunner import RunManager
    from kkrunner.files import FileEntry
    from kkrunner.runs.conflicts import submission_conflicts
    from kkrunner.targets import SshTarget
    from ._helpers import discover_fixture, collect_fixture

    local = tmp_path / "local"
    local.mkdir()
    remote = tmp_path / "remote"
    remote.symlink_to(local, target_is_directory=True)
    (local / "in").write_text("input")
    (local / "written").write_text("generated input")
    (local / "tree").mkdir()
    (local / "tree" / "data").write_text("data")
    mapping = FileMapping(local_root=local, remote_root=remote, shared_filesystem=True, filesystem_id="shared")
    spec = ExecutionSpec(
        ("true", str(local / "in")),
        file_plan=FilePlan(
        directory=str(local),
        input_file=local / "in",
        output_file=local / "stdout",
        error_file=local / "stderr",
        input_files=(FileSpec(local / "tree", kind="directory"), FileSpec(local / "written", write=True)),
        output_files=(local / "*.dat", FileSpec(local / "outdir", kind="directory")),
        cache_files=(local / "cache-*",),
        mapping=mapping,
        input_sync="always",
        output_sync="always",
    ),
    )
    assert spec.file_plan.input_sync == spec.file_plan.output_sync == "never"
    staging_directory, session = mapped_file_session(execution_configuration(target=SharedMount()), spec.file_plan)
    declared_files = session.files
    request, staged_files = file_session_module.prepare_submission(session.target, declared_files, staging_directory, spec=spec)
    session = attached_file_fixture(session.target, staged_files)
    assert request["directory"] == str(remote)
    assert request["input_file"] == str(remote / "in")
    assert request["output_file"] == str(remote / "stdout")
    assert request["argv"][-1] == str(remote / "in")
    assert input_version(session.files, local / "in").is_current(local / "in")
    assert input_version(session.files, local / "tree" / "data").is_current(local / "tree" / "data")
    assert not (local / "stdout").exists()

    (remote / "stdout").write_text("out")
    (remote / "stderr").write_text("err")
    (remote / "result.dat").write_text("artifact")
    (remote / "alias.dat").symlink_to("result.dat")
    (remote / "cache-one").write_text("cache")
    (remote / "outdir").mkdir()
    (remote / "outdir" / "result").write_text("directory")
    discovered_files = discover_fixture(session, ExecutionStatus(RunState.FINISHED, return_code=0))
    files = collect_fixture(session)
    assert files.shared_filesystem
    assert files.outputs.first_failed_file is None
    assert {Path(_path).name for _path, version in files.outputs.versions_by_path().items()} == {
        "stdout", "stderr", "result.dat", "alias.dat", "result",
    }
    assert any(cache.availability_state == "available" for cache in files.outputs.caches)
    assert all(entry.version.is_current(entry.local_path) for entry in files.inputs if entry.version is not None)
    assert all(version.is_current(path) for path, version in files.outputs.versions_by_path().items())
    assert FileManifest.from_dict(asdict(files)).mapping == files.mapping

    # Discovery on the local mount must retain the target names of newly
    # selected members, just as staging does. A peer can use another mount.
    manager = RunManager()
    record = RunRecord.new(store=manager.store, 
        directory=local, remote_directory=str(remote), target=SshTarget("cluster"), files=files,
        processing_required=True,
    )
    phases = (
        replace(record, state=RunState.NEW, file_state=RunFileState.PREPROCESSING, files=declared_files),
        replace(record, state=RunState.NEW, file_state=RunFileState.PREPROCESSING, files=staged_files),
        replace(record, state=RunState.FINISHED, file_state=RunFileState.DISCOVERING, files=staged_files),
        replace(record, state=RunState.FINISHED, file_state=RunFileState.COLLECTING, files=discovered_files),
        replace(record, state=RunState.FINISHED, file_state=RunFileState.READY),
    )
    for name in ("result.dat", "alias.dat", "outdir/result", "cache-one"):
        member, = [entry for entry in (*ordinary_outputs(files.outputs), *files.outputs.caches)
                   if entry.local_path == str(local / name)]
        assert member.remote_path == str(remote / name)

    # For every real phase, a peer writing any selected member is excluded.
    # An unmaterialized output match is released once discovery freezes the
    # actual members. Read access is released from the producer's write
    # reservation when collection starts, without a new reservation.
    for name, writer_expected, reader_expected in (
        ("in", (True,) * 5, (False,) * 5),
        ("written", (True,) * 5, (True, True, False, False, False)),
        ("tree/data", (True,) * 5, (False,) * 5),
        ("result.dat", (True,) * 5, (True, True, False, False, False)),
        ("alias.dat", (True,) * 5, (True, True, False, False, False)),
        ("outdir/result", (True,) * 5, (True, True, False, False, False)),
        ("cache-one", (True,) * 5, (True, True, False, False, False)),
        ("absent.dat", (True, True, True, False, False), (True, True, False, False, False)),
        ("unrelated", (False,) * 5, (False,) * 5),
    ):
        for on_target in (False, True):
            entry = FileEntry(remote_path=remote / name) if on_target else FileEntry(local / name)
            kwargs = dict(directory=local)
            if on_target:
                kwargs = dict(directory=tmp_path / "peer", remote_directory=str(remote),
                              target=SshTarget("peer"))
            peer_mapping = FileMapping(tmp_path / "peer", remote, filesystem_id="shared") if on_target else None
            for write_access, expected in ((True, writer_expected), (False, reader_expected)):
                peer = RunRecord.new(store=manager.store, **kwargs, files=FileManifest(
                    inputs=() if write_access else (entry,),
                    outputs=OutputFiles((entry,)) if write_access else OutputFiles(),
                    mapping=peer_mapping, input_sync="never",
                ))
                assert tuple(submission_conflicts(phase, peer) for phase in phases) == expected
                assert tuple(submission_conflicts(peer, phase) for phase in phases) == expected


@pytest.mark.parametrize("shared", [False, True])
def test_local_input_selection_reuses_discovered_member_kinds(tmp_path, monkeypatch, shared):
    import os
    from kkrunner.files import availability

    local = tmp_path / "local"
    tree = local / "tree"
    tree.mkdir(parents=True)
    (tree / "data.dat").write_text("data")
    (tree / "empty").mkdir()
    pattern_member = local / "part.dat"
    pattern_member.write_text("part")
    literal = local / "literal"
    literal.write_text("literal")
    remote = tmp_path / "remote"
    remote.symlink_to(local, target_is_directory=True)
    mapping = FileMapping(local_root=local, remote_root=remote, shared_filesystem=True)
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
            directory=local,
            input_files=(FileSpec("tree", kind="directory"), "part*.dat",
                         "tree/data.dat", "literal"),
            mapping=mapping,
        ),
    )
    client = execution_configuration(target=SharedMount() if shared else LocalTarget())
    staging_directory, session = mapped_file_session(client, spec.file_plan)
    manifest = session.files
    original_discovery = availability.discover_members
    discovered = False
    checked = []

    def discover(*args, **kwargs):
        nonlocal discovered
        result = original_discovery(*args, **kwargs)
        discovered = True
        return result

    def observe(original):
        def check(path):
            if discovered and Path(path).is_relative_to(local):
                checked.append(Path(path))
            return original(path)
        return check

    monkeypatch.setattr(availability, "discover_members", discover)
    monkeypatch.setattr(os.path, "isfile", observe(os.path.isfile))
    monkeypatch.setattr(os.path, "isdir", observe(os.path.isdir))
    plan, inputs = file_session_module._resolve_inputs(session.target, manifest)
    assert checked == [literal]
    assert set(plan) == inputs
    assert {Path(entry.local_path): entry.kind for entry in plan.values()} == {
        tree: "directory", tree / "data.dat": "file", tree / "empty": "directory",
        pattern_member: "file", literal: "file",
    }


def test_shared_missing_required_input_is_not_a_transfer(tmp_path):
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
        directory=str(tmp_path),
        input_file=tmp_path / "missing",
        mapping=FileMapping(local_root=tmp_path, remote_root=tmp_path, shared_filesystem=True),
    ),
    )
    staging_directory, session = mapped_file_session(execution_configuration(target=SharedMount()), spec.file_plan)
    with pytest.raises(SubmissionNotStarted, match="Shared input file does not exist"):
        file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec)


def test_shared_missing_required_output_is_not_skipped(tmp_path):
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
        directory=str(tmp_path),
        output_file=tmp_path / "missing",
        mapping=FileMapping(local_root=tmp_path, remote_root=tmp_path, shared_filesystem=True),
    ),
    )
    staging_directory, session = mapped_file_session(execution_configuration(target=SharedMount()), spec.file_plan)
    _, staged_files = file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec)
    session = attached_file_fixture(session.target, staged_files)
    with pytest.raises(FileNotFoundError, match="Required output file is missing"):
        discover_and_collect(session, ExecutionStatus(RunState.FINISHED, return_code=0))


def test_shared_finished_status_uses_local_artifacts_and_snapshot(tmp_path, monkeypatch):
    from kkrunner import RunManager, RunStore
    from kkrunner.targets import SshTarget
    from kkrunner.files.manifest import FileEntry, FileMapping
    from kkrunner.runs import FailurePhase

    manager = RunManager(RunStore(tmp_path / "runs"))
    client = execution_configuration(target=SshTarget("cluster"))
    from ._helpers import use_test_native
    use_test_native(monkeypatch, client)
    output = tmp_path / "result.out"
    files = FileManifest(
        outputs=OutputFiles((FileEntry(str(output), "/work/result.out"),), stdout_index=0),
        mapping=FileMapping(str(tmp_path), "/work", shared_filesystem=True),
    )
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, remote_directory="/work", target=client.target,
        backend=client.backend, files=files,
    ))
    record = save_snapshot(
        record, state=RunState.RUNNING,
        execution=record.execution.submitted("shared-job"),
    )
    from unittest.mock import Mock
    monkeypatch.setattr(client, "status", Mock(return_value=(
        ExecutionStatus(RunState.FINISHED, return_code=0),
    )), raising=False)
    from kkrunner.client.file_access import snapshot_file
    from kkrunner.files import transport
    def unexpected_transfer(*args, **kwargs):
        pytest.fail("No transfer of shared files")

    monkeypatch.setattr(transport, "get_files", unexpected_transfer)
    monkeypatch.setattr(transport, "put_files", unexpected_transfer)
    monkeypatch.setattr(client, "acknowledge", lambda *args: None, raising=False)

    output.write_text("shared result")
    finished = manager.refresh((record,))[0]
    assert finished.state == RunState.FINISHED
    assert finished.files.shared_filesystem
    _path, _version = next(iter(finished.files.outputs.versions_by_path().items()))
    assert _version.is_current(_path)
    assert snapshot_file(finished, output) == b"shared result"

    # No separate copy is available if a shared result is later deleted.
    output.unlink()
    from kkrunner.runs import files as run_files
    monkeypatch.setattr(run_files, "plan_result_downloads",
                        lambda *args: pytest.fail("No separate shared file copy"))
    assert manager.retrieve_result_files(finished) == finished

    missing = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, remote_directory="/work", target=client.target,
        backend=client.backend, files=files,
    ))
    missing = save_snapshot(
        missing, state=RunState.RUNNING,
        execution=missing.execution.submitted("shared-job"),
    )
    failed = manager.refresh((missing,))[0]
    assert failed.state == RunState.FINISHED
    assert failed.file_state == RunFileState.FAILED
    assert failed.file_failure_phase == FailurePhase.DISCOVERY
    assert failed.files.outputs.stdout.availability_state == "failed"
    assert failed.files.outputs.captured_at is None


def test_update_with_captured_shared_results_needs_no_download(tmp_path):
    from kkrunner import RunManager, RunStore
    from kkrunner.targets import SshTarget
    from kkrunner.files import FileEntry, FileMapping
    from kkrunner.files.availability import capture_result_files

    output = tmp_path / "result.out"
    output.write_text("shared result")
    files = capture_result_files(FileManifest(
        outputs=OutputFiles((FileEntry(str(output), "/work/result.out"),), stdout_index=0),
        mapping=FileMapping(str(tmp_path), "/work", shared_filesystem=True),
    ))
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, remote_directory="/work", target=SshTarget("cluster"),
        files=files,
    ))
    record = save_snapshot(record, state=RunState.RUNNING,
                                execution=record.execution.submitted("native-job"))
    saved = manager._apply_file_observation(record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)))
    assert saved.state == RunState.FINISHED
    assert saved.files == files



@pytest.mark.parametrize("shared", [False, True])
def test_input_versions_and_durability_share_selected_pattern_members(tmp_path, monkeypatch, shared):
    from kkrunner.files import availability

    local = tmp_path / "local"
    local.mkdir()
    remote = tmp_path / "remote"
    remote.symlink_to(local, target_is_directory=True)
    original = local / "input[1].dat"
    original.write_text("input")
    later = local / "input2.dat"
    sync = availability.sync_file_data
    synced = []

    def synchronize(path):
        sync(path)
        synced.append(path)
        later.write_text("appeared after selection")

    monkeypatch.setattr(availability, "sync_file_data", synchronize)
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
        directory=local,
        input_files=("input*.dat",),
        input_file=None if shared else original,
        stdin=None if shared else original,
        mapping=FileMapping(local_root=local, remote_root=remote, shared_filesystem=True) if shared else None,
    ),
    )
    staging_directory, session = mapped_file_session(execution_configuration(target=SharedMount() if shared else LocalTarget()), spec.file_plan)
    _, staged_files = file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec)
    assert tuple(Path(_entry.local_path) for _entry in staged_files.inputs if _entry.version is not None) == (original,)
    assert input_version(staged_files, original).is_current(original)
    assert synced == [str(original)]
    assert later.exists()


@pytest.mark.parametrize("field,value,error", [
    ("shared_filesystem", 1, TypeError),
    ("filesystem_id", "", ValueError),
])
def test_mapping_rejects_invalid_shared_fields(tmp_path, field, value, error):
    from kkrunner.files.manifest import FileMapping

    with pytest.raises(error):
        FileMapping(local_root=tmp_path, remote_root="/remote", **{field: value})
