"""Public result-file terminology and client ownership."""

from kkrunner.runs.records import RunRecord
from ._helpers import input_version, input_versions
from tests._helpers import execution_configuration

import kkrunner.client.file_session as file_session_module
from kkrunner import FilePlan
from ._helpers import attached_file_fixture
from ._helpers import mapped_file_session, discover_and_collect

import asyncio
from ._helpers import save_snapshot

from kkrunner import RunFileState
from kkrunner.targets import LocalTarget, SshTarget
from kkrunner.files import FileEntry, FileManifest, FileState, OutputFiles
from kkrunner.files.transport import requires_file_transfer
from kkrunner.targets.implementations.unavailable import UnavailableTarget


def test_result_file_names_use_canonical_public_api():
    manifest = FileManifest()
    assert manifest.outputs.state is FileState.CURRENT
    assert FileState.CURRENT.value == "current"
    assert FileState.OVERWRITTEN.value == "overwritten"


def test_result_file_retrieval_is_target_only():
    local = LocalTarget()
    remote = SshTarget("cluster")
    assert not local.supports_file_transfer
    assert remote.supports_file_transfer
    assert not requires_file_transfer(local)
    assert requires_file_transfer(remote)
    assert not requires_file_transfer(remote, shared_filesystem=True)
    assert not requires_file_transfer(UnavailableTarget({"kind": "unsupported"}))


def test_capture_excludes_skipped_local_copies_and_unmatched_glob_files(tmp_path):
    """An old local match is not an output version of the new remote run."""
    from kkrunner.files import FileEntry
    from kkrunner.files.availability import capture_result_files, discover_result_files

    stale = tmp_path / "artifact-old.dat"
    current = tmp_path / "artifact-new.dat"
    wildcard = tmp_path / "artifact-*.dat"
    current.write_text("new run")
    manifest = discover_result_files(FileManifest(outputs=OutputFiles((
        FileEntry(local_path=str(wildcard), kind="pattern", availability_state="pending"),
        FileEntry(local_path=str(stale), availability_state="skipped"),
    ))))
    # A new match after discovery must not enter the frozen result set.
    stale.write_text("older run")
    captured = capture_result_files(manifest)
    assert tuple(str(version.path) for version in captured.outputs.versions_by_path().values()) == (str(current),)
    assert captured.outputs.entries[0].availability_state == "skipped"
    assert captured.outputs.entries[1].availability_state == "available"


def test_capture_still_discovers_pending_local_outputs(tmp_path):
    from kkrunner.files import FileEntry
    from kkrunner.files.availability import capture_result_files

    output = tmp_path / "locally-generated.out"
    output.write_text("current")
    captured = capture_result_files(FileManifest(outputs=OutputFiles((
        FileEntry(local_path=str(output), availability_state="pending"),
    ))))
    assert tuple(str(version.path) for version in captured.outputs.versions_by_path().values()) == (str(output),)
    assert captured.outputs.entries[0].availability_state == "available"


def test_local_staging_versions_inputs_before_launch_and_caches_afterwards(tmp_path):
    import sys

    from kkrunner import ExecutionSpec, RunState
    from kkrunner.backends import DirectBackend
    from kkrunner.files import FileSpec
    from kkrunner.files.versions import file_digest
    from kkrunner.execution import ExecutionStatus

    source = tmp_path / "input"
    tau = tmp_path / "tau"
    tau.mkdir()
    (tau / "mesh").write_text("input mesh")
    output = tmp_path / "output"
    cache = tmp_path / "cache"
    cache.write_text("old cache")
    with source.open("w+") as stream:
        stream.write("launch input")
        spec = ExecutionSpec(
            argv=(sys.executable,),
            file_plan=FilePlan(
            directory=tmp_path,
            stdin=stream,
            input_files=(FileSpec(tau, kind="directory"),),
            output_file=output,
            cache_files=(cache,),
        ),
        )

        directory, staging = mapped_file_session(execution_configuration(DirectBackend), spec.file_plan)
        _, before = file_session_module.prepare_submission(staging.target, staging.files, directory, spec=spec, allow_live_streams=True)
        part_files = attached_file_fixture(staging.target, before)
        assert source.read_text() == "launch input"
        assert input_version(before, source).digest == file_digest(source)
    assert input_version(before, tau / "mesh").is_current()
    assert not before.outputs.versions_by_path()

    source.write_text("different input")
    (tau / "mesh").write_text("different mesh")
    output.write_text("run output")
    cache.write_text("new cache")
    result = discover_and_collect(part_files, ExecutionStatus(RunState.FINISHED, return_code=0))
    assert input_versions(result) == input_versions(before)
    assert all(version.state() is FileState.OVERWRITTEN for version in input_versions(result))
    assert tuple(result.outputs.versions_by_path().values())[0].is_current()
    assert result.outputs.caches[0].availability_state == "available"
    assert cache.read_text() == "new cache"


def test_local_history_retrieval_does_not_change_missing_artifact_metadata(tmp_path):
    from kkrunner import RunManager, RunState, RunStore
    from kkrunner.files import FileEntry
    from kkrunner.files.availability import capture_result_files

    output = tmp_path / "output"
    output.write_text("result")
    files = capture_result_files(FileManifest(outputs=OutputFiles(stdout=FileEntry(str(output)))))
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, target=LocalTarget(), files=files))
    record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE, return_code=0,
                                execution=record.execution.submitted("historical"))
    output.unlink()

    assert manager.retrieve_result_files(record) == record
    assert store.get(record.id) == record
    assert tuple(record.files.outputs.versions_by_path().values())[0].state() is FileState.MISSING


def test_local_and_shared_result_fetch_do_not_copy(tmp_path, monkeypatch):
    from dataclasses import replace
    from kkrunner import RunManager, RunStore, RunState
    from kkrunner.files import FileEntry
    from kkrunner.files.manifest import FileMapping
    from kkrunner.runs.files import retrieve_result_files

    source = tmp_path / "source"
    source.write_text("result")
    destination = tmp_path / "copy"
    manager = RunManager(RunStore(tmp_path / "history"))

    def unexpected(*args, **kwargs):
        raise AssertionError("No transfer or remote discovery expected")

    from kkrunner.files import transport as file_transport
    monkeypatch.setattr(SshTarget, "call_async", unexpected)
    monkeypatch.setattr(SshTarget, "call_stream", unexpected)
    monkeypatch.setattr(file_transport, "get_files", unexpected)
    for target, mapping in (
        (LocalTarget(), None),
        (SshTarget("cluster"), FileMapping(str(tmp_path), "/work", shared_filesystem=True)),
    ):
        record = RunRecord.new(store=manager.store,
            directory=tmp_path, remote_directory=None if mapping is None else "/work",
            target=target,
            files=FileManifest(outputs=OutputFiles(stdout=FileEntry(str(destination))), mapping=mapping),
        )
        record = replace(record, state=RunState.FINISHED, file_state=RunFileState.DONE,
                         execution=record.execution.submitted("native"))
        assert retrieve_result_files(record, reserve=unexpected) is record
    assert not destination.exists()
    assert source.read_text() == "result"


def test_manifest_state_needs_no_more_file_reads_after_overwrite(tmp_path, monkeypatch):
    from kkrunner.files import FileVersion

    overwritten = tmp_path / "overwritten"
    untouched = tmp_path / "untouched"
    overwritten.write_bytes(b"old")
    untouched.write_bytes(b"other")
    versions = tuple(FileVersion.capture(path) for path in (overwritten, untouched))
    manifest = FileManifest(outputs=OutputFiles(tuple(FileEntry(v.path, version=v) for v in versions),
                                                captured_at="2026-01-01T00:00:00+00:00", materialized=True))
    overwritten.write_bytes(b"new content")
    original_state = FileVersion.state

    def observe(version):
        if version.path == untouched:
            raise AssertionError("No further filesystem observation is needed")
        return original_state(version)

    monkeypatch.setattr(FileVersion, "state", observe)
    assert manifest.outputs.state is FileState.OVERWRITTEN
