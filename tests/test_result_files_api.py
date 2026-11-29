"""Public result-file terminology and client ownership."""

import asyncio
from ._helpers import save_snapshot

from kkrunner import RunFileState
from kkrunner.client import ExecutionClient, FileAccess, LocalTarget, SshTarget
from kkrunner.files import FileManifest, FileState


def test_result_file_names_use_canonical_public_api():
    manifest = FileManifest()
    assert manifest.state is FileState.CURRENT
    assert FileState.CURRENT.value == "current"
    assert FileState.OVERWRITTEN.value == "overwritten"


def test_result_file_retrieval_is_target_only():
    local = FileAccess(LocalTarget())
    remote = FileAccess(SshTarget("cluster"))
    assert not local.target.supports_file_transfer
    assert remote.target.supports_file_transfer
    assert not local.target.transfers_files()
    assert remote.target.transfers_files()
    assert not remote.target.transfers_files(shared_filesystem=True)


def test_capture_excludes_skipped_local_copies_and_unmatched_glob_files(tmp_path):
    """An old local match is not an output version of the new remote run."""
    from kkrunner.files import FileEntry
    from kkrunner.files.availability import capture_result_files

    stale = tmp_path / "artifact-old.dat"
    current = tmp_path / "artifact-new.dat"
    wildcard = tmp_path / "artifact-*.dat"
    stale.write_text("older run")
    current.write_text("new run")
    manifest = FileManifest(outputs=(
        FileEntry(local_path=str(wildcard), availability_state="available"),
        FileEntry(local_path=str(stale), availability_state="skipped"),
        FileEntry(local_path=str(current), source_pattern=str(wildcard), availability_state="available"),
    ))
    captured = capture_result_files(manifest)
    assert tuple(str(version.path) for version in captured.output_versions) == (str(current),)
    assert captured.outputs[1].availability_state == "skipped"
    assert captured.outputs[2].availability_state == "available"


def test_capture_still_discovers_pending_local_outputs(tmp_path):
    from kkrunner.files import FileEntry
    from kkrunner.files.availability import capture_result_files

    output = tmp_path / "locally-generated.out"
    output.write_text("current")
    captured = capture_result_files(FileManifest(outputs=(
        FileEntry(local_path=str(output), availability_state="pending"),
    )))
    assert tuple(str(version.path) for version in captured.output_versions) == (str(output),)
    assert captured.outputs[0].availability_state == "available"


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
            argv=(sys.executable,), directory=tmp_path,
            stdin=stream, input_files=(FileSpec(tau, kind="directory"),),
            output_file=output, cache_files=(cache,),
        )
        part_files = ExecutionClient(DirectBackend).file_session(spec)
        asyncio.run(part_files.prepare_submission_async())
        before = part_files.files
        assert source.read_text() == "launch input"
        assert before.input_version(source).digest == file_digest(source)
    assert before.input_version(tau).is_current()
    assert not before.output_versions and not before.cache_versions

    source.write_text("different input")
    (tau / "mesh").write_text("different mesh")
    output.write_text("run output")
    cache.write_text("new cache")
    result = asyncio.run(part_files.finalize_async(ExecutionStatus(RunState.FINISHED, return_code=0)))
    assert result.input_versions == before.input_versions
    assert all(version.state() is FileState.OVERWRITTEN for version in result.input_versions)
    assert result.output_versions[0].is_current()
    assert result.cache_versions[0].path == cache
    assert result.cache_versions[0].is_current()


def test_local_history_retrieval_does_not_change_missing_artifact_metadata(tmp_path):
    from kkrunner import RunManager, RunState, RunStore
    from kkrunner.files import FileEntry
    from kkrunner.files.availability import capture_result_files

    output = tmp_path / "output"
    output.write_text("result")
    files = capture_result_files(FileManifest(stdout=FileEntry(str(output))))
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = manager.store.save(manager.new_record(directory=tmp_path, target=LocalTarget(), files=files))
    record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE, return_code=0,
                                execution=record.execution.submitted("historical"))
    output.unlink()

    assert manager.retrieve_result_files(record) == record
    assert store.get(record.id) == record
    assert record.files.output_versions[0].state() is FileState.MISSING


def test_local_and_shared_result_fetch_do_not_copy(tmp_path, monkeypatch):
    from kkrunner import RunManager, RunStore
    from kkrunner.files import FileEntry
    from kkrunner.files.manifest import FileMapping

    source = tmp_path / "source"
    source.write_text("result")
    destination = tmp_path / "copy"
    manager = RunManager(RunStore(tmp_path / "history"))

    async def unexpected(*args, **kwargs):
        raise AssertionError("No transfer or remote discovery expected")

    monkeypatch.setattr(SshTarget, "expand_files", unexpected)
    monkeypatch.setattr(SshTarget, "get_file", unexpected)
    for target, mapping in (
        (LocalTarget(), None),
        (SshTarget("cluster"), FileMapping(str(tmp_path), "/work", shared_filesystem=True)),
    ):
        access = FileAccess(target)
        record = manager.new_record(
            directory=tmp_path, remote_directory=None if mapping is None else "/work",
            target=target,
            files=FileManifest(stdout=FileEntry(str(source)), mapping=mapping),
        )
        assert asyncio.run(access.resolve_result_groups_async(record, (source,))) == {}
    assert not destination.exists()
    assert source.read_text() == "result"


def test_manifest_state_needs_no_more_file_reads_after_overwrite(tmp_path, monkeypatch):
    from kkrunner.files import FileVersion

    overwritten = tmp_path / "overwritten"
    untouched = tmp_path / "untouched"
    overwritten.write_bytes(b"old")
    untouched.write_bytes(b"other")
    versions = tuple(FileVersion.capture(path) for path in (overwritten, untouched))
    manifest = FileManifest(output_versions=versions, captured_at="2026-01-01T00:00:00+00:00")
    overwritten.write_bytes(b"new content")
    original_state = FileVersion.state

    def observe(version):
        if version.path == untouched:
            raise AssertionError("No further filesystem observation is needed")
        return original_state(version)

    monkeypatch.setattr(FileVersion, "state", observe)
    assert manifest.state is FileState.OVERWRITTEN


def test_untracked_run_keeps_cache_without_capturing_its_version(tmp_path, monkeypatch):
    import sys

    from kkrunner import ExecutionSpec, RunState
    from kkrunner.backends import DirectBackend
    from kkrunner.files import FileSpec, FileVersion

    cache = tmp_path / "cache"
    output = tmp_path / "output"
    cache.mkdir()
    (cache / "data").write_text("old")
    capture = FileVersion.capture

    def capture_non_cache(path, **kwargs):
        assert str(path) != str(cache), "An untracked run needs no cache provenance"
        return capture(path, **kwargs)

    monkeypatch.setattr(FileVersion, "capture", staticmethod(capture_non_cache))
    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec(
            (sys.executable, "-c", "from pathlib import Path; Path('cache/data').write_text('new'); print('result')"),
            directory=tmp_path, output_file=output,
            cache_files=(FileSpec(cache, kind="directory"),),
        ),
        tracked=False,
    )
    result = run.run()
    assert result.state == RunState.FINISHED
    assert (cache / "data").read_text() == "new"
    assert run.files.caches[0].file.availability_state == "available"
    assert run.files.cache_versions == ()
    assert run.files.output_versions[0].is_current()
    assert result.output_file == str(output)
