"""Uncollected output files still reserve and clear their paths."""
from kkrunner import FilePlan
from ._helpers import discover_and_collect

import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from kkrunner import ExecutionSpec, FileSpec
from ._helpers import local_execution_request
from kkrunner.client.file_session import FileSession
from kkrunner.files.availability import discover_local_files, prepare_target_outputs
from kkrunner.files.manifest import FileEntry, FileManifest, FileSyncPolicy
from kkrunner.files.snapshots import matching_file
from kkrunner.runs.conflicts import FileReference, _manifest_accesses
from kkrunner.files.availability import capture_result_files


def spec_for(tmp_path):
    return ExecutionSpec(
        ["python", "-c", "print('ok')"],
        file_plan=FilePlan(
        directory=tmp_path,
        output_files=(
            FileSpec("unused.dos", collect=False),
            FileSpec("result.dat", optional=True),
        ),
    ),
    )


def test_file_spec_collect_is_part_of_identity_and_validated():
    assert FileSpec("a") == "a"
    assert FileSpec("a", collect=False) != FileSpec("a")
    assert FileSpec("a", collect=False) != "a"
    assert len({FileSpec("a", collect=False), FileSpec("a")}) == 2
    with pytest.raises(TypeError, match="collect"):
        FileSpec("a", collect=0)
    with pytest.raises(TypeError, match="collect"):
        FileEntry(local_path="/tmp/a", collect=0)


def test_uncollected_file_stays_reserved_but_is_not_an_artifact(tmp_path):
    spec = spec_for(tmp_path)
    files = FileManifest.from_plan(spec.file_plan)
    unused = str(tmp_path / "unused.dos")
    result = str(tmp_path / "result.dat")
    assert files.outputs[0].local_path == unused
    assert files.outputs[0].collect is False
    assert files.outputs[0].availability_state is None
    assert unused not in files.output_files
    assert unused not in [x.local_path for x in files.result_files]
    assert result in files.output_files
    assert matching_file(files, unused) is None
    assert matching_file(files, result) is not None

    record = SimpleNamespace(
        files=files,
        execution=SimpleNamespace(
            directory=SimpleNamespace(local=str(tmp_path), remote=None, target=str(tmp_path)),
        ),
    )
    reads, writes = _manifest_accesses(record, remote=False)
    assert FileReference(unused) in writes
    assert FileReference(result) in writes
    assert not reads


def test_uncollected_file_is_cleared_normally_before_launch(tmp_path):
    spec = spec_for(tmp_path)
    unused = tmp_path / "unused.dos"
    result = tmp_path / "result.dat"
    unused.write_text("stale")
    result.write_text("stale")
    prepare_target_outputs(local_execution_request(spec))
    assert not unused.exists()
    assert not result.exists()


def test_uncollected_file_is_never_required_or_captured(tmp_path):
    files = FileManifest.from_plan(spec_for(tmp_path).file_plan)
    unused = tmp_path / "unused.dos"
    unused.write_text("not a result")
    # A missing ordinary optional output must not be treated as required.
    files = discover_local_files(files, require_outputs=True)
    assert files.outputs[0].availability_state is None
    assert files.outputs[1].availability_state == "skipped"
    captured = capture_result_files(files)
    assert captured.captured_at is not None
    assert all(version.path != unused for version in captured.output_versions)
    assert not captured.output_versions
    assert captured.outputs[0].availability_state is None


def test_uncollected_outputs_not_downloaded_even_after_reattach(tmp_path):
    files = FileManifest.from_plan(spec_for(tmp_path).file_plan)
    remote_root = tmp_path / "remote"
    remote_root.mkdir()
    for name in ("unused.dos", "result.dat"):
        (remote_root / name).write_text(name)

    from kkrunner.files.manifest import FileMapping
    from kkrunner.runs.model import WorkingDirectory
    from kkrunner.execution import ExecutionStatus, RunState
    from .transfer_helpers import LoopbackFileTransfer

    mapping = FileMapping(tmp_path, remote_root)
    files = replace(files, mapping=mapping, outputs=replace(files.outputs, entries=tuple(
        replace(entry, remote_path=str(remote_root / Path(entry.local_path).name))
        for entry in files.outputs
    )))
    session = FileSession(
        LoopbackFileTransfer(),
        files, WorkingDirectory(tmp_path, remote_root),
    )
    final = asyncio.run(discover_and_collect(session, ExecutionStatus(RunState.FINISHED, return_code=0)))
    assert not (tmp_path / "unused.dos").exists()
    assert (tmp_path / "result.dat").read_text() == "result.dat"
    assert final.outputs[0].availability_state is None


def test_collect_false_rejected_for_inputs_caches_and_primary_stream(tmp_path):
    with pytest.raises(ValueError, match="collect=False"):
        FileManifest.from_plan(ExecutionSpec(
            ["python"],
            file_plan=FilePlan(directory=tmp_path, input_files=(FileSpec("input", collect=False),)),
        ).file_plan)
    with pytest.raises(ValueError, match="collect=False"):
        FileManifest.from_plan(ExecutionSpec(
            ["python"],
            file_plan=FilePlan(directory=tmp_path, cache_files=(FileSpec("cache", collect=False),)),
        ).file_plan)
    with pytest.raises(ValueError, match="collect=False"):
        FileManifest.from_plan(ExecutionSpec(
            ["python"],
            file_plan=FilePlan(directory=tmp_path, output_file=FileSpec("stdout", collect=False)),
        ).file_plan)


@pytest.mark.parametrize("excluded,kind", [("scratch.dat", "file"), ("scratch*.dat", "pattern")])
def test_output_glob_does_not_collect_excluded_files(tmp_path, excluded, kind):
    ignored = tmp_path / "scratch.dat"
    result = tmp_path / "result.dat"
    ignored.write_text("temporary")
    result.write_text("result")
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(directory=tmp_path, output_files=(FileSpec(excluded, kind=kind, collect=False), "*.dat")),
    )
    files = capture_result_files(FileManifest.from_plan(spec.file_plan))
    assert {version.path for version in files.output_versions} == {result}
    assert ignored not in {Path(entry.local_path) for entry in files.result_files}
    assert matching_file(files, ignored) is None
    assert matching_file(files, result) is not None


def test_output_glob_only_matching_excluded_files_is_not_an_artifact_failure(tmp_path):
    (tmp_path / "scratch.dat").write_text("temporary")
    files = FileManifest.from_plan(ExecutionSpec(
        ("true",),
        file_plan=FilePlan(directory=tmp_path, output_files=(FileSpec("scratch.dat", collect=False), "*.dat")),
    ).file_plan)
    files = capture_result_files(files)
    assert not files.failed_files
    assert not files.output_versions
    assert len(files.outputs) == 1
    assert files.availability_state == "skipped"


@pytest.mark.parametrize("excluded,kind", [("scratch.dat", "file"), ("scratch*.dat", "pattern")])
def test_remote_output_glob_does_not_download_excluded_files(tmp_path, excluded, kind):
    from .test_remote import _text_run, _processed_run

    executor, spec, workdir, remote_root = _text_run(
        tmp_path, declared_output_files=(FileSpec(excluded, kind=kind, collect=False), "*.dat"),
        code="from pathlib import Path; Path('scratch.dat').write_text('temporary'); Path('result.dat').write_text('result')",
    )
    runner = _processed_run(executor, spec)
    runner.run()
    assert (remote_root / "calculation" / "scratch.dat").read_text() == "temporary"
    assert not (workdir / "scratch.dat").exists()
    assert (workdir / "result.dat").read_text() == "result"
    assert matching_file(runner.files, workdir / "scratch.dat") is None


def test_remote_output_glob_exclusion_uses_mapped_path(tmp_path):
    from .test_remote import _text_run, _processed_run

    workdir = tmp_path / "local" / "calculation"
    workdir.mkdir(parents=True)
    (workdir / "alias").symlink_to(workdir, target_is_directory=True)
    executor, spec, workdir, remote_root = _text_run(
        tmp_path, declared_output_files=(
            FileSpec(workdir / "alias" / "scratch*.dat", kind="pattern", collect=False),
            "*.dat",
        ),
        code="from pathlib import Path; Path('scratch.dat').write_text('temporary'); Path('result.dat').write_text('result')",
    )
    runner = _processed_run(executor, spec)
    runner.run()
    assert (remote_root / "calculation" / "scratch.dat").exists()
    assert not (workdir / "scratch.dat").exists()
    assert (workdir / "result.dat").exists()


@pytest.mark.parametrize("remote", [False, True])
def test_output_globs_do_not_claim_inputs_or_caches(tmp_path, remote):
    from kkrunner.client import ExecutionClient
    from kkrunner.files import FileMapping
    from .test_remote import _executor
    import sys

    local = tmp_path / "local"
    local.mkdir()
    target = tmp_path / "remote"
    (local / "input.dat").write_text("input")
    (local / "cache.dat").write_text("old cache")
    (local / "protected").mkdir()
    (local / "protected" / "inside.dat").write_text("directory input")
    spec = ExecutionSpec(
        (sys.executable, "-c",
         "from pathlib import Path; "
         "assert Path('input.dat').read_text() == 'input'; "
         "assert Path('protected/inside.dat').read_text() == 'directory input'; "
         "Path('cache.dat').write_text('new cache'); "
         "Path('result.dat').write_text('result')"),
        file_plan=FilePlan(
        directory=local,
        input_files=("input.dat", FileSpec("protected", kind="directory")),
        cache_files=("cache.dat",),
        output_files=("**/*.dat", "input*.dat"),
        mapping=FileMapping(local_root=local, remote_root=target),
        output_sync="always",
    ),
    )
    client = _executor() if remote else ExecutionClient()
    run = client.create_run(spec, tracked=False)
    assert run.run().return_code == 0
    assert {version.path for version in run.files.output_versions} == {local / "result.dat"}
    assert (local / "cache.dat").read_text() == "new cache"
    assert matching_file(run.files, local / "input.dat") is None
    assert matching_file(run.files, local / "protected" / "inside.dat") is None
    assert matching_file(run.files, local / "cache.dat") is not None
    assert not any(entry.is_pattern() for entry in run.files.outputs)


def test_local_output_glob_excludes_input_and_cache_aliases(tmp_path):
    source = tmp_path / "input.dat"
    source.write_text("input")
    cache = tmp_path / "cache.dat"
    cache.write_text("cache")
    (tmp_path / "input-alias.dat").symlink_to(source)
    (tmp_path / "cache-alias.dat").symlink_to(cache)
    result = tmp_path / "result.dat"
    result.write_text("result")
    files = capture_result_files(FileManifest.from_plan(ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
        directory=tmp_path,
        input_files=("input.dat",),
        cache_files=("cache.dat",),
        output_files=("*.dat",),
    ),
    ).file_plan))
    assert {version.path for version in files.output_versions} == {result}
    assert matching_file(files, tmp_path / "input-alias.dat") is None
    assert matching_file(files, tmp_path / "cache-alias.dat") is None
    assert any(entry.local_path == str(cache) for entry in files.caches)
