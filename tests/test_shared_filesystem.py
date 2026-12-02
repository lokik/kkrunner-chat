"""Shared staging uses a single filesystem and retains the remote execution paths."""

from kkrunner.runs.records import RunRecord
from tests._helpers import ordinary_outputs
from ._helpers import input_version
from tests._helpers import execution_configuration

import kkrunner.client.file_session as file_session_module
from kkrunner.files import OutputFiles
from kkrunner.files.manifest import FileSyncPolicy
from ._helpers import attached_file_fixture
from ._helpers import mapped_file_session, discover_and_collect

from dataclasses import asdict
from pathlib import Path

import pytest

from ._helpers import save_snapshot

from kkrunner import RunFileState
from kkrunner import ExecutionSpec, RunState, FileSpec
from kkrunner.targets import LocalTarget
from kkrunner.files import FileMapping
from kkrunner.files.manifest import FileManifest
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


@pytest.mark.parametrize("policy", [FileSyncPolicy.ALWAYS, FileSyncPolicy.NEVER])
def test_shared_filesystem_staging_and_finalization(tmp_path, monkeypatch, policy):
    from kkrunner import RunManager, RunStore
    from kkrunner.targets import SshTarget
    from kkrunner.client.file_access import snapshot_file
    from kkrunner.files import transport

    local = tmp_path / "local"
    local.mkdir()
    remote = tmp_path / "remote"
    remote.symlink_to(local, target_is_directory=True)
    (local / "written").write_text("generated input")
    (local / "tree").mkdir()
    (local / "tree" / "data").write_text("data")
    mapping = FileMapping(local_root=local, remote_root=remote, shared_filesystem=True, filesystem_id="shared")
    spec = ExecutionSpec.from_declarations(
        ("true", str(local / "in")),
        directory=str(local),
        input_file=local / "in",
        output_file=local / "stdout",
        error_file=local / "stderr",
        input_files=(FileSpec(local / "tree", kind="directory"), FileSpec(local / "written", write=True)),
        output_files=(local / "*.dat", FileSpec(local / "outdir", kind="directory")),
        cache_files=(local / "cache-*",),
        mapping=mapping,
        input_sync=policy, output_sync=policy,
    )
    assert spec.files.input_sync is spec.files.output_sync is policy
    staging_directory, session = mapped_file_session(execution_configuration(target=SharedMount()), spec)
    with pytest.raises(FileNotFoundError, match="Shared input file does not exist"):
        file_session_module.prepare_submission(session.record, spec=spec)
    (local / "in").write_text("input")
    request, staged_files = file_session_module.prepare_submission(session.record, spec=spec)
    session = attached_file_fixture(session.target, staged_files)
    assert request["directory"] == str(remote)
    assert [str(remote / "in"), "file"] in request["protected_declarations"]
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
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=local,
        remote_directory=remote, target=SshTarget("cluster"), files=staged_files))
    record = save_snapshot(record, state=RunState.RUNNING, execution=record.execution.submitted("shared-job"))

    def call(target, operation, identity):
        assert operation.method == "status" and identity == ["shared-job"]
        return [{"state": "finished", "return_code": 0}]

    def unexpected(*args, **kwargs):
        pytest.fail("No separate file observation or transfer for shared files")

    monkeypatch.setattr(SshTarget, "call", call)
    monkeypatch.setattr(SshTarget, "call_stream", unexpected)
    monkeypatch.setattr(transport, "get_files", unexpected)
    monkeypatch.setattr(transport, "put_files", unexpected)
    finished, = manager.refresh((record,))
    assert finished.state == RunState.FINISHED
    files = finished.files
    assert files.shared_filesystem
    assert files.outputs.first_failed_file is None
    assert {Path(_path).name for _path, version in files.outputs.versions_by_path().items()} == {
        "stdout", "stderr", "result.dat", "alias.dat", "result",
    }
    assert any(cache.availability_state == "available" for cache in files.outputs.caches)
    assert all(entry.version.is_current(entry.local_path) for entry in files.inputs if entry.version is not None)
    assert all(version.is_current(path) for path, version in files.outputs.versions_by_path().items())

    for name in ("result.dat", "alias.dat", "outdir/result", "cache-one"):
        member, = [entry for entry in (*ordinary_outputs(files.outputs), *files.outputs.caches)
                   if entry.local_path == str(local / name)]
        assert member.remote_path == str(remote / name)

    assert snapshot_file(finished, local / "stdout") == b"out"
    (local / "stdout").unlink()
    assert manager.retrieve_result_files(finished) == finished


@pytest.mark.parametrize("field,value,error", [
    ("shared_filesystem", 1, TypeError),
    ("filesystem_id", "", ValueError),
])
def test_mapping_rejects_invalid_shared_fields(tmp_path, field, value, error):
    from kkrunner.files.manifest import FileMapping

    with pytest.raises(error):
        FileMapping(local_root=tmp_path, remote_root="/remote", **{field: value})
