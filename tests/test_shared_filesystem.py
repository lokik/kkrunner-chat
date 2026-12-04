"""Shared staging uses a single filesystem and retains the remote execution paths."""

from kkrunner.runs.records import RunRecord
from tests._helpers import ordinary_outputs, forbidden
from ._helpers import input_version
from tests._helpers import execution_configuration

import kkrunner.client.file_session as file_session_module
from kkrunner.files.manifest import FileSyncPolicy
from ._helpers import attached_file_fixture
from ._helpers import mapped_file_session

from pathlib import Path

import pytest

from ._helpers import save_snapshot

from kkrunner import ExecutionSpec, RunState, FileSpec
from kkrunner.targets import LocalTarget
from kkrunner.files import FileMapping


class SharedMount(LocalTarget):
    """Loopback target exposing the same files at a different root."""

    is_local = False
    supports_file_transfer = True

    def run(self, argv, **kwargs):
        assert argv[:3] == ("mkdir", "-p", "--")
        Path(argv[3]).mkdir(parents=True, exist_ok=True)

    call = call_async = call_stream = staticmethod(forbidden("Shared files must not be observed or transferred remotely"))


@pytest.mark.parametrize("policy", [FileSyncPolicy.ALWAYS, FileSyncPolicy.NEVER])
def test_shared_filesystem_staging_and_finalization(tmp_path, monkeypatch, policy):
    from kkrunner import RunManager, RunStore
    from kkrunner.targets import SshTarget
    from kkrunner.files import transport

    local = tmp_path / "local[1]"
    local.mkdir()
    remote = tmp_path / "remote[1]"
    remote.symlink_to(local, target_is_directory=True)
    decoy = tmp_path / "remote1"
    decoy.mkdir()
    for root in (remote, decoy):
        (root / "old.dat").write_text("old")
        (root / "cache-one.dat").write_text("cache")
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
    (local / "cache-old").write_text("before")
    request, staged_files = file_session_module.prepare_submission(session.record, spec=spec)
    session = attached_file_fixture(session.target, staged_files)
    assert request["directory"] == str(remote)
    assert request["output_file"] == str(remote / "stdout")
    assert request["argv"][-1] == str(remote / "in")
    assert input_version(session.files, local / "in").is_current(local / "in")
    assert input_version(session.files, local / "tree" / "data").is_current(local / "tree" / "data")
    assert not (local / "stdout").exists()
    from kkrunner.files.fingerprints import file_fingerprint
    caches = {entry.local_path: entry.version for entry in staged_files.input_members if entry.cache_only}
    assert set(caches) == {str(local / name) for name in ("cache-old", "cache-one.dat")}
    assert all(version.digest is None and version.fingerprint == file_fingerprint(path)
               for path, version in caches.items())

    # Staging only prepares the cleanup request; native launch executes it.
    assert (remote / "old.dat").read_text() == "old"
    from kkrunner.files.queries import clear_target_outputs
    clear_target_outputs(request["output_cleanup"])
    assert not (remote / "old.dat").exists()
    assert (remote / "cache-one.dat").read_text() == "cache"
    assert (decoy / "old.dat").read_text() == "old"
    (remote / "stdout").write_text("out")
    (remote / "stderr").write_text("err")
    (remote / "result.dat").write_text("artifact")
    (remote / "alias.dat").symlink_to("result.dat")
    (remote / "cache-one.dat").write_text("new cache")
    (remote / "outdir").mkdir()
    (remote / "outdir" / "result").write_text("directory")
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = save_snapshot(RunRecord.new(directory=local, remote_directory=remote,
        target=SshTarget("cluster"), files=staged_files), store=manager.store,
        state=RunState.RUNNING, backend_id="shared-job")

    def call(target, operation, identity):
        assert operation.method == "status" and identity == ["shared-job"]
        return [{"state": "finished", "return_code": 0}]

    unexpected = forbidden("No separate file observation or transfer for shared files")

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

    for name in ("result.dat", "alias.dat", "outdir/result", "cache-one.dat"):
        member, = [entry for entry in (*ordinary_outputs(files.outputs), *files.outputs.caches)
                   if entry.local_path == str(local / name)]
        assert member.remote_path == str(remote / name)

    (local / "stdout").unlink()
    assert manager.retrieve_result_files(finished) == finished
