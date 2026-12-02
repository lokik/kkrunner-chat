from tests._helpers import ordinary_outputs
from ._helpers import input_version, input_versions
from tests._helpers import execution_configuration

from ._helpers import collect_fixture, discover_fixture, file_fixture
from ._helpers import mapped_file_session
import kkrunner.client.file_session as file_session_module

import pytest

from kkrunner.files.manifest import FileSyncPolicy
from kkrunner.files import OutputFiles
from kkrunner.files.queries import query_files as _query_files

from .transfer_helpers import LoopbackFileTransfer as _OperationLoopbackTransport
from .test_remote import _processed_run, _text_run, transfer_log


@pytest.mark.parametrize("digest", [True, False])
def test_concrete_results_share_observation_across_declarations(tmp_path, transfer_log, digest):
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
            if operation.function is not _query_files:
                return super().call(operation, *args, **kwargs)
            sources = args[0]
            root = kwargs.get("root")
            sources = tuple(sources)
            if root is None:
                calls.append(sources)
            return super().call(operation, *args, **kwargs)

    files = FileManifest(
        outputs=OutputFiles(declarations=(
            FileEntry(local / "exact.dat", remote / "exact.dat"),
            FileEntry(local / "part-*.dat", remote / "part-*.dat", kind="pattern"),
            FileEntry(local / "tree", remote / "tree", kind="tree"),
        )),
        mapping=FileMapping(local, remote), output_sync=FileSyncPolicy.ALWAYS)
    session = file_fixture(Target(), files)
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    discover_fixture(session, status)
    for name in ("part-later.dat", "tree/later.dat"):
        (remote / name).write_text("not selected")
    result = collect_fixture(session, sync=False, digest_regular_files=digest)
    assert calls == [tuple(str(remote / name) for name in names)]
    assert [pairs for direction, pairs, _ in transfer_log.batches if direction == "get"] == [
        tuple((remote / name, local / name) for name in names)
    ]
    assert not (local / "part-later.dat").exists()
    assert not (local / "tree/later.dat").exists()
    versions = result.outputs.versions_by_path()
    assert set(versions) == {str(local / name) for name in names}
    for path, version in versions.items():
        assert (version.digest is not None) == digest and version.is_current(path)


@pytest.mark.parametrize("missing", ["literal", "pattern"])
def test_missing_required_input_prevents_any_upload(tmp_path, transfer_log, missing):
    from kkrunner import FileSpec, ExecutionSpec, RunFileState, RunState
    from kkrunner.files import FileMapping
    from kkrunner.execution import FailurePhase
    from tests._helpers import configured_run, paired_directories

    local, remote = paired_directories(tmp_path)
    (local / "present-a.dat").write_text("input")
    if missing == "pattern":
        (local / "alias").symlink_to(local, target_is_directory=True)
        declarations = ("present-*.dat", FileSpec("missing-*.dat", kind="pattern", optional=True),
                        "alias/missing-*.dat")
        match, method = "input pattern did not match", "run"
    else:
        declarations = ("present-a.dat", "missing.inp")
        (remote / "missing.inp").write_text("remote copy cannot satisfy ALWAYS")
        match, method = "Local input file", "submit"
    spec = ExecutionSpec.from_declarations(("ignored",), directory=local,
        input_files=declarations, input_sync="always", mapping=FileMapping(local, remote))
    run = configured_run(execution_configuration("kkrunner", target=_OperationLoopbackTransport()), spec, tracked=False)
    with pytest.raises(FileNotFoundError, match=match) as caught:
        getattr(run, method)()
    assert not transfer_log.uploads
    assert (run.state, run.file_state) == (RunState.NEW, RunFileState.FAILED)
    assert run.record.file_failure_phase == FailurePhase.PREPROCESSING
    assert run.backend_id is None and run.exception is caught.value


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
    spec = ExecutionSpec.from_declarations(
        argv=("ignored",),
        directory=local,
        input_files=(pattern,),
        mapping=FileMapping(local_root=local, remote_root=tmp_path / "remote"),
    )
    staging_directory, session = mapped_file_session(execution_configuration(target=target), spec)
    _, staged_files = file_session_module.prepare_submission(session.record, spec=spec, sync=False, digest_inputs=False)
    files = staged_files
    member, = files.inputs
    assert member.local_path == str(source)
    assert member.kind == "file"
    assert member.availability_state == "available"
    assert not member.is_pattern()
    assert all(version.digest is None for version in input_versions(files))
    if remote:
        assert member.remote_path == str(tmp_path / "remote" / source.name)


