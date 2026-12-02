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


def test_remote_wildcard_roles_share_one_execution_and_keep_individual_members(tmp_path, transfer_log):
    from pathlib import Path

    local, remote = (tmp_path / side / "calculation" for side in ("local", "remote"))
    local.mkdir(parents=True)
    remote.mkdir(parents=True)
    for name in ("file[1].pot", "restart-a.dat", "restart-base.dat", "ignored.txt"):
        (local / name).write_text(name)
    (remote / "part-stale.dat").write_text("stale")
    code = (
        "from pathlib import Path\n"
        "print(Path('file[1].pot').read_text())\n"
        "assert not Path('part-stale.dat').exists()\n"
        "Path('part-a.dat').write_text('result')\n"
        "Path('restart-a.dat').write_text('updated')\n"
    )
    client, spec, _, _ = _text_run(tmp_path, declared_input_files=("file*.pot",),
        declared_output_files=("part-*.dat", "file*.pot"),
        declared_cache_files=("restart-*.dat",), output_files=FileSyncPolicy.CHANGED, code=code)
    run = _processed_run(client, spec)
    result = run.run()
    assert result.return_code == 0 and result.output == b"file[1].pot\n"
    files = run.record.files
    assert input_version(files, local / "file[1].pot").is_current(local / "file[1].pot")
    assert not (remote / "ignored.txt").exists()
    assert {Path(entry.local_path).name for entry in ordinary_outputs(files.outputs)} == {"part-a.dat"}
    assert (local / "part-a.dat").read_text() == "result"
    assert (local / "restart-a.dat").read_text() == "updated"
    assert not any(source == remote / "restart-base.dat" for source, _ in transfer_log.downloads)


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
    result = collect_fixture(session, status, sync=False)
    assert calls == [tuple(str(remote / name) for name in names)]
    assert [pairs for direction, pairs, _ in transfer_log.batches if direction == "get"] == [
        tuple((remote / name, local / name) for name in names)
    ]
    assert not (local / "part-later.dat").exists()
    assert not (local / "tree/later.dat").exists()


def test_all_local_patterns_are_resolved_before_upload(tmp_path, transfer_log):
    transport = _OperationLoopbackTransport()
    workdir = tmp_path / "local" / "calculation"
    workdir.mkdir(parents=True)
    (workdir / "present-a.dat").write_text("input")
    (workdir / "alias").symlink_to(workdir, target_is_directory=True)
    from kkrunner import FileSpec
    executor, spec, _, _ = _text_run(
        tmp_path, transport,
        declared_input_files=(workdir / "present-*.dat", FileSpec(workdir / "missing-*.dat", kind="pattern", optional=True),
                              workdir / "alias" / "missing-*.dat"),
    )
    with pytest.raises(FileNotFoundError, match="input pattern did not match"):
        _processed_run(executor, spec).run()
    assert transfer_log.uploads == []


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


