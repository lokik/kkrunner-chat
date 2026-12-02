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
from kkrunner.runs.base import SubmissionNotStarted

from .transfer_helpers import LoopbackFileTransfer as _OperationLoopbackTransport
from .test_remote import _processed_run, _text_run, transfer_log


def test_remote_wildcard_roles_share_one_execution_and_keep_individual_members(tmp_path, transfer_log):
    from pathlib import Path
    from kkrunner import FileSpec

    local, remote = (tmp_path / side / "calculation" for side in ("local", "remote"))
    local.mkdir(parents=True)
    remote.mkdir(parents=True)
    initial = {"file-a.pot": "a", "file-b.pot": "b", "file[1].pot": "literal", "cache[1].dat": "cache", "ignored.txt": "ignored",
               "part-stale.dat": "old local result", "restart-a.dat": "old",
               "restart-base.dat": "unchanged", "separate.dat": "before"}
    for name, value in initial.items():
        (local / name).write_text(value)
    (remote / "part-stale.dat").write_text("stale")
    (remote / "file1.pot").write_text("stale")
    (local / "alias").symlink_to(local, target_is_directory=True)
    generated = {"bands.dat": "exact", "part-a.dat": "a", "part-b.dat": "b", "file1.pot": "result", "cache1.dat": "result",
                 "restart-a.dat": "new", "restart-b.dat": "created", "separate.dat": "after", "fresh-cache.dat": "fresh"}
    code = (
        "from pathlib import Path\n"
        "assert Path('restart-a.dat').read_text() == 'old'\n"
        "assert Path('restart-base.dat').read_text() == 'unchanged'\n"
        "assert Path('file[1].pot').read_text() == 'literal' and not Path('file1.pot').exists()\n"
        "print(':'.join(Path(name).read_text() for name in ('file-a.pot', 'file-b.pot')))\n"
        f"for name, value in {generated!r}.items(): Path(name).write_text(value)\n"
    )
    client, spec, _, _ = _text_run(
        tmp_path, declared_input_files=(
            FileSpec(local / "file*.pot", kind="pattern", optional=True), local / "alias" / "file*.pot",
            FileSpec("optional.pot", optional=True),
            FileSpec("optional-*.pot", kind="pattern", optional=True),
        ),
        declared_output_files=(
            local / "bands.dat", local / "part-a.dat", local / "alias" / "part-*.dat",
            FileSpec(local / "part-*.dat", kind="pattern", optional=True), local / "file*.pot", local / "cache*.dat",
            FileSpec("optional-result.dat", optional=True),
            FileSpec("*_SCFSTART.dos", kind="pattern", optional=True),
        ),
        declared_cache_files=(local / "restart-a.dat", local / "alias" / "restart-*.dat", local / "separate.dat",
                              local / "fresh-cache.dat", local / "not-present-*.pot", local / "cache[[]1].dat"),
        output_files=FileSyncPolicy.CHANGED, code=code,
    )
    run = _processed_run(client, spec)
    result = run.run()
    assert result.return_code == 0 and result.output == b"a:b\n"
    assert all((remote / name).read_text() == initial[name] for name in ("file-a.pot", "file-b.pot", "file[1].pot"))
    assert sum(entry.local_path == str(local / "file[1].pot") for entry in run.record.files.inputs) == 1
    assert input_version(run.record.files, local / "file[1].pot").is_current(local / "file[1].pot")
    assert not (remote / "ignored.txt").exists()
    assert not list(remote.glob("optional*.pot"))
    assert not any(source == local / "fresh-cache.dat" for source, _ in transfer_log.uploads)
    assert not list(local.glob("not-present-*.pot")) and not list(remote.glob("not-present-*.pot"))
    assert not (remote / "part-stale.dat").exists()
    assert (local / "part-stale.dat").read_text() == initial["part-stale.dat"]

    outputs = {Path(entry.local_path).name: entry for entry in ordinary_outputs(run.record.files.outputs)}
    caches = {Path(entry.local_path).name: entry for entry in run.record.files.outputs.caches}
    expected_outputs = {"bands.dat", "part-a.dat", "part-b.dat", "file1.pot", "cache1.dat"}
    assert not outputs["part-b.dat"].optional
    assert "cache[1].dat" not in outputs
    assert (local / "cache[1].dat").read_text() == "cache"
    assert expected_outputs <= outputs.keys()
    assert outputs["optional-result.dat"].availability_state == "skipped"
    assert not any(entry.is_pattern() for entry in (*outputs.values(), *caches.values()))
    assert not {"part-stale.dat", "part-*.dat"} & outputs.keys()
    assert (local / "restart-base.dat").read_text() == (remote / "restart-base.dat").read_text() == "unchanged"
    assert not any(source == remote / "restart-base.dat" for source, _ in transfer_log.downloads)

    for name, value in generated.items():
        entry = outputs[name] if name in expected_outputs else caches[name]
        assert entry.kind == "file"
        assert entry.local_path == str(local / name)
        assert entry.availability_state == "available"
        assert (local / name).read_text() == value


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
        mapping=FileMapping(local, remote), output_sync="always")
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
    assert all((local / name).read_text() == name for name in names)
    assert not (local / "part-later.dat").exists()
    assert not (local / "tree/later.dat").exists()
    assert {_path for _path, version in result.outputs.versions_by_path().items()} == {
        str(local / name) for name in names
    }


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
    with pytest.raises(SubmissionNotStarted, match="input pattern did not match"):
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


