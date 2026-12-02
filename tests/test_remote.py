from tests._helpers import stage_request, project_request
from tests._helpers import ordinary_outputs
from ._helpers import input_version, input_versions
from tests._helpers import execution_configuration, configured_run

import kkrunner.client.file_session as file_session_module
from kkrunner.files import OutputFiles
from ._helpers import attached_file_fixture, file_fixture
from ._helpers import mapped_file_session, discover_and_collect

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from kkrunner.runs.model import WorkingDirectory

from kkrunner import RunFileState
from kkrunner.files.manifest import FileSyncPolicy
from kkrunner.files.queries import query_files as _query_files
from kkrunner.backends import SupervisedBackend
from kkrunner.targets import SshTarget, LocalTarget
from kkrunner.files import FileMapping
from kkrunner.runs.base import ExecutionSpec, FailurePhase, RunState, SubmissionNotStarted
from kkrunner.runs.run import Run

from .transfer_helpers import LoopbackFileTransfer


@pytest.fixture
def transfer_log(monkeypatch):
    """Record actual file-layer requests without replacing their execution."""
    from kkrunner.files import transport

    log = SimpleNamespace(uploads=[], downloads=[], batches=[])

    def observe(operation, direction, entries):
        def transfer(target, files, source_directory, destination_directory, **kwargs):
            files = tuple(files)
            pairs = observed_pairs(files, source_directory, destination_directory)
            entries.extend(pairs)
            log.batches.append((direction, tuple(pairs), kwargs))
            return operation(target, files, source_directory, destination_directory, **kwargs)
        return transfer

    monkeypatch.setattr(transport, "put_files", observe(transport.put_files, "put", log.uploads))
    monkeypatch.setattr(transport, "get_files", observe(transport.get_files, "get", log.downloads))
    return log


class _OperationLoopbackTransport(LoopbackFileTransfer):
    """Local subprocess and file transport viewed as a remote SSH target."""

    host = "loopback"
    is_local = False
    python_command = (sys.executable,)


def observed_pairs(files, source_directory, destination_directory):
    from kkrunner.files.transfer import archive_file_maps

    source, destination = Path(source_directory), Path(destination_directory)
    members, _, _ = archive_file_maps(files, source, destination)
    return [(source / first, destination / second) for second, first in members.items()]


def _processed_run(executor, spec):
    """Add test-only result processing above the raw remote runner."""

    def process(outcome):
        output = (b"" if outcome.output_file is None or not Path(outcome.output_file).exists()
                  else Path(outcome.output_file).read_bytes())
        error = (b"" if outcome.error_file is None or not Path(outcome.error_file).exists()
                 else Path(outcome.error_file).read_bytes())
        return SimpleNamespace(return_code=outcome.return_code, output=output, error=error)

    return configured_run(executor, spec, tracked=False, process_result=process)


def _executor(target=None, **kwargs):
    backend = kwargs.pop("backend", SupervisedBackend)
    return execution_configuration(backend, target=target or _OperationLoopbackTransport(), **kwargs)


def _launch(local_root, remote_root, *, input_files=FileSyncPolicy.CHANGED, output_files=FileSyncPolicy.CHANGED):
    return dict(mapping=FileMapping(local_root, remote_root),
                input_sync=input_files, output_sync=output_files)


def _text_run(
    tmp_path,
    target=None,
    *,
    declared_input_files=(),
    declared_output_files=(),
    declared_cache_files=(),
    code=None,
    input_files=FileSyncPolicy.CHANGED,
    output_files=FileSyncPolicy.CHANGED,
    **executor_kwargs,
):
    local_root = tmp_path / "local"
    workdir = local_root / "calculation"
    workdir.mkdir(parents=True, exist_ok=True)
    input_file = (workdir / "input.txt").open("w+b")
    input_file.write(b"hello")
    input_file.seek(0)
    output_file = workdir / "output.txt"
    remote_root = tmp_path / "remote"
    executor = _executor(target=target, **executor_kwargs)
    spec = ExecutionSpec.from_declarations(
        argv=(sys.executable, "-c", code or "print('ok')"),
        input_file=input_file,
        output_file=output_file,
        directory=str(workdir),
        stdin=input_file,
        input_files=(input_file, *declared_input_files),
        output_files=(output_file, *declared_output_files),
        cache_files=declared_cache_files,
        **_launch(local_root, remote_root, input_files=input_files, output_files=output_files),
    )
    return (executor, spec, workdir, remote_root)


def _expose_shared_input(remote_root, name, data):
    """Simulate an input already visible in the remote view of shared storage."""
    remote = remote_root / "calculation" / name
    remote.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        remote.write_text(data)
    else:
        remote.write_bytes(data)
    return remote


def test_remote_provenance_uses_target_input_and_final_cache_without_sync(tmp_path):
    from kkrunner.files.queries import query_files
    from kkrunner.files.versions import file_digest
    from kkrunner.execution import ExecutionStatus

    class FilesOnlyTransport(_OperationLoopbackTransport):
        def run(self, argv, **_kwargs):
            assert argv[:3] == ("mkdir", "-p", "--")
            Path(argv[3]).mkdir(parents=True, exist_ok=True)

    client, spec, local, remote = _text_run(
        tmp_path, target=FilesOnlyTransport(),
        input_files=FileSyncPolicy.NEVER, output_files=FileSyncPolicy.NEVER,
        declared_cache_files=("cache.dat",),
    )
    target_input = _expose_shared_input(remote, "input.txt", b"already on target")
    target_cache = _expose_shared_input(remote, "cache.dat", b"old cache")
    staging_directory, part_files = mapped_file_session(client, spec)
    _, staged_files = file_session_module.prepare_submission(part_files.record, spec=spec)
    part_files = attached_file_fixture(part_files.target, staged_files)
    version = input_version(part_files.files, local / "input.txt")
    assert version.digest == file_digest(target_input)
    assert not version.is_current(local / "input.txt")

    target_input.write_bytes(b"changed after launch")
    target_cache.write_bytes(b"new cache")
    manifest = discover_and_collect(part_files, ExecutionStatus(RunState.FINISHED, return_code=None))
    assert input_version(manifest, local / "input.txt") == version
    assert manifest.outputs.caches[0].local_path == str(local / "cache.dat")
    assert target_cache.read_bytes() == b"new cache"


def test_remote_execution_stages_declared_inputs_and_streams_result(tmp_path, transfer_log):
    local, remote = tmp_path / "calculation", tmp_path / "remote"
    local.mkdir()
    input_file = (local / "input.txt").open("w+b")
    input_file.write(b"hello")
    input_file.seek(0)
    potential = local / "start.pot"
    potential.write_text("potential")
    output_file = (local / "output.txt").open("wb")
    executor = _executor()
    spec = ExecutionSpec.from_declarations(
        argv=(sys.executable, "-c",
              "import pathlib, sys; print(sys.stdin.buffer.read().decode().upper() + ':' + pathlib.Path('start.pot').read_text())"),
        input_file=input_file, output_file=output_file, stdin=input_file,
        input_files=(input_file, potential), directory=local, **_launch(tmp_path, remote),
    )
    seen, submitted = [], []
    run = _processed_run(executor, spec)
    run.add_output_listener(lambda text, kind: seen.append((text, kind)))
    result = run.run(on_submitted=lambda _: submitted.append(output_file.closed))
    assert submitted == [True]
    assert run.state == RunState.FINISHED and result.return_code == 0
    assert result.output == b"HELLO:potential\n" and result.error == b""
    assert seen == [("HELLO:potential\n", "out")]
    assert run.backend_id is not None
    assert run.record.execution.target is executor.target
    assert Path(run.record.execution.directory.remote) == remote / "calculation"
    assert (remote / "calculation/start.pot").read_text() == "potential"
    assert transfer_log.uploads.count((local / "input.txt", remote / "calculation/input.txt")) == 1


def test_remote_input_file_and_stdin_staged_only_once(tmp_path, transfer_log):
    transport = _OperationLoopbackTransport()
    executor, spec, _, remote_root = _text_run(tmp_path, transport)
    staging_directory, session = mapped_file_session(executor, spec)

    try:
        request, _ = file_session_module.prepare_submission(session.record, spec=spec)
        target = remote_root / "calculation" / "input.txt"
        assert request["stdin"] == str(target)
        assert request["protected_declarations"] == [[str(target), "file"]]
        assert [destination for _, destination in transfer_log.uploads] == [target]
    finally:
        spec.flush_handles[0].close()


def test_remote_executor_uses_remote_only_input(tmp_path, transfer_log):
    observations = []

    class Target(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            if operation.resolve() is not _query_files:
                return super().call(operation, *args, **kwargs)
            sources = args[0]
            digest = kwargs.get("digest", False)
            sources = tuple(sources)
            if str(remote_file) in sources:
                observations.append(digest)
            return super().call(operation, *args, **kwargs)

    transport = Target()
    workdir = tmp_path / "local" / "calculation"
    workdir.mkdir(parents=True)
    remote_only = workdir / "remote-only.dat"
    remote_file = tmp_path / "remote" / "calculation" / "remote-only.dat"
    remote_file.parent.mkdir(parents=True)
    remote_file.write_text("remote")
    executor, spec, _, _ = _text_run(
        tmp_path,
        transport,
        declared_input_files=(remote_only,),
        code="import pathlib; print(pathlib.Path('remote-only.dat').read_text())",
    )
    result = _processed_run(executor, spec).run()
    assert result.output == b"remote\n"
    assert not remote_only.exists()
    assert all((dst != remote_file for _, dst in transfer_log.uploads))
    # The untracked auxiliary input needs existence evidence, not a digest.
    assert len(observations) == 1
    assert isinstance(observations[0], dict)
    assert str(remote_file) not in observations[0]


@pytest.mark.parametrize("policy", tuple(FileSyncPolicy))
def test_remote_input_policies_for_regular_and_directory_members(tmp_path, policy, transfer_log):
    from kkrunner import FileSpec
    from kkrunner.files.queries import file_digest

    local = tmp_path / "local/calculation"
    remote = tmp_path / "remote/calculation"
    cases = {"same": "same", "different": "old"}
    if policy == FileSyncPolicy.MISSING:
        cases["missing"] = None
    declarations, expected = [], {}
    for case, remote_value in cases.items():
        path = local / case
        path.mkdir(parents=True)
        (path / "value").write_text("same")
        (path / "empty").mkdir()
        (local / f"{case}.dat").write_text("same")
        declarations.extend((FileSpec(path, kind="directory"), local / f"{case}.dat"))
        if remote_value is not None:
            (remote / case).mkdir(parents=True)
            (remote / case / "value").write_text(remote_value)
            (remote / f"{case}.dat").write_text(remote_value)
        if remote_value == "old":
            (remote / case / "obsolete").write_text("obsolete")
        upload = (policy == FileSyncPolicy.ALWAYS or remote_value is None
                  or policy == FileSyncPolicy.CHANGED and remote_value != "same")
        for name in (f"{case}/value", f"{case}.dat"):
            expected[name] = ("same" if upload else remote_value, upload)

    code = "from pathlib import Path; " + "; ".join(
        f"assert Path({name!r}).read_text() == {value!r}"
        for name, (value, _) in expected.items()
    )
    executor, spec, _, remote_root = _text_run(
        tmp_path, _OperationLoopbackTransport(), input_files=policy,
        declared_input_files=tuple(declarations), code=code,
    )
    if policy == FileSyncPolicy.NEVER:
        _expose_shared_input(remote_root, "input.txt", b"hello")
    runner = _processed_run(executor, spec)
    assert runner.run(validate_inputs=lambda _: None).return_code == 0
    files = runner.record.files
    assert input_version(files, local / "input.txt").digest is not None
    for name, (value, upload) in expected.items():
        assert (remote / name).read_text() == value
        assert (transfer_log.uploads.count((local / name, remote / name))) == int(upload)
        assert input_version(files, local / name).digest == file_digest(remote / name)
    for case in cases:
        assert input_version(files, local / case) is None
        assert (remote / case / "empty").is_dir() == (policy != FileSyncPolicy.NEVER)
    obsolete = "different/obsolete"
    assert (remote / obsolete).read_text() == "obsolete"
    assert input_version(files, local / obsolete).digest == file_digest(remote / obsolete)


def test_remote_never_policy_ignores_missing_input_and_output_members(tmp_path, transfer_log):
    from kkrunner import FileSpec

    executor, spec, workdir, remote_root = _text_run(
        tmp_path, _OperationLoopbackTransport(), input_files="never", output_files="never",
        declared_input_files=(FileSpec("missing-input.dat"), FileSpec("missing-input-tree", kind="directory")),
        declared_output_files=(FileSpec("missing-output.dat"), FileSpec("missing-output-tree", kind="directory")),
        code="print('done')",
    )
    _expose_shared_input(remote_root, "input.txt", b"hello")
    run = _processed_run(executor, spec)
    assert run.run().return_code == 0
    assert not list(workdir.glob("missing-*"))
    assert run.record.files.input_declarations is None
    assert not any("missing-input" in entry.local_path for entry in run.record.files.inputs)
    assert not transfer_log.uploads
    assert not transfer_log.downloads


def test_remote_input_policy_always_requires_local_file(tmp_path):
    missing = tmp_path / "local" / "calculation" / "missing.dat"
    remote = tmp_path / "remote" / "calculation" / "missing.dat"
    remote.parent.mkdir(parents=True)
    remote.write_text("remote")
    executor, spec, _, _ = _text_run(tmp_path, declared_input_files=(missing,), input_files="always")
    with pytest.raises(SubmissionNotStarted, match="Local input file"):
        _processed_run(executor, spec).run()


@pytest.mark.parametrize("policy", tuple(FileSyncPolicy))
def test_remote_output_policies_for_files_trees_and_caches(tmp_path, policy, transfer_log):
    from kkrunner import FileSpec

    queries, hashed = [], []

    class Observed(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            result = super().call(operation, *args, **kwargs)
            if operation.resolve() is _query_files:
                queries.append((tuple(args[0]), kwargs.get("digest", False)))
                hashed.extend(path for path, item in result.items() if "digest" in item)
            return result

    local = tmp_path / "local/calculation"
    remote = tmp_path / "remote/calculation"
    local.mkdir(parents=True)
    cases = {
        "same": ("same", "same"),
        "different": ("local", "remote"),
        "different-same-size": ("local", "other"),
        "missing-on-server": ("local", None),
        "missing-locally": (None, "remote"),
    }
    trees = {
        FileSyncPolicy.ALWAYS: ("same", "missing-on-server"),
        FileSyncPolicy.CHANGED: ("same", "different-same-size"),
        FileSyncPolicy.MISSING: ("different-same-size", "missing-locally"),
        FileSyncPolicy.NEVER: ("different-same-size",),
    }[policy]
    outputs, code, members = [], ["from pathlib import Path"], {}
    for case, (before, generated) in cases.items():
        for tree in (False, True) if case in trees else (False,):
            name = f"tree-{case}" if tree else f"{case}.dat"
            member = f"{name}/value.dat" if tree else name
            outputs.append(FileSpec(local / name, kind="directory" if tree else "file", optional=True))
            if before is not None:
                (local / member).parent.mkdir(parents=True, exist_ok=True)
                (local / member).write_text(before)
            if generated is not None:
                if tree:
                    code.append(f"Path({name!r}).mkdir()")
                code.append(f"Path({member!r}).write_text({generated!r})")
            members[name] = (member, tree, before, generated)

    caches = []
    for name in ("modified-cache", "unchanged-cache"):
        caches.append(FileSpec(local / name, kind="directory"))
        (local / name).mkdir()
        for member in ("value", "obsolete"):
            (local / name / member).write_text("old")
    code.extend(("Path('modified-cache/value').write_text('new')",
                 "Path('modified-cache/obsolete').unlink()",
                 "Path('unchanged-cache/created').write_text('created')", "print('done')"))
    executor, spec, _, _ = _text_run(
        tmp_path, Observed(), declared_output_files=tuple(outputs),
        declared_cache_files=tuple(caches), output_files=policy, code="; ".join(code),
    )
    runner = _processed_run(executor, spec)
    assert runner.run().return_code == 0
    entries = {entry.local_path: entry for entry in ordinary_outputs(runner.record.files.outputs)}
    expected_downloads = [] if policy == FileSyncPolicy.NEVER else [(remote / "output.txt", local / "output.txt")]
    for name, (member, tree, before, generated) in members.items():
        source, dest = remote / member, local / member
        download = generated is not None and policy != FileSyncPolicy.NEVER and (
            policy == FileSyncPolicy.ALWAYS or before is None
            or policy == FileSyncPolicy.CHANGED and before != generated
        )
        expected = generated if download else before
        assert source.exists() == (generated is not None)
        assert dest.exists() == (expected is not None)
        if generated is not None:
            assert source.read_text() == generated
        if expected is not None:
            assert dest.read_text() == expected
        if download:
            expected_downloads.append((source, dest))
        available = generated is not None and (tree or download or before == generated)
        assert entries[str(local / name)].availability_state == ("available" if available else "skipped")
        if not tree:
            observations = [digest for paths, digest in queries if str(source) in paths]
            if policy == FileSyncPolicy.NEVER and before is None:
                assert not observations
            else:
                digest, = observations
                if before is not None and policy != FileSyncPolicy.ALWAYS:
                    assert digest[str(source)] == len(before)
                else:
                    assert not digest or str(source) not in digest
            assert (str(source) in hashed) == (
                policy != FileSyncPolicy.ALWAYS and before is not None and generated is not None
                and len(before) == len(generated)
            )
    cache_download = policy in (FileSyncPolicy.ALWAYS, FileSyncPolicy.CHANGED)
    if cache_download:
        expected_downloads.append((remote / "modified-cache/value", local / "modified-cache/value"))
    assert (local / "modified-cache/value").read_text() == ("new" if cache_download else "old")
    assert (local / "modified-cache/obsolete").read_text() == "old"
    assert (local / "unchanged-cache/value").read_text() == "old"
    created = "unchanged-cache/created"
    assert (remote / created).read_text() == "created"
    if policy != FileSyncPolicy.NEVER:
        expected_downloads.append((remote / created, local / created))
        assert (local / created).read_text() == "created"
    else:
        assert not (local / created).exists()
    cache_members = {entry.remote_path for entry in runner.record.files.outputs.caches}
    assert str(remote / created) in cache_members
    assert str(remote / "unchanged-cache/value") in cache_members
    assert str(remote / "modified-cache/obsolete") not in cache_members
    assert sorted(transfer_log.downloads) == sorted(expected_downloads)


@pytest.mark.parametrize("policy", (FileSyncPolicy.ALWAYS, FileSyncPolicy.CHANGED, FileSyncPolicy.MISSING))
def test_remote_executor_does_not_reuse_stale_output(tmp_path, policy):
    """A missing required server result fails but preserves local data."""
    transport = _OperationLoopbackTransport()
    workdir = tmp_path / "local" / "calculation"
    workdir.mkdir(parents=True)
    artifact = workdir / "artifact.dat"
    artifact.write_text("old local result")
    remote_artifact = tmp_path / "remote" / "calculation" / "artifact.dat"
    remote_artifact.parent.mkdir(parents=True)
    remote_artifact.write_text("stale remote result")
    executor, spec, _, _ = _text_run(
        tmp_path, transport, declared_output_files=(artifact,),
        output_files=policy, code="print('done')",
    )
    runner = _processed_run(executor, spec)
    with pytest.raises(FileNotFoundError, match="was not created"):
        runner.run()
    assert not remote_artifact.exists()
    assert artifact.read_text() == "old local result"
    entry = next(x for x in ordinary_outputs(runner.record.files.outputs) if x.local_path == str(artifact))
    assert entry.availability_state == "failed"


def test_remote_cache_creation_content_and_mtime_changes_in_one_run(tmp_path, transfer_log):
    """Five independent cache outcomes should need only one remote calculation."""
    transport = _OperationLoopbackTransport()
    workdir = tmp_path / "local" / "calculation"
    workdir.mkdir(parents=True)
    changed = workdir / "changed-cache.dat"
    created = workdir / "created-cache.dat"
    unchanged = workdir / "unchanged-cache.dat"
    touched = workdir / "mtime-cache.dat"
    replaced = workdir / "replaced-cache.dat"
    replaced.write_text("old")
    changed.write_text("old")
    unchanged.write_text("same")
    touched.write_text("same")
    executor, spec, _, remote_root = _text_run(
        tmp_path,
        transport,
        declared_cache_files=(changed, created, unchanged, touched, replaced),
        code="import os; from pathlib import Path; changed=Path('changed-cache.dat'); assert changed.read_text()=='old'; changed.write_text('new'); Path('created-cache.dat').write_text('generated'); assert Path('unchanged-cache.dat').read_text()=='same'; touched=Path('mtime-cache.dat'); assert touched.read_text()=='same'; info=touched.stat(); os.utime(touched, ns=(info.st_atime_ns, info.st_mtime_ns+1000000000)); old=Path('replaced-cache.dat'); info=old.stat(); new=Path('replacement.tmp'); new.write_text('new'); os.utime(new, ns=(info.st_atime_ns, info.st_mtime_ns)); new.replace(old); print('done')",
    )
    result = _processed_run(executor, spec).run()
    remote_directory = remote_root / "calculation"
    assert result.return_code == 0
    assert changed.read_text() == "new"
    assert created.read_text() == "generated"
    assert unchanged.read_text() == "same"
    assert touched.read_text() == "same"
    assert replaced.read_text() == "new"
    for path in (changed, unchanged, touched, replaced):
        remote_path = remote_directory / path.name
        assert sum((dst == remote_path for _, dst in transfer_log.uploads)) == 1
    assert all((dst != remote_directory / created.name for _, dst in transfer_log.uploads))
    for path in (changed, created, touched, replaced):
        remote_path = remote_directory / path.name
        assert sum(((src, dst) == (remote_path, path) for src, dst in transfer_log.downloads)) == 1
    assert all((src != remote_directory / unchanged.name for src, _ in transfer_log.downloads))


@pytest.mark.parametrize("direction", ("input", "output"))
def test_remote_cache_never_policy_skips_only_requested_direction(tmp_path, direction, transfer_log):
    transport = _OperationLoopbackTransport()
    cache = tmp_path / "local" / "calculation" / "cache.dat"
    cache.parent.mkdir(parents=True)
    cache.write_text("local")
    kwargs = {"input_files": "never"} if direction == "input" else {"output_files": "never"}
    executor, spec, _, remote_root = _text_run(
        tmp_path,
        transport,
        declared_cache_files=(cache,),
        code="from pathlib import Path; Path('cache.dat').write_text('remote'); print('done')",
        **kwargs,
    )
    if direction == "input":
        _expose_shared_input(remote_root, "input.txt", b"hello")
        _expose_shared_input(remote_root, "cache.dat", "local")
    remote_cache = remote_root / "calculation" / "cache.dat"
    result = _processed_run(executor, spec).run()
    assert result.return_code == 0
    if direction == "input":
        assert all((dst != remote_cache for _, dst in transfer_log.uploads))
        assert cache.read_text() == "remote"
        assert (remote_cache, cache) in transfer_log.downloads
    else:
        assert cache.read_text() == "local"
        assert all((src != remote_cache for src, _ in transfer_log.downloads))


def test_remote_sync_policy_rejects_unknown_value(tmp_path):
    with pytest.raises(ValueError, match="input_sync"):
        ExecutionSpec.from_declarations(("true",),**_launch(tmp_path, tmp_path / "remote", input_files="sometimes"))


@pytest.mark.parametrize(
    "root_mode, remote_root, expected",
    [
        ("default", None, (Path.home() / "calculations" / "Fe").as_posix()),
        ("remote-only", "/scratch/tester", "/scratch/tester/calculations/Fe"),
        ("both", "/scratch/tester/projects", "/scratch/tester/projects/project/Fe"),
    ],
)
def test_remote_directory_mapping(tmp_path, root_mode, remote_root, expected):
    endpoint = _executor()
    if root_mode == "both":
        local_root = tmp_path / "local"
        local = local_root / "project" / "Fe"
        launch = FileMapping(local_root=local_root, remote_root=remote_root)
    else:
        local = Path.home() / "calculations" / "Fe"
        launch = FileMapping() if remote_root is None else FileMapping(remote_root=remote_root)
    staging_directory, session = mapped_file_session(endpoint, ExecutionSpec.from_declarations(("true",),directory=local, mapping=launch))
    directory = staging_directory
    assert directory.remote == expected


def test_remote_directory_mapping_rejects_path_outside_local_root(tmp_path):
    local_root = tmp_path / "local"
    endpoint = _executor()
    with pytest.raises(ValueError, match="outside mapped root"):
        mapped_file_session(endpoint, ExecutionSpec.from_declarations(
            ("true",),
                directory=tmp_path / "elsewhere",
                mapping=FileMapping(local_root=local_root, remote_root="/scratch/tester"),
            ))


def test_remote_none_stream_files_are_live_only(tmp_path):
    workdir = tmp_path / "calculation"
    workdir.mkdir()
    executor = _executor()
    spec = ExecutionSpec.from_declarations(
        argv=(
            sys.executable,
            "-c",
            "import sys,time; time.sleep(.1); print('out',flush=True); print('err',file=sys.stderr,flush=True)",
        ),
        input_file=None,
        output_file=None,
        error_file=None,
        directory=str(workdir),
        **_launch(tmp_path, tmp_path / "remote"),
    )
    observed = []
    runner = configured_run(executor, spec, tracked=False)
    runner.add_output_listener(lambda text, kind: observed.append((kind, text)))
    outcome = runner.run()
    assert runner.state == RunState.FINISHED
    assert outcome.return_code == 0
    assert outcome.output_file is None
    assert outcome.error_file is None
    assert {kind: "".join(text for channel, text in observed if channel == kind)
            for kind in ("out", "err")} == {"out": "out\n", "err": "err\n"}
    assert list((tmp_path / "remote").rglob("stdout")) == []
    assert list((tmp_path / "remote").rglob("stderr")) == []


@pytest.mark.parametrize(
    "policy,source,destination,expected",
    [
        (FileSyncPolicy.NEVER, "new", None, False),
        (FileSyncPolicy.NEVER, "new", "old", False),
        (FileSyncPolicy.ALWAYS, "new", "new", True),
        (FileSyncPolicy.ALWAYS, None, "old", False),
        (FileSyncPolicy.MISSING, "new", None, True),
        (FileSyncPolicy.MISSING, "new", "old", False),
        (FileSyncPolicy.CHANGED, "new", None, True),
        (FileSyncPolicy.CHANGED, "new", "old", True),
        (FileSyncPolicy.CHANGED, "new", "new", False),
        (FileSyncPolicy.CHANGED, None, None, False),
        (FileSyncPolicy.CHANGED, None, "old", False),
    ],
)
def test_file_sync_transfer_decision_is_direction_independent(policy, source, destination, expected):
    assert policy.should_transfer(source is not None, destination is not None,
                                  same_content=source is not None and source == destination) is expected


def test_remote_argv_reuses_staged_path_identity(tmp_path):
    """Relative and Path-valued arguments use the selected concrete inputs."""
    from kkrunner.files import FileEntry, FileManifest

    work = tmp_path / "work"
    source = work / "input.dat"
    arguments = ("program", "input.dat", source, "--verbose", "./missing.dat")
    spec = ExecutionSpec.from_declarations(arguments,directory=work)
    entry = FileEntry(source, "/remote/work/input.dat")
    request = project_request(spec, 
        WorkingDirectory(work, "/remote/work"),
        FileManifest(input_declarations=(entry,)), selected={entry.remote_path: entry},
    )
    assert request["argv"] == [
        "program",
        "/remote/work/input.dat",
        "/remote/work/input.dat",
        "--verbose",
        "./missing.dat",
    ]
    assert request["protected_declarations"] == [["/remote/work/input.dat", "file"]]


@pytest.mark.parametrize("preflight", (False, True))
def test_remote_preparation_failure_has_one_classification(tmp_path, preflight):
    """Direct submission and persisted preflight must report the same failure."""
    directory = tmp_path / "local"
    directory.mkdir()
    spec = ExecutionSpec.from_declarations(
        argv=("ignored",),
        directory=str(directory),
        input_file=str(directory / "missing.inp"),
        output_file=None,
        mapping=FileMapping(local_root=str(tmp_path), remote_root=str(tmp_path / "remote")),
        input_sync="always",
    )
    client = _executor()
    runner = configured_run(client, spec, tracked=False)
    if preflight:
        staging_directory, session = mapped_file_session(client, spec)
        with pytest.raises(SubmissionNotStarted, match="Local input file"):
            file_session_module.prepare_submission(session.record, spec=spec)
        # File preparation alone does not submit or mutate Run state.
        assert runner.state == RunState.NEW
        assert runner.record.failure_phase is None

    with pytest.raises(SubmissionNotStarted, match="Local input file"):
        runner.submit()
    assert runner.record.file_failure_phase == FailurePhase.PREPROCESSING
    assert "Local input file" in runner.record.file_message
    assert runner.backend_id is None
    assert runner.state == RunState.NEW
    assert runner.file_state == RunFileState.FAILED
    assert isinstance(runner.exception, SubmissionNotStarted)
    assert "Local input file" in str(runner.exception)


@pytest.mark.parametrize("method", ("run", "submit"))
def test_remote_submit_failure_is_not_misclassified_as_failed_preparation(tmp_path, monkeypatch, method):
    directory = tmp_path / "local"
    directory.mkdir()
    spec = ExecutionSpec.from_declarations(
        argv=("ignored",),
        directory=str(directory),
        input_file=None,
        output_file=None,
        mapping=FileMapping(local_root=str(tmp_path), remote_root=str(tmp_path / "remote")),
    )
    target = _OperationLoopbackTransport()
    executor = execution_configuration(SupervisedBackend, target=target)
    runner = configured_run(executor, spec, tracked=False)
    failure = OSError("backend submission uncertain")
    calls = []

    def fail_after_preparation(operation, request):
        assert runner.state == RunState.SUBMITTING
        assert runner.file_state == RunFileState.WAITING
        calls.append(operation.method)
        raise failure

    original_call = type(target).call

    def call(target, operation, *args, **kwargs):
        if operation.method == "submit":
            return fail_after_preparation(operation, args[0])
        return original_call(target, operation, *args, **kwargs)

    async def open_call(target, operation, request, *args, **kwargs):
        assert operation.method == "stream"
        fail_after_preparation(operation, request)

    monkeypatch.setattr(type(target), "call", call)
    monkeypatch.setattr(type(target), "open_call", open_call)
    with pytest.raises(OSError, match="backend submission uncertain") as caught:
        getattr(runner, method)()
    assert caught.value is runner.exception is failure
    assert calls == ["stream" if method == "run" else "submit"]
    assert runner.record.failure_phase is None
    assert runner.record.file_failure_phase is None
    assert runner.backend_id is None
    # Keep an uncertain acceptance recoverable without a native identity.
    assert runner.state == RunState.SUBMITTING
    assert runner.file_state == RunFileState.WAITING
    assert "backend submission uncertain" in runner.record.message


@pytest.mark.parametrize("policy", (FileSyncPolicy.ALWAYS, FileSyncPolicy.MISSING, FileSyncPolicy.CHANGED))
def test_input_staging_hashes_local_files_only_when_comparison_is_needed(tmp_path, monkeypatch, policy, transfer_log):
    from kkrunner.files import queries, versions
    from kkrunner.files.versions import file_digest

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    names = ("input", "part-1.dat", "part-2.dat")
    for name in names:
        (local / name).write_text("new " + name)
    (remote / names[0]).write_text("old " + names[0])
    (remote / names[1]).write_text("older " + names[1])

    class Target(_OperationLoopbackTransport):
        def __init__(self):
            super().__init__()
            self.queries = []

        def call(self, operation, *args, **kwargs):
            if operation.resolve() is not _query_files:
                return super().call(operation, *args, **kwargs)
            sources = args[0]
            digest = kwargs.get("digest", False)
            self.queries.append((tuple(sources), digest, tuple(path.name for _, path in transfer_log.uploads)))
            return super().call(operation, *args, **kwargs)

    target = Target()
    client = _executor(target)
    spec = ExecutionSpec.from_declarations(
        argv=("unused",),
        directory=local,
        input_file="input",
        input_files=("part-*.dat",),
        **_launch(local, remote, input_files=policy),
    )

    local_hashes = []
    observe_contents = versions.observe_file_contents

    def observe_hash(path, *args, **kwargs):
        local_hashes.append(Path(path).name)
        return observe_contents(path, *args, **kwargs)

    remote_hashes = []

    def observe_remote_hash(path, **kwargs):
        remote_hashes.append(Path(path).name)
        return file_digest(path, **kwargs)

    monkeypatch.setattr(versions, "observe_file_contents", observe_hash)
    monkeypatch.setattr(file_session_module, "observe_file_contents", observe_hash)
    monkeypatch.setattr(queries, "file_digest", observe_remote_hash)
    staging_directory, session = mapped_file_session(client, spec)
    _, staged_files = file_session_module.prepare_submission(session.record, spec=spec)
    expected_uploads = set(names[2:] if policy == FileSyncPolicy.MISSING else names)
    assert set(local_hashes) == ({names[0]} if policy == FileSyncPolicy.CHANGED else set())
    assert len(local_hashes) == len(set(local_hashes))
    assert {path.name for _, path in transfer_log.uploads} == expected_uploads
    assert remote_hashes == {
        FileSyncPolicy.ALWAYS: [],
        FileSyncPolicy.MISSING: list(names[:2]),
        FileSyncPolicy.CHANGED: [names[0]],
    }[policy]
    hashed = [(sources, uploads) for sources, digest, uploads in target.queries if digest]
    if policy == FileSyncPolicy.ALWAYS:
        assert not target.queries
    else:
        assert len(hashed) == 1
        sources, uploads = hashed[0]
        assert set(map(Path, sources)) == {remote / name for name in names}
        assert uploads == ()
    for name in names:
        version = input_version(staged_files, local / name)
        expected = "new " if name in expected_uploads else ("older " if name == names[1] else "old ")
        assert (remote / name).read_text() == expected + name
        assert version.digest == file_digest(remote / name)


@pytest.mark.parametrize("change", ("disappear", "equal-size"))
def test_input_size_mismatch_is_not_rechecked_after_remote_query(tmp_path, monkeypatch, change, transfer_log):
    from kkrunner.files import versions
    from kkrunner.files.versions import file_digest

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    source, target = local / "input.dat", remote / "input.dat"
    source.write_text("different size")
    target.write_text("same")
    hashes = []
    observations = []

    class Target(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            if operation.resolve() is not _query_files:
                return super().call(operation, *args, **kwargs)
            sources = args[0]
            digest = kwargs.get("digest", False)
            result = super().call(operation, *args, **kwargs)
            if str(target) in sources:
                observations.append(digest)
                if len(observations) == 1:
                    if change == "disappear":
                        source.unlink()
                    else:
                        source.write_text("same")
            return result

    observe_contents = versions.observe_file_contents

    def observe_hash(path, *args, **kwargs):
        hashes.append(Path(path))
        return observe_contents(path, *args, **kwargs)

    monkeypatch.setattr(versions, "observe_file_contents", observe_hash)
    monkeypatch.setattr(file_session_module, "observe_file_contents", observe_hash)
    spec = ExecutionSpec.from_declarations(
        ("unused",),
        directory=local,
        input_files=("input.dat",),
        **_launch(local, remote, input_files=FileSyncPolicy.CHANGED),
    )
    staging_directory, session = mapped_file_session(_executor(Target()), spec)
    if change == "disappear":
        with pytest.raises(SubmissionNotStarted):
            file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    else:
        _, staged_files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
        assert input_version(staged_files, source).digest == file_digest(target)
    assert target.read_text() == "same"
    assert hashes == []
    assert observations == [{str(target): len("different size")}]
    assert transfer_log.uploads == [(source, target)]


@pytest.mark.parametrize("policy, scenario", [
    (FileSyncPolicy.ALWAYS, "unchanged"),
    (FileSyncPolicy.ALWAYS, "rewrite"),
    *((policy, scenario)
      for policy in (FileSyncPolicy.CHANGED, FileSyncPolicy.MISSING, FileSyncPolicy.NEVER)
      for scenario in ("unchanged", "rewrite", "different_size")),
])
def test_output_collection_reuses_verified_content_identity(tmp_path, monkeypatch, policy, scenario):
    from kkrunner.execution import ExecutionStatus
    from kkrunner.files import availability, versions

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    names = ("exact.dat", "part-1.dat", "part-2.dat")

    class Target(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            if policy == FileSyncPolicy.ALWAYS and operation.resolve() is _query_files:
                assert not kwargs.get("digest", False), "ALWAYS does not compare output digests"
            return super().call(operation, *args, **kwargs)

    spec = ExecutionSpec.from_declarations(
        ("unused",),
            directory=local, output_files=("exact.dat", "part-*.dat"),
            **_launch(local, remote, output_files=policy),
        )
    directory, session = mapped_file_session(_executor(Target()), spec)
    _, staged = file_session_module.prepare_submission(
        session.record, spec=spec, sync=False,
    )
    session = attached_file_fixture(session.target, staged)
    retained = policy != FileSyncPolicy.ALWAYS and scenario != "different_size"
    for name in names:
        (local / name).write_text(name if retained else "old")
        (remote / name).write_text(name if retained else "new " + name)
    digest = versions.file_digest
    observe_contents = versions.observe_file_contents
    hashes = []

    def observe_hash(path, *args, **kwargs):
        if scenario == "different_size":
            assert Path(path).read_text() == "new " + Path(path).name
        hashes.append(Path(path).name)
        return observe_contents(path, *args, **kwargs)

    capture = availability.snapshot_result_files

    def snapshot(files, **kwargs):
        if scenario == "rewrite":
            (local / "exact.dat").write_text("another producer")
        return capture(files, **kwargs)

    monkeypatch.setattr(versions, "observe_file_contents", observe_hash)
    monkeypatch.setattr(file_session_module, "observe_file_contents", observe_hash)
    monkeypatch.setattr(availability, "snapshot_result_files", snapshot)
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    expected_hashes = list(names) if retained else []
    if scenario == "rewrite":
        with pytest.raises(OSError, match="File identity changed before capture"):
            discover_and_collect(session, status)
        assert session.files.outputs.captured_at is None
        assert sorted(hashes) == sorted(expected_hashes + ["exact.dat"])
        return

    files = discover_and_collect(session, status)
    assert sorted(hashes) == sorted(expected_hashes)
    captured = files.outputs.versions_by_path()
    if scenario == "different_size" and policy != FileSyncPolicy.CHANGED:
        assert not captured
        assert all((local / name).read_text() == "old" for name in names)
    else:
        assert {Path(path).name for path in captured} == set(names)
        for path, version in captured.items():
            path = Path(path)
            assert path.read_text() == (remote / path.name).read_text()
            assert version.digest == digest(path)
            assert version.is_current(path)


def test_run_uses_resolved_mapping_through_finalization(tmp_path):
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()

    class Target(_OperationLoopbackTransport):
        def home_directory(self):
            assert not home_queries, "The run already has a resolved mapping"
            home_queries.append(True)
            return str(remote)

    home_queries = []
    client = _executor(Target())
    spec = ExecutionSpec.from_declarations(
        argv=("unused",),
        directory=local,
        output_files=("result-*.dat",),
        cache_files=("cache-*.dat",),
        mapping=FileMapping(local_root=local),
        output_sync="always",
    )
    staging_directory, session = mapped_file_session(client, spec)
    directory, manifest = staging_directory, session.files
    assert directory.target == str(remote)
    assert manifest.mapping.remote_root == str(remote)
    _, staged_files = file_session_module.prepare_submission(session.record, spec=spec)
    session = attached_file_fixture(session.target, staged_files)
    (remote / "result-one.dat").write_text("result")
    (remote / "cache-one.dat").write_text("cache")
    files = discover_and_collect(session, ExecutionStatus(RunState.FINISHED, return_code=0))
    assert (local / "result-one.dat").read_text() == "result"
    assert (local / "cache-one.dat").read_text() == "cache"
    assert {Path(_path).name for _path, version in files.outputs.versions_by_path().items()} == {"result-one.dat"}
    assert any(cache.local_path == str(local / "cache-one.dat")
               and cache.availability_state == "available" for cache in files.outputs.caches)


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("policy", tuple(FileSyncPolicy))
def test_remote_staging_does_not_fsync_local_sources(tmp_path, monkeypatch, sync, policy, transfer_log):
    from kkrunner.support import durability

    client, spec, workdir, remote_root = _text_run(
        tmp_path, _OperationLoopbackTransport(), declared_input_files=("extra.dat",),
        input_files=policy,
    )
    extra = workdir / "extra.dat"
    extra.write_text("extra")
    primary = workdir / "input.txt"
    if policy != FileSyncPolicy.ALWAYS:
        _expose_shared_input(remote_root, primary.name, b"hello")
    if policy == FileSyncPolicy.NEVER:
        _expose_shared_input(remote_root, extra.name, b"remote extra")

    def unexpected_sync(path):
        pytest.fail(f"Remote staging must not fsync the local source: {path}")

    monkeypatch.setattr(durability, "sync_file_data", unexpected_sync)
    monkeypatch.setattr(durability, "fsync_directory", unexpected_sync)
    staging_directory, session = mapped_file_session(client, spec)
    try:
        file_session_module.prepare_submission(session.record, spec=spec, sync=sync)
        sources = {
            FileSyncPolicy.ALWAYS: [primary, extra],
            FileSyncPolicy.MISSING: [extra],
            FileSyncPolicy.CHANGED: [extra],
            FileSyncPolicy.NEVER: [],
        }[policy]
        assert [source for source, _ in transfer_log.uploads] == sources
        expected = "remote extra" if policy == FileSyncPolicy.NEVER else "extra"
        assert (remote_root / "calculation" / "extra.dat").read_text() == expected
        assert (remote_root / "calculation" / "input.txt").read_bytes() == b"hello"
    finally:
        spec.flush_handles[0].close()


def test_directory_input_members_are_captured_as_regular_files(tmp_path):
    from kkrunner import FileSpec
    from kkrunner.files.queries import file_digest, discover_members

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    for name in ("first", "second"):
        (remote / name / "empty").mkdir(parents=True)
        (remote / name / "data").write_text(name)
    calls = []

    class Target(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            if operation.resolve() is discover_members:
                calls.append(tuple(args[0]))
            return super().call(operation, *args, **kwargs)

    spec = ExecutionSpec.from_declarations(
        ("unused",),
        directory=local,
        input_files=tuple(FileSpec(name, kind="directory") for name in ("first", "second")),
        **_launch(local, remote, input_files=FileSyncPolicy.NEVER),
    )
    staging_directory, session = mapped_file_session(_executor(Target()), spec)
    _, staged_files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    assert calls == [((str(remote / "first"), "tree"), (str(remote / "second"), "tree"))]
    assert {Path(_entry.local_path): _entry.version.digest for _entry in staged_files.inputs if _entry.version is not None} == {
        local / name / "data": file_digest(remote / name / "data")
        for name in ("first", "second")
    }
    assert {Path(entry.local_path) for entry in staged_files.inputs if entry.kind == "directory"} == {
        local / name / suffix for name in ("first", "second") for suffix in ("", "empty")
    }

@pytest.mark.parametrize("policy", [FileSyncPolicy.CHANGED, FileSyncPolicy.NEVER])
def test_initial_cache_directory_baselines_are_captured_in_one_operation(tmp_path, policy):
    from kkrunner import FileSpec
    from kkrunner.files.queries import discover_members, query_files
    from kkrunner.files.fingerprints import file_fingerprint

    calls, queries = [], []
    class Target(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            if operation.resolve() is discover_members:
                if "digest" in kwargs:
                    # The baseline describes the target after staging, not
                    # just the members selected by the earlier discovery.
                    (remote / "first" / "late").write_text("already present")
                    queries.append((tuple(args[0]), kwargs["digest"]))
                else:
                    calls.append(tuple(args[0]))
            return super().call(operation, *args, **kwargs)

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    for name in ("first", "second"):
        (remote / name).mkdir(parents=True)
        (remote / name / "data").write_text(name)
    spec = ExecutionSpec.from_declarations(
        ("unused",),
        directory=local,
        cache_files=tuple(FileSpec(name, kind="directory") for name in ("first", "missing", "second")),
        **_launch(local, remote, input_files=FileSyncPolicy.NEVER, output_files=policy),
    )
    staging_directory, session = mapped_file_session(_executor(Target()), spec)
    _, staged_files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    assert not input_versions(staged_files)
    assert len(calls) == 1
    if policy == FileSyncPolicy.NEVER:
        assert not queries
        return
    assert len(queries) == 1 and queries[0][1] == {}
    before = dict(staged_files.outputs.cache_baselines)
    assert before == {
        **{str(remote / name): file_fingerprint(remote / name) for name in ("first", "second")},
        **{str(remote / name / "data"): file_fingerprint(remote / name / "data")
           for name in ("first", "second")},
        str(remote / "first" / "late"): file_fingerprint(remote / "first" / "late"),
    }

@pytest.mark.parametrize("policy", (FileSyncPolicy.CHANGED, FileSyncPolicy.NEVER))
def test_staged_input_and_cache_directories_share_one_discovery(tmp_path, policy):
    from kkrunner import FileSpec
    from kkrunner.files.queries import discover_members, file_digest, query_files
    from kkrunner.files.fingerprints import file_fingerprint

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    names = ("tree", "input-only", "cache-only")
    for name in names:
        (remote / name).mkdir(parents=True)
        (remote / name / "data").write_text(name)
    calls, queries = [], []

    class Target(LoopbackFileTransfer):
        def call(self, operation, *args, **kwargs):
            if operation.resolve() is discover_members and "digest" not in kwargs:
                calls.append(tuple(args[0]))
            elif operation.resolve() in (discover_members, query_files):
                queries.append((tuple(args[0]), kwargs))
            return super().call(operation, *args, **kwargs)

    spec = ExecutionSpec.from_declarations(
        ("unused",),
        directory=local,
        input_files=tuple(FileSpec(name, kind="directory") for name in names[:2]),
        cache_files=(FileSpec(names[2], kind="directory"),),
        **_launch(local, remote, input_files=FileSyncPolicy.NEVER, output_files=policy),
    )
    staging_directory, session = mapped_file_session(_executor(Target()), spec)
    _, staged_files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    assert calls == [tuple((str(remote / name), "tree") for name in names)]
    assert len(queries) == 1
    sources, options = queries[0]
    input_members = {str(remote / name / "data") for name in names[:2]}
    if policy == FileSyncPolicy.CHANGED:
        assert set(sources) == {(str(remote / "cache-only"), "tree"),
                                *((path, "file") for path in input_members)}
        assert options["digest"] == dict.fromkeys(input_members)
    else:
        assert set(sources) == input_members
        assert options["digest"] is True
    assert {Path(_entry.local_path): _entry.version.digest for _entry in staged_files.inputs if _entry.version is not None} == {
        local / name / "data": file_digest(remote / name / "data") for name in names[:2]
    }
    assert dict(staged_files.outputs.cache_baselines) == (
        {str(remote / "cache-only"): file_fingerprint(remote / "cache-only"),
         str(remote / "cache-only" / "data"): file_fingerprint(remote / "cache-only" / "data")}
        if policy == FileSyncPolicy.CHANGED else {}
    )


def test_cache_tree_baselines_follow_path_components_and_overlap(tmp_path):
    from kkrunner import FileSpec
    from kkrunner.files.fingerprints import file_fingerprint

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    for name in ("tree", "tree/nested", "tree-other"):
        (remote / name).mkdir(parents=True, exist_ok=True)
        (remote / name / "data").write_text(name)
    spec = ExecutionSpec.from_declarations(
        ("unused",),
            directory=local,
            input_files=("tree/data", FileSpec("tree-other", kind="directory")),
            cache_files=(FileSpec("tree", kind="directory"), FileSpec("tree/nested", kind="directory")),
            **_launch(local, remote, input_files=FileSyncPolicy.NEVER),
        )
    directory, session = mapped_file_session(_executor(_OperationLoopbackTransport()), spec)
    _, captured = file_session_module.prepare_submission(
        session.record, spec=spec, sync=False,
    )
    assert dict(captured.outputs.cache_baselines) == {
        **{str(remote / name): file_fingerprint(remote / name) for name in ("tree", "tree/nested")},
        **{str(remote / name / "data"): file_fingerprint(remote / name / "data")
           for name in ("tree", "tree/nested")},
    }
    assert {entry.remote_path for entry in captured.inputs if entry.kind == "file"} == {
        str(remote / name / "data") for name in ("tree", "tree-other")
    }


def test_staged_input_digest_does_not_turn_input_into_cache(tmp_path):
    from kkrunner.files.queries import file_digest, query_files
    from kkrunner.files.fingerprints import file_fingerprint

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    for name in ("input[1].dat", "input1.dat", "cache-one.dat", "unrelated.dat"):
        (remote / name).write_text(name)
    calls = []

    class Target(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            if operation.resolve() is query_files:
                calls.append((args, kwargs))
            return super().call(operation, *args, **kwargs)

    spec = ExecutionSpec.from_declarations(
        ("unused",),
        directory=local,
        input_file="input[1].dat",
        cache_files=("cache-*.dat",),
        **_launch(local, remote, input_files=FileSyncPolicy.NEVER),
    )
    staging_directory, session = mapped_file_session(_executor(Target()), spec)
    _, staged_files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    assert len(calls) == 1
    assert calls[0][1]["digest"] == {str(remote / "input[1].dat"): None}
    assert input_version(staged_files, local / "input[1].dat").digest == file_digest(remote / "input[1].dat")
    assert dict(staged_files.outputs.cache_baselines) == {
        str(remote / "cache-one.dat"): file_fingerprint(remote / "cache-one.dat"),
    }


@pytest.mark.parametrize("initial", [None, "different length"])
def test_missing_output_policy_preserves_copy_appearing_during_observation(tmp_path, initial, transfer_log):
    copy = "local!"
    workdir = tmp_path / "local" / "calculation"
    artifact = workdir / "result.dat"
    remote_artifact = tmp_path / "remote" / "calculation" / artifact.name
    observed = []
    if initial is not None:
        workdir.mkdir(parents=True)
        artifact.write_text(initial)

    class Observed(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            if operation.resolve() is not _query_files:
                return super().call(operation, *args, **kwargs)
            sources = args[0]
            digest = kwargs.get("digest", False)
            result = super().call(operation, *args, **kwargs)
            if str(remote_artifact) in sources:
                observed.append(digest)
                if len(observed) == 1:
                    artifact.write_text(copy)
            return result

    transport = Observed()
    executor, spec, _, _ = _text_run(
        tmp_path, transport, declared_output_files=(artifact,),
        output_files=FileSyncPolicy.MISSING,
        code="from pathlib import Path; Path('result.dat').write_text('remote')",
    )
    runner = _processed_run(executor, spec)
    if initial is None:
        with pytest.raises(FileExistsError):
            runner.run()
    else:
        assert runner.run().return_code == 0
    assert observed == [False if initial is None else {str(remote_artifact): len(initial)}]
    assert artifact.read_text() == copy
    assert any(destination == artifact for _, destination in transfer_log.downloads) == (initial is None)
    entry = next(entry for entry in ordinary_outputs(runner.record.files.outputs) if entry.local_path == str(artifact))
    assert entry.availability_state == ("failed" if initial is None else "skipped")
    assert entry.version is None


@pytest.mark.parametrize("role", ("input", "output"))
@pytest.mark.parametrize("kind", ("file", "symlink", "dangling"))
def test_directory_transfer_rejects_non_directory_local_path(tmp_path, role, kind):
    from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping
    from kkrunner.execution import ExecutionStatus

    local = tmp_path / "local"
    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / "data").write_text("remote")
    if kind == "file":
        local.write_text("local")
    else:
        destination = tmp_path / "other"
        if kind == "symlink":
            destination.mkdir()
            (destination / "data").write_text("local")
        local.symlink_to(destination, target_is_directory=True)

    mapping = FileMapping(tmp_path, tmp_path)
    entry = FileEntry(local, remote, kind="tree")
    files = FileManifest(input_declarations=(entry,) if role == "input" else (),
                         outputs=OutputFiles(declarations=(entry,) if role == "output" else ()), mapping=mapping,
                         input_sync="always", output_sync="always")
    session = file_fixture(LoopbackFileTransfer(), files)
    with pytest.raises(ValueError, match="directory"):
        if role == "input":
            from kkrunner.files.availability import materialize_inputs
            materialize_inputs(files, remote_target=session.target, separate=True)
        else:
            discover_and_collect(session, ExecutionStatus(RunState.FINISHED, return_code=0))
    assert (remote / "data").read_text() == "remote"
    if kind == "file":
        assert local.read_text() == "local"
    else:
        assert local.is_symlink()
        if kind == "symlink":
            assert (destination / "data").read_text() == "local"


@pytest.mark.parametrize("policy", (FileSyncPolicy.CHANGED, FileSyncPolicy.MISSING))
def test_prepare_inputs_resolves_overlapping_input_and_cache_declarations_once(tmp_path, policy, transfer_log):
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    names = ("part-a.dat", "part-b.dat", "cache.dat")
    for name in names:
        (local / name).write_text("new " + name)
        (remote / name).write_text("old " + name)

    class Target(_OperationLoopbackTransport):
        def __init__(self):
            super().__init__()
            self.queries = []

        def call(self, operation, *args, **kwargs):
            if operation.resolve() is not _query_files:
                return super().call(operation, *args, **kwargs)
            sources = args[0]
            root = kwargs.get("root")
            digest = kwargs.get("digest", False)
            self.queries.append((tuple(sources), root, digest, len(transfer_log.uploads)))
            return super().call(operation, *args, **kwargs)

    target = Target()
    spec = ExecutionSpec.from_declarations(
        ("unused",),
        directory=local,
        input_files=("part-a.dat", "part-*.dat"),
        cache_files=("part-a*.dat", "cache.dat"),
        **_launch(local, remote, input_files=policy),
    )
    staging_directory, session = mapped_file_session(_executor(target), spec)
    request, staged_files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    expected_uploads = names if policy == FileSyncPolicy.CHANGED else ()
    assert sorted(destination.name for _, destination in transfer_log.uploads) == sorted(expected_uploads)
    assert {path for path, kind in request["protected_declarations"] if kind == "file"} == {str(remote / name) for name in names}
    assert {Path(_entry.local_path).name for _entry in staged_files.inputs if _entry.version is not None} == set(names[:2])
    comparisons = [item for item in target.queries if item[1] is None]
    assert len(comparisons) == 1
    assert set(comparisons[0][0]) == {str(remote / name) for name in names}
    expected_digests = (
        {str(remote / name): len("new " + name) for name in names}
        if policy == FileSyncPolicy.CHANGED else
        dict.fromkeys(str(remote / name) for name in names[:2])
    )
    assert comparisons[0][2] == expected_digests
    prefix = "new " if policy == FileSyncPolicy.CHANGED else "old "
    assert all((remote / name).read_text() == prefix + name for name in names)


@pytest.mark.parametrize("later_child", ("absent", "retained", "changed"))
def test_overlapping_input_directory_and_explicit_file_have_one_version(tmp_path, later_child, transfer_log):
    from kkrunner import FileSpec
    from kkrunner.files.queries import file_digest

    local, remote = tmp_path / "local", tmp_path / "remote"
    for root in (local, remote):
        (root / "tree").mkdir(parents=True)
        (root / "tree" / "child.dat").write_text("same")
    if later_child == "changed":
        (local / "tree" / "child.dat").write_text("changed")
    inputs = (FileSpec("tree", kind="directory"),)
    if later_child != "absent":
        inputs += ("tree/child.dat",)
    target = _OperationLoopbackTransport()
    spec = ExecutionSpec.from_declarations(
        ("unused",),
        directory=local,
        input_files=inputs,
        **_launch(local, remote, input_files=FileSyncPolicy.CHANGED),
    )
    staging_directory, session = mapped_file_session(_executor(target), spec)
    _, staged_files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    assert len(input_versions(staged_files)) == 1
    assert (remote / "tree/child.dat").read_text() == ("changed" if later_child == "changed" else "same")
    assert input_version(staged_files, local / "tree" / "child.dat").digest == file_digest(
        remote / "tree" / "child.dat"
    )
    assert transfer_log.uploads == ([(local / "tree" / "child.dat", remote / "tree" / "child.dat")]
                              if later_child == "changed" else [])


def test_retained_cache_and_input_trees_use_regular_file_identities(tmp_path):
    from kkrunner import FileSpec
    from kkrunner.files.queries import file_digest
    from kkrunner.files.fingerprints import file_fingerprint

    local, remote = tmp_path / "local", tmp_path / "remote"
    names = ("input-one", "input-two", "cache-only")
    for root in (local, remote):
        for name in names:
            tree = root / name
            tree.mkdir(parents=True)
            (tree / "data").write_text(name)
    inputs = tuple(FileSpec(name, kind="directory") for name in names[:2])
    caches = (FileSpec(names[2], kind="directory"),)
    spec = ExecutionSpec.from_declarations(
        ("unused",),
        directory=local,
        input_files=inputs,
        cache_files=caches,
        **_launch(local, remote, input_files=FileSyncPolicy.CHANGED,
                        output_files=FileSyncPolicy.CHANGED),
    )
    staging_directory, session = mapped_file_session(_executor(), spec)
    _, staged_files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    assert {Path(_entry.local_path): _entry.version.digest for _entry in staged_files.inputs if _entry.version is not None} == {
        local / name / "data": file_digest(remote / name / "data") for name in names[:2]
    }
    assert dict(staged_files.outputs.cache_baselines) == {
        str(remote / names[2]): file_fingerprint(remote / names[2]),
        str(remote / names[2] / "data"): file_fingerprint(remote / names[2] / "data"),
    }


def test_disjoint_directory_does_not_split_regular_input_queries(tmp_path):
    from kkrunner import FileSpec

    local, remote = tmp_path / "local", tmp_path / "remote"
    for root, content in ((local, "new"), (remote, "old")):
        (root / "tree").mkdir(parents=True)
        for name in ("before.dat", "after.dat", "tree/child"):
            (root / name).write_text(content)
    queries = []

    class Target(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            if operation.resolve() is not _query_files:
                return super().call(operation, *args, **kwargs)
            sources = args[0]
            digest = kwargs.get("digest", False)
            sources = tuple(sources)
            if digest:
                queries.append(sources)
            return super().call(operation, *args, **kwargs)

    spec = ExecutionSpec.from_declarations(
        ("unused",),
        directory=local,
        input_files=("before.dat", FileSpec("tree", kind="directory"), "after.dat"),
        **_launch(local, remote),
    )
    staging_directory, session = mapped_file_session(_executor(Target()), spec)
    request, _ = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    expected = tuple(str(remote / name) for name in ("before.dat", "tree/child", "after.dat"))
    assert queries == [expected]
    assert request["protected_declarations"] == [
        [str(remote / name), "tree" if name == "tree" else "file"]
        for name in ("before.dat", "tree", "tree/child", "after.dat")
    ]
    assert all((remote / name).read_text() == "new"
               for name in ("before.dat", "after.dat", "tree/child"))


@pytest.mark.parametrize("overlap", [False, True])
def test_uploaded_directory_and_explicit_members_reuse_transfer_receipts(tmp_path, overlap):
    from kkrunner import FileSpec
    from kkrunner.files.versions import file_digest

    local, remote = tmp_path / "local", tmp_path / "remote"
    (local / "tree").mkdir(parents=True)
    (local / "tree" / "child.dat").write_text("new child")
    inputs = (FileSpec("tree", kind="directory"),)
    names = ["tree/child.dat"]
    if overlap:
        (remote / "tree").mkdir(parents=True)
        (local / "outside.dat").write_text("new outside")
        inputs = ("tree/child.dat", "outside.dat", *inputs)
        names.append("outside.dat")

    class Target(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            if operation.resolve() is _query_files:
                assert not kwargs.get("digest", False), "A published member already has its content digest"
            return super().call(operation, *args, **kwargs)

    spec = ExecutionSpec.from_declarations(
        ("unused",),
            directory=local, input_files=inputs,
            **_launch(local, remote, input_files=FileSyncPolicy.ALWAYS),
        )
    directory, session = mapped_file_session(_executor(Target()), spec)
    _, staged = file_session_module.prepare_submission(
        session.record, spec=spec, sync=False,
    )
    for name in names:
        assert input_version(staged, local / name).digest == file_digest(remote / name)
        assert (local / name).read_bytes() == (remote / name).read_bytes()
    assert input_version(staged, local / "tree") is None


@pytest.mark.parametrize("inside", [False, True])
@pytest.mark.parametrize("tree", [False, True])
def test_mapped_result_download_respects_source_root(tmp_path, inside, tree):
    from kkrunner.execution import ExecutionStatus
    from kkrunner.files import FileEntry, FileManifest, FileMapping

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    actual_root = remote if inside else tmp_path
    if tree:
        parent = actual_root / "actual"
        (parent / "tree").mkdir(parents=True)
        source = parent / "tree/data"
        alias = remote / "alias"
        alias.symlink_to(parent, target_is_directory=True)
        destination, mapped = local / "tree", alias / "tree"
    else:
        source = actual_root / "actual.dat"
        mapped = remote / "result.dat"
        mapped.symlink_to(source)
        destination = local / mapped.name
    source.write_bytes(b"payload")
    files = FileManifest(
        outputs=OutputFiles(declarations=(FileEntry(destination, mapped, kind="tree" if tree else "file"),)),
        mapping=FileMapping(local, remote), output_sync="always")
    session = file_fixture(_OperationLoopbackTransport(), files)
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    if inside:
        result = discover_and_collect(session, status, sync=False)
        assert (destination / "data" if tree else destination).read_bytes() == b"payload"
        assert ordinary_outputs(result.outputs)[0].availability_state == "available"
    else:
        with pytest.raises(ValueError):
            discover_and_collect(session, status, sync=False)
        assert not destination.exists()
        if tree:
            assert not ordinary_outputs(session.files.outputs)
            failed, = session.files.outputs.failed_declarations
        else:
            failed, = ordinary_outputs(session.files.outputs)
        assert failed.local_path == str(destination) and failed.availability_state == "failed"
    assert source.read_bytes() == b"payload"


@pytest.mark.parametrize("policy", ("always", "missing", "changed", "never"))
@pytest.mark.parametrize("baseline_exists", (False, True))
@pytest.mark.parametrize("changed", [False, True])
def test_cache_directory_uses_member_baseline(tmp_path, monkeypatch, policy, baseline_exists, changed):
    from kkrunner.client import file_session
    from kkrunner.execution import ExecutionStatus
    from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping
    from kkrunner.files.fingerprints import file_fingerprint

    local, remote = tmp_path / "local", tmp_path / "remote"
    remote.mkdir()
    (remote / "data").write_bytes(b"cache")
    mapping = FileMapping(tmp_path, tmp_path)
    caches = (FileEntry(local, remote, kind="tree"),)
    baselines = {}
    if baseline_exists:
        baselines = {str(remote): file_fingerprint(remote),
                     str(remote / "data"): file_fingerprint(remote / "data")}
    if changed:
        (remote / "data").write_bytes(b"changed cache")

    files = FileManifest(outputs=OutputFiles(caches=caches,
                                                    cache_baselines=tuple(baselines.items())), mapping=mapping, output_sync=policy)
    calls = []
    ensure = file_session.ensure_directories

    def observe(paths, *, root, create=True):
        calls.append((tuple(paths), create))
        return ensure(paths, root=root, create=create)

    monkeypatch.setattr(file_session, "ensure_directories", observe)
    session = file_fixture(_OperationLoopbackTransport(), files)
    discover_and_collect(session, ExecutionStatus(RunState.FINISHED, return_code=0), sync=False)
    if policy == "never":
        assert calls == [((str(local),), False)]
    elif baseline_exists:
        assert calls == [((str(local),), []), ((str(local),), False)]
    else:
        assert calls == [((str(local),), [str(local)])]
    if policy == "never" or baseline_exists and not changed:
        assert not local.exists()
    else:
        assert (local / "data").read_bytes() == (b"changed cache" if changed else b"cache")
        root = next(cache for cache in session.files.outputs.caches if cache.local_path == str(local))
        assert root.availability_state == "available"

def test_cache_directory_collects_only_changed_members(tmp_path, transfer_log):
    from kkrunner.execution import ExecutionStatus
    from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping
    from kkrunner.files.fingerprints import file_fingerprint

    local, remote = tmp_path / "local", tmp_path / "remote"
    for tree in (local, remote):
        tree.mkdir()
        (tree / "same").write_text("same")
        (tree / "changed").write_text("old")
    mapping = FileMapping(tmp_path, tmp_path)
    caches = (FileEntry(local, remote, kind="tree"),)
    baselines = {str(remote): file_fingerprint(remote),
                 **{str(remote / name): file_fingerprint(remote / name)
                    for name in ("same", "changed")}}

    files = FileManifest(outputs=OutputFiles(caches=caches,
                                                    cache_baselines=tuple(baselines.items())), mapping=mapping)
    (remote / "changed").write_text("new and longer")
    target = _OperationLoopbackTransport()
    session = file_fixture(target, files)
    discover_and_collect(session, ExecutionStatus(RunState.FINISHED, return_code=0), sync=False)
    assert transfer_log.downloads == [(remote / "changed", local / "changed")]
    assert session.files.outputs.cache_baselines == ()
    assert len({entry.remote_path for entry in session.files.outputs.caches}) == len(session.files.outputs.caches)
    assert (local / "same").read_text() == "same"
    assert (local / "changed").read_text() == "new and longer"

@pytest.mark.parametrize("policy", tuple(FileSyncPolicy))
def test_plain_remote_run_does_not_hash_retained_auxiliary_inputs(tmp_path, monkeypatch, policy):
    from kkrunner import FileSpec
    from kkrunner.files import queries

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    primary, auxiliary, remote_only = "main.dat", "aux.dat", "remote-only.dat"
    (local / primary).write_text("same")
    (remote / primary).write_text("same")
    (local / auxiliary).write_text("new")
    (remote / auxiliary).write_text("old")
    (remote / remote_only).write_text("existing")
    original = queries.file_digest
    hashed = []

    def observe(path, **kwargs):
        hashed.append(Path(path).name)
        return original(path, **kwargs)

    monkeypatch.setattr(queries, "file_digest", observe)
    run = _executor().create_run(ExecutionSpec.from_declarations(
        (sys.executable, "-c", "from pathlib import Path; "
         "assert Path('remote-only.dat').read_text() == 'existing'"),
        directory=local,
        input_file=primary,
        input_files=(auxiliary, FileSpec(remote_only, optional=True)),
        **_launch(local, remote, input_files=policy),
    ), tracked=False)
    outcome = run.run()
    assert outcome.return_code == 0
    assert outcome.input_file == str(local / primary)
    assert input_version(run.record.files, local / primary).digest == original(remote / primary)
    assert input_version(run.record.files, local / remote_only) is None
    if policy in (FileSyncPolicy.CHANGED, FileSyncPolicy.ALWAYS):
        assert (remote / auxiliary).read_text() == "new"
    else:
        assert (remote / auxiliary).read_text() == "old"
    assert input_version(run.record.files, local / auxiliary) is None
    assert sorted(hashed) == sorted({
        FileSyncPolicy.ALWAYS: [],
        FileSyncPolicy.CHANGED: [primary, auxiliary],
        FileSyncPolicy.MISSING: [primary],
        FileSyncPolicy.NEVER: [primary],
    }[policy])


@pytest.mark.parametrize("remote_run", [False, True])
def test_output_directory_members_have_individual_versions(tmp_path, remote_run, transfer_log):
    from kkrunner.execution import ExecutionStatus
    from kkrunner.files import FileEntry, FileManifest, FileMapping
    from kkrunner.files.versions import FileState

    local, remote = tmp_path / "local", tmp_path / "remote"
    source = remote if remote_run else local
    (source / "tree" / "empty").mkdir(parents=True)
    (source / "tree" / ".hidden").write_bytes(b"same")
    (source / "tree" / "changed").write_bytes(b"new")
    if remote_run:
        (local / "tree").mkdir(parents=True)
        (local / "tree" / ".hidden").write_bytes(b"same")
        (local / "tree" / "changed").write_bytes(b"old")
    (local / "tree" / "extra").write_bytes(b"preserve")
    target = _OperationLoopbackTransport() if remote_run else LocalTarget()
    mapping = FileMapping(local, remote) if remote_run else None
    files = FileManifest(outputs=OutputFiles(declarations=(FileEntry(
        local / "tree", source / "tree" if remote_run else None, kind="tree",
    ),)), mapping=mapping)
    session = file_fixture(target, files)
    result = discover_and_collect(session, ExecutionStatus(RunState.FINISHED, return_code=0),
                                                sync=False)
    expected = {local / "tree" / name for name in (".hidden", "changed")}
    if not remote_run:
        expected.add(local / "tree" / "extra")
    assert {Path(_path) for _path, version in result.outputs.versions_by_path().items()} == expected
    assert (local / "tree" / "empty").is_dir()
    assert (local / "tree" / "extra").read_bytes() == b"preserve"
    if remote_run:
        assert transfer_log.downloads == [(remote / "tree" / "changed", local / "tree" / "changed")]
    assert result.outputs.state is FileState.CURRENT
    (local / "tree" / "new").write_bytes(b"unrelated")
    assert result.outputs.state is FileState.CURRENT
    (local / "tree" / "changed").write_bytes(b"overwritten")
    assert result.outputs.state is FileState.OVERWRITTEN


@pytest.mark.parametrize("policy", (FileSyncPolicy.MISSING, FileSyncPolicy.NEVER))
@pytest.mark.parametrize("full_identity", [False, True])
def test_retained_input_tree_members_require_a_digest_consumer(tmp_path, monkeypatch, policy, full_identity):
    from kkrunner import FileSpec
    from kkrunner.files import queries
    from kkrunner.files.fingerprints import file_fingerprint

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    for name in ("main", "aux", "cache"):
        (remote / name).mkdir(parents=True)
        (remote / name / "data").write_text(name)
    calls = []
    original = queries.file_digest

    def observe(path, **kwargs):
        calls.append(Path(path).parent.name)
        return original(path, **kwargs)

    monkeypatch.setattr(queries, "file_digest", observe)
    spec = ExecutionSpec.from_declarations(
        ("unused",),
        directory=local,
        input_file=FileSpec("main", kind="directory"),
        input_files=(FileSpec("aux", kind="directory"),),
        cache_files=(FileSpec("cache", kind="directory"),),
        **_launch(local, remote, input_files=policy, output_files=FileSyncPolicy.CHANGED),
    )
    staging_directory, session = mapped_file_session(_executor(_OperationLoopbackTransport()), spec)
    _, staged_files = file_session_module.prepare_submission(session.record, spec=spec, sync=False, digest_inputs=full_identity)
    assert sorted(calls) == (["aux", "main"] if full_identity else ["main"])
    assert input_version(staged_files, local / "main" / "data").digest == original(remote / "main" / "data")
    auxiliary = input_version(staged_files, local / "aux" / "data")
    if full_identity:
        assert auxiliary.digest == original(remote / "aux" / "data")
    else:
        assert auxiliary is None
    before = dict(staged_files.outputs.cache_baselines)
    assert before == {str(remote / "cache"): file_fingerprint(remote / "cache"),
                      str(remote / "cache" / "data"): file_fingerprint(remote / "cache" / "data")}


def test_missing_input_policy_does_not_overwrite_late_destination(tmp_path):
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    source, destination = local / "input", remote / "input"
    source.write_text("local")

    class Target(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            result = super().call(operation, *args, **kwargs)
            if operation.resolve() is _query_files and str(destination) in args[0]:
                destination.write_text("another producer")
            return result

    spec = ExecutionSpec.from_declarations(
        ("unused",), directory=local, input_files=("input",),
        **_launch(local, remote, input_files=FileSyncPolicy.MISSING),
    )
    _, session = mapped_file_session(_executor(Target()), spec)
    with pytest.raises(SubmissionNotStarted, match="exist"):
        file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    assert destination.read_text() == "another producer"
    assert list(remote.iterdir()) == [destination]


@pytest.mark.parametrize("kind", ["file", "directory"])
@pytest.mark.parametrize("remote_exists", [False, True])
def test_missing_input_policy_observes_local_source_only_for_upload(tmp_path, monkeypatch, kind, remote_exists):
    from kkrunner import FileSpec
    from kkrunner.client import file_session
    from kkrunner.files.queries import file_digest

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    source, destination = local / "input", remote / "input"

    def create(path, content):
        if kind == "directory":
            path.mkdir()
            (path / "data").write_text(content)
        else:
            path.write_text(content)

    create(source, "local")
    if remote_exists:
        create(destination, "remote")
    observations = []
    helper = "_local_stat"
    original = getattr(file_session, helper)
    member = source / "data" if kind == "directory" else source

    def observe(path, *args, **kwargs):
        if Path(path) == member:
            observations.append(path)
            if remote_exists:
                pytest.fail("A retained MISSING input must not inspect its local source")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(file_session, helper, observe)
    spec = ExecutionSpec.from_declarations(
        ("unused",),
        directory=local,
        input_files=(FileSpec("input", kind=kind),),
        **_launch(local, remote, input_files=FileSyncPolicy.MISSING),
    )
    staging_directory, session = mapped_file_session(_executor(), spec)
    _, staged_files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    assert len(observations) == (0 if remote_exists else 1)
    expected = "remote" if remote_exists else "local"
    content = destination / "data" if kind == "directory" else destination
    assert content.read_text() == expected
    assert input_version(staged_files, member).digest == file_digest(content)


def test_missing_directory_input_fills_missing_members_in_existing_tree(tmp_path, transfer_log):
    from kkrunner import FileSpec

    local, remote = tmp_path / "local", tmp_path / "remote"
    for root in (local, remote):
        (root / "tree").mkdir(parents=True)
    (local / "tree" / "common").write_text("local")
    (remote / "tree" / "common").write_text("remote")
    (local / "tree" / "missing").write_text("new")
    (remote / "tree" / "remote-only").write_text("keep")
    target = _OperationLoopbackTransport()
    spec = ExecutionSpec.from_declarations(
        ("unused",),
        directory=local,
        input_files=(FileSpec("tree", kind="directory"),),
        **_launch(local, remote, input_files=FileSyncPolicy.MISSING),
    )
    staging_directory, session = mapped_file_session(_executor(target), spec)
    _, staged_files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    assert transfer_log.uploads == [(local / "tree" / "missing", remote / "tree" / "missing")]
    assert (remote / "tree" / "common").read_text() == "remote"
    assert (remote / "tree" / "remote-only").read_text() == "keep"
    assert {Path(_entry.local_path).name for _entry in staged_files.inputs if _entry.version is not None} == {
        "common", "missing", "remote-only",
    }


def test_outstanding_input_digests_and_cache_baselines_share_one_observation(tmp_path, monkeypatch):
    from kkrunner.files import queries
    from kkrunner.files.fingerprints import file_fingerprint

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    names = ("part-one.dat", "input-only.dat", "part-two.dat", "cache-only.dat")
    for name in names:
        (remote / name).write_text(name)
    calls, hashes = [], []
    original = queries.file_digest

    def observe_digest(path, **kwargs):
        hashes.append(Path(path).name)
        return original(path, **kwargs)

    monkeypatch.setattr(queries, "file_digest", observe_digest)

    class Target(_OperationLoopbackTransport):
        def call(self, operation, *args, **kwargs):
            if operation.resolve() is queries.discover_members and "digest" in kwargs:
                calls.append((tuple(args[0]), kwargs))
            return super().call(operation, *args, **kwargs)

    spec = ExecutionSpec.from_declarations(
        ("unused",),
        directory=local,
        input_files=names[:2],
        cache_files=("part-*.dat", names[2], names[3]),
        **_launch(local, remote, input_files=FileSyncPolicy.NEVER,
                        output_files=FileSyncPolicy.CHANGED),
    )
    staging_directory, session = mapped_file_session(_executor(Target()), spec)
    _, staged_files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    assert len(calls) == 1
    sources, options = calls[0]
    assert sources == ((str(remote / "part-*.dat"), "pattern"),
                       *((str(remote / name), "file") for name in (*names[2:], *names[:2])))
    assert options["digest"] == dict.fromkeys(str(remote / name) for name in names[:2])
    # The explicit cache path, wildcard and input request share one observation.
    assert sorted(hashes) == sorted(names[:2])
    assert {Path(_entry.local_path).name: _entry.version.digest for _entry in staged_files.inputs if _entry.version is not None} == {
        name: original(remote / name) for name in names[:2]
    }
    baselines = dict(staged_files.outputs.cache_baselines)
    assert baselines == {
        str(remote / name): file_fingerprint(remote / name)
        for name in (names[0], names[2], names[3])
    }


@pytest.mark.parametrize("policy", [FileSyncPolicy.ALWAYS, FileSyncPolicy.CHANGED, FileSyncPolicy.MISSING])
@pytest.mark.parametrize("digest", [False, True])
def test_remote_output_download_digest_depends_on_consumer(tmp_path, monkeypatch, policy, digest, transfer_log):
    from kkrunner.execution import ExecutionStatus
    import hashlib
    from kkrunner.files import transport, versions

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    hashes = []
    original = transport.receive_archive
    sha256 = hashlib.sha256

    def observe(*args, **kwargs):
        def new_hash(*args, **kwargs):
            hashes.append("archive")
            return sha256(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(hashlib, "sha256", new_hash)
            return original(*args, **kwargs)

    def unexpected_rehash(*args, **kwargs):
        pytest.fail("A received file must not be hashed again during capture")

    monkeypatch.setattr(transport, "receive_archive", observe)
    monkeypatch.setattr(versions, "observe_file_contents", unexpected_rehash)
    spec = ExecutionSpec.from_declarations(
        ("unused",),
        directory=local,
        output_files=("result.dat", "part-*.dat"),
        **_launch(local, remote, output_files=policy),
    )
    staging_directory, session = mapped_file_session(_executor(), spec)
    _, staged_files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    session = attached_file_fixture(session.target, staged_files)
    names = ("result.dat", "part-one.dat")
    for name in names:
        (remote / name).write_text(name)
    files = discover_and_collect(session,
        ExecutionStatus(RunState.FINISHED, return_code=0),
        sync=False, digest_regular_files=digest,
    )
    assert len(hashes) == (len(names) if digest else 0)
    assert {Path(_path).name for _path, version in files.outputs.versions_by_path().items()} == set(names)
    for path, version in files.outputs.versions_by_path().items():
        assert (version.digest is not None) == digest
        assert version.is_current(path)
        assert Path(path).read_text() == Path(path).name


@pytest.mark.parametrize("policy", (FileSyncPolicy.CHANGED, FileSyncPolicy.MISSING, FileSyncPolicy.ALWAYS))
def test_staging_excludes_missing_optional_paths_from_execution_mapping(tmp_path, policy):
    from kkrunner import FileSpec

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    (remote / "kept.dat").write_text("retained")
    if policy == FileSyncPolicy.ALWAYS:
        (local / "kept.dat").write_text("retained")
    spec = ExecutionSpec.from_declarations(
        ("unused", "kept.dat", "missing.dat"),
        directory=local,
        input_files=(FileSpec("kept.dat", optional=True), FileSpec("missing.dat", optional=True)),
        **_launch(local, remote, input_files=policy),
    )
    staging_directory, session = mapped_file_session(_executor(), spec)
    request, staged_files = file_session_module.prepare_submission(session.record, spec=spec, sync=False)
    assert request["argv"] == ["unused", str(remote / "kept.dat"), "missing.dat"]
    assert {Path(_entry.local_path) for _entry in staged_files.inputs if _entry.version is not None} == {local / "kept.dat"}
    assert (staged_files.input_declarations is None)
    assert {entry.local_path for entry in staged_files.inputs} == {str(local / "kept.dat")}
    assert all(entry.optional for entry in staged_files.inputs)
    assert not (remote / "missing.dat").exists()


def test_observed_transfers_keep_the_actual_batch(tmp_path, monkeypatch, transfer_log):
    from kkrunner.files import transport
    from kkrunner.files.transfer import receive_and_publish_archive, send_archive

    source, remote, destination = (tmp_path / name for name in ("source", "remote", "destination"))
    source.mkdir()
    names = ("first", "second")
    for name in names:
        (source / name).write_text(name)
    target = _OperationLoopbackTransport()
    operations = []
    original = _OperationLoopbackTransport.call_stream

    def observe(self, operation, *args, **kwargs):
        operations.append(operation.resolve())
        return original(self, operation, *args, **kwargs)

    monkeypatch.setattr(_OperationLoopbackTransport, "call_stream", observe)

    def unexpected(*args, **kwargs):
        pytest.fail("Observing a batch must not split it into member transfers")

    monkeypatch.setattr(LoopbackFileTransfer, "put_file", unexpected)
    monkeypatch.setattr(LoopbackFileTransfer, "get_file", unexpected)

    def check():
        transport.put_files(target, ((name, name, True) for name in names), source, remote)
        transport.get_files(target, ((name, name, True) for name in names), remote, destination)

    check()
    assert operations == [receive_and_publish_archive, send_archive]
    assert transfer_log.uploads == [(source / name, remote / name) for name in names]
    assert transfer_log.downloads == [(remote / name, destination / name) for name in names]
    assert [(destination / name).read_text() for name in names] == list(names)


@pytest.mark.parametrize("capture_cache", [False, True])
def test_never_materializes_only_present_inputs_without_hashing_auxiliaries(tmp_path, monkeypatch, capture_cache):
    from kkrunner.files import queries

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    (remote / "main.dat").write_text("main")
    (remote / "retained.dat").write_text("retained")
    calls = []
    original = queries.file_digest

    def observe(path, **kwargs):
        calls.append(Path(path).name)
        return original(path, **kwargs)

    monkeypatch.setattr(queries, "file_digest", observe)
    spec = ExecutionSpec.from_declarations(
        ("unused", "main.dat", "retained.dat", "absent.dat"),
        directory=local,
        input_file="main.dat",
        input_files=("retained.dat", "absent.dat"),
        cache_files=("cache.dat",) if capture_cache else (),
        **_launch(local, remote, input_files=FileSyncPolicy.NEVER),
    )
    staging_directory, session = mapped_file_session(_executor(), spec)
    request, staged_files = file_session_module.prepare_submission(session.record, spec=spec, sync=False, digest_inputs=False)
    assert (staged_files.input_declarations is None)
    main, retained = staged_files.inputs
    assert staged_files.input is main
    assert [entry.local_path for entry in (main, retained)] == [
        str(local / "main.dat"), str(local / "retained.dat"),
    ]
    assert main.availability_state == retained.availability_state == "available"
    assert main.local_path == str(local / "main.dat")
    assert main.version.fingerprint is None
    assert main.version.digest is not None
    assert retained.version is None
    assert calls == ["main.dat"]
    assert request["argv"] == ["unused", str(remote / "main.dat"),
                               str(remote / "retained.dat"), "absent.dat"]
