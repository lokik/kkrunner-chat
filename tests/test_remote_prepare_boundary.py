"""Staging and persistence contracts at the backend submission boundary."""

from tests._helpers import ordinary_outputs
from tests._helpers import execution_configuration, configured_run

from dataclasses import replace

from ._helpers import file_fixture
from ._helpers import mapped_file_session
import kkrunner.client.file_session as file_session_module
from kkrunner.files import OutputFiles
import asyncio

import pytest

from kkrunner import ExecutionSpec, RunState, RunStore, FileSpec
from kkrunner.targets import SshTarget
from kkrunner.files import FileMapping
from kkrunner.files import FileManifest
from kkrunner.runs.base import SubmissionNotStarted
from kkrunner.runs.manager import RunManager
from kkrunner.runs.model import WorkingDirectory
from kkrunner.runs.run import Run

from .transfer_helpers import LoopbackFileTransfer, local_query_files
from kkrunner.files import transport as file_transport


def test_prepared_manifest_is_durable_before_remote_backend_submit(tmp_path, monkeypatch):
    """The persisted SUBMITTING record precedes the irreversible backend submit call."""
    local = tmp_path / "local"
    local.mkdir()
    remote = tmp_path / "remote"
    spec = ExecutionSpec.from_declarations(
        argv=("ignored",),
        directory=str(local),
        output_file="run.out",
        mapping=FileMapping(local_root=str(tmp_path), remote_root=str(remote)),
    )
    client = execution_configuration("kkrunner", target=SshTarget("cluster"))
    manager = RunManager(RunStore(tmp_path / "runs"))
    run = configured_run(client, spec, tracked=manager, metadata={"example": {"task": "DOS"}})
    staging_directory, session = mapped_file_session(client, spec)
    directory, expected = staging_directory, session.files
    target = str(remote / "local")
    assert directory.target == target

    def mkdir(self, argv, **kwargs):
        assert tuple(argv) == ("mkdir", "-p", "--", target)

    monkeypatch.setattr(SshTarget, "run", mkdir)
    snapshots = []

    def stop_at_submission(*args, **kwargs):
        snapshots.append(manager.store.get(run.id))
        raise SubmissionNotStarted("test stopped before launching backend")

    monkeypatch.setattr(run, "_submit_native", stop_at_submission)
    with pytest.raises(SubmissionNotStarted, match="test stopped"):
        run.submit()

    assert len(snapshots) == 1
    snapshot = snapshots[0]
    assert snapshot.state is RunState.SUBMITTING
    assert snapshot.execution.backend_id is None
    assert snapshot.execution.directory.remote == target
    assert snapshot.files == replace(expected, input_members=(),input_declarations=None)
    # A known rejection is recorded as failure; it is never mistaken for a
    # confirmed submission or retried under the old reservation.
    assert manager.store.get(run.id).state is RunState.FAILED


def test_remote_manifest_uses_same_declarations_as_local(tmp_path):
    directory = tmp_path / "local"
    directory.mkdir()
    remote = tmp_path / "target"
    spec = ExecutionSpec.from_declarations(
        argv=("ignored",),
        directory=str(directory),
        input_file="main.inp",
        input_files=("main.inp", "main.inp", "extra.inp", "extra.inp"),
        output_file="main.out",
        error_file="main.err",
        output_files=("main.out", "main.err", "one.dat", "two.dat"),
        cache_files=("restart.pot",),
        mapping=FileMapping(local_root=str(tmp_path), remote_root=str(remote)),
    )
    local = spec.files
    client = execution_configuration("kkrunner", target=SshTarget("cluster"))
    staging_directory, session = mapped_file_session(client, spec)
    working, manifest = staging_directory, session.files
    assert working.target == str(remote / "local")

    assert manifest.input.local_path == str(directory / "main.inp")
    assert manifest.input.remote_path == str(remote / "local" / "main.inp")
    assert tuple(e.local_path for e in manifest.inputs) == tuple(str(directory / name) for name in ("main.inp", "extra.inp"))
    assert tuple(e.remote_path for e in manifest.inputs) == tuple(str(remote / "local" / name) for name in ("main.inp", "extra.inp"))
    assert tuple(e.local_path for e in ordinary_outputs(manifest.outputs)) == tuple(e.local_path for e in ordinary_outputs(local.outputs))
    assert tuple(e.local_path for e in ordinary_outputs(manifest.outputs)) == (
        str(directory / "one.dat"), str(directory / "two.dat"),
    )
    assert manifest.outputs.stdout.remote_path == str(remote / "local" / "main.out")
    assert manifest.outputs.stderr.remote_path == str(remote / "local" / "main.err")
    assert ordinary_outputs(manifest.outputs)[0].remote_path == str(remote / "local" / "one.dat")
    assert manifest.outputs.caches[0].remote_path == str(remote / "local" / "restart.pot")
    assert len(manifest.outputs.caches) == 1
    assert manifest.mapping.local_root == str(tmp_path)
    assert manifest.mapping.remote_root == str(remote)


def test_remote_file_preparation_uses_validated_manifest(tmp_path):
    """Preparation retains exact and wildcard file identities without target I/O."""
    directory = tmp_path / "work"
    directory.mkdir()
    remote = tmp_path / "remote"
    spec = ExecutionSpec.from_declarations(
        argv=("ignored",),
        directory=str(directory),
        output_file="stdout.out",
        output_files=(None, "stdout.out", "one.dat", "cut-*.dat"),
        cache_files=(None, "restart.dat", "checkpoint-*.dat"),
        mapping=FileMapping(
            local_root=str(tmp_path), remote_root=str(remote),
        ),
        input_sync="never",
        output_sync="never",
    )
    class NoTransferTransport(SshTarget):
        def run(self, *args, **kwargs):
            pass

        def call(self, operation, *args, **kwargs):
            from kkrunner.files.queries import query_files
            if operation.resolve() is query_files:
                return {path: {"status": "missing"} for path in args[0]}
            return super().call(operation, *args, **kwargs)

    client = execution_configuration("kkrunner", target=NoTransferTransport("cluster"))
    staging_directory, session = mapped_file_session(client, spec)
    request, staged_files = file_session_module.prepare_submission(session.record, spec=spec)
    assert request["output_declarations"] == [
        [str(remote / "work" / "one.dat"), "file"],
        [str(remote / "work" / "cut-*.dat"), "pattern"],
    ]
    assert request["protected_files"] == [str(remote / "work" / "restart.dat")]
    assert request["protected_patterns"] == [str(remote / "work" / "checkpoint-*.dat")]
    assert [[entry.remote_path, entry.kind] for entry in ordinary_outputs(staged_files.outputs)] == request["output_declarations"]
    assert [cache.remote_path for cache in staged_files.outputs.caches] == [
        *request["protected_files"], *request["protected_patterns"],
    ]


@pytest.mark.parametrize("method", ("submit", "run"))
@pytest.mark.parametrize("remote", (False, True))
def test_rejected_preflight_preserves_error_without_observation(tmp_path, monkeypatch, method, remote):
    """The namespace and original preflight failure survive without an observer."""
    failure = SubmissionNotStarted("preflight refused")
    client = execution_configuration("kkrunner", target=SshTarget("cluster") if remote else None)
    spec = ExecutionSpec.from_declarations(("ignored",), directory=tmp_path, output_file="out",
                    mapping=FileMapping(local_root=tmp_path, remote_root="/remote"))
    run = configured_run(
        client, spec, tracked=False,
        process_result=lambda outcome: pytest.fail("No execution to process"),
    )
    expected_directory = WorkingDirectory(tmp_path, "/remote" if remote else None)

    def rejected(record, **kwargs):
        assert record is run.record
        assert record.execution.directory == expected_directory
        raise failure

    def unexpected_submit(*args, **kwargs):
        pytest.fail("Preflight failed before the native launch")

    monkeypatch.setattr(file_session_module, "prepare_submission", rejected)
    monkeypatch.setattr(run, "_submit_native", unexpected_submit)
    monkeypatch.setattr(run, "_execute_native", unexpected_submit)
    with pytest.raises(SubmissionNotStarted, match="preflight refused") as caught:
        getattr(run, method)()
    assert caught.value is failure
    assert run.backend_id is None
    from kkrunner import RunFileState
    from kkrunner.execution import FailurePhase
    assert run.state == RunState.NEW
    assert run.file_state == RunFileState.FAILED
    assert run.record.file_failure_phase == FailurePhase.PREPROCESSING
    assert run.record.execution.directory == expected_directory
    assert run.record.files.outputs.stdout.remote_path == ("/remote/out" if remote else None)
    assert (run.record.files.mapping is not None) is remote


@pytest.mark.parametrize("method", ("submit", "run"))
@pytest.mark.parametrize("tracked", (False, True))
def test_cancel_during_remote_mapping_skips_staging(tmp_path, monkeypatch, method, tracked):
    from kkrunner import RunFileState

    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else False
    run = Run.create(
        ExecutionSpec.from_declarations(("ignored",),
            directory=tmp_path, output_file="out",
            mapping=FileMapping(local_root=tmp_path, remote_root="~"),
        ),
        target=SshTarget("cluster"), backend="kkrunner", tracked=manager,
    )

    def resolve(self, path):
        run.cancel()
        return "/remote"

    def unexpected(*args, **kwargs):
        pytest.fail("Cancelled submission must not stage files or launch a producer")

    monkeypatch.setattr(SshTarget, "resolve_path", resolve)
    monkeypatch.setattr(file_session_module, "prepare_submission", unexpected)
    monkeypatch.setattr(run, "_submit_native", unexpected)
    with pytest.raises(asyncio.CancelledError):
        getattr(run, method)()
    assert run.state is RunState.CANCELLED
    assert run.file_state is RunFileState.DONE
    assert run.backend_id is None
    assert run.record.execution.directory.remote == (None if tracked else "/remote")
    assert run.record.files.outputs.stdout.remote_path == (None if tracked else "/remote/out")
    assert run.record.files.outputs.stdout.availability_state == "skipped"
    if tracked:
        assert run.record.store is None
        assert not manager.store.runs()


def test_rejected_remote_reservation_keeps_uncommitted_namespace_out_of_record(tmp_path, monkeypatch):
    from kkrunner import RunFileState
    from kkrunner.runs import DuplicateSubmissionError

    manager = RunManager(RunStore(tmp_path / "runs"))
    spec = ExecutionSpec.from_declarations(("ignored",), directory=tmp_path, output_file="out",
                    mapping=FileMapping(local_root=tmp_path, remote_root="/remote"))
    target = SshTarget("cluster")
    owner = Run.create(spec, target=target, backend="kkrunner", tracked=manager)
    directory, files = file_session_module.map_submission(
        target, owner.record.files, owner.record.execution.directory, spec.mapping.canonicalized(target),
    )
    reserved = manager.reserve(replace(
        owner.record, files=files, execution=replace(owner.record.execution, directory=directory),
    ))
    run = Run.create(spec, target=target, backend="kkrunner", tracked=manager)

    def unexpected(*args, **kwargs):
        pytest.fail("A rejected reservation cannot stage or launch")

    monkeypatch.setattr(file_session_module, "prepare_submission", unexpected)
    monkeypatch.setattr(run, "_submit_native", unexpected)
    with pytest.raises(DuplicateSubmissionError):
        run.submit()
    assert run.state is RunState.NEW
    assert run.file_state is RunFileState.FAILED
    assert run.record.store is None
    assert run.record.execution.directory.remote is None
    assert run.record.files.mapping is None
    assert run.record.files.outputs.stdout.remote_path is None
    assert run.record.files.outputs.stdout.availability_state == "skipped"
    assert manager.store.get(reserved.id) == reserved
    assert tuple(manager.store.runs()) == (reserved,)


@pytest.mark.parametrize("conflict", ["mixed_input_optionality", "duplicate_output", "duplicate_cache"])
def test_invalid_manifest_rejected_before_remote_side_effects(tmp_path, conflict):
    """Invalid declarations fail at construction, before any transport access."""
    class NoSideEffectTransport(SshTarget):
        def run(self, *args, **kwargs):
            pytest.fail("Remote command executed before manifest validation")

        def call_stream(self, *args, **kwargs):
            pytest.fail("Input uploaded before manifest validation")

        async def file_digest(self, *args, **kwargs):
            pytest.fail("Target probed before manifest validation")

    local = tmp_path / "local"
    local.mkdir()
    input_path = local / "main.inp"
    input_path.write_text("TASK SCF")
    shared = local / "shared.dat"
    input_files = (input_path,)
    output_files = ()
    cache_files = ()
    if conflict == "mixed_input_optionality":
        input_files += (FileSpec(input_path, optional=True),)
    elif conflict == "duplicate_output":
        output_files = (shared, shared)
    else:
        cache_files = (shared, shared)
    spec = ExecutionSpec.from_declarations(
        argv=("ignored",),
        directory=str(local),
        input_file=input_path,
        input_files=input_files,
        output_file=str(local / "stdout.out"),
        output_files=output_files,
        cache_files=cache_files,
        mapping=FileMapping(local_root=str(tmp_path), remote_root=str(tmp_path / "remote")),
    )
    client = execution_configuration("kkrunner", target=NoSideEffectTransport("cluster"))
    with pytest.raises(ValueError, match="Conflicting optionality|Duplicate file declaration"):
        configured_run(client, spec)


def test_reserved_manifest_is_the_only_mapping_used_for_staging(tmp_path, monkeypatch):
    from kkrunner.targets import LocalTarget

    local = tmp_path / "local"
    target = tmp_path / "target"
    local.mkdir()
    (local / "input").write_text("data")
    def local_run(self, argv, **kwargs):
        return LocalTarget().run(argv, **kwargs)

    monkeypatch.setattr(SshTarget, "run", local_run)
    def local_upload(self, *args, **kwargs):
        return LoopbackFileTransfer().put_files(*args, **kwargs)

    monkeypatch.setattr(file_transport, "put_files", local_upload)
    monkeypatch.setattr(file_transport, "query_target_files", local_query_files)
    client = execution_configuration(target=SshTarget("loopback"))
    spec = ExecutionSpec.from_declarations(
        argv=("unused",),
        directory=local,
        input_file="input",
        output_file="out",
        mapping=FileMapping(local_root=local, remote_root=target),
    )
    from kkrunner.runs.records import retain_target

    class ReloadingStore(RunStore):
        def save(self, record):
            return retain_target(self.get(super().save(record).id), record)

    manager = RunManager(ReloadingStore(tmp_path / "runs"))
    run = configured_run(client, spec, tracked=manager)
    calls = []
    reserved_directories = []
    original = file_session_module.map_submission

    def mapped(target, manifest, directory, mapping):
        result = original(target, manifest, directory, mapping)
        calls.append(result)
        return result

    monkeypatch.setattr(file_session_module, "map_submission", mapped)
    prepare = file_session_module.prepare_submission

    def stage(record, **kwargs):
        assert record is run.record
        assert record.execution.target is client.target
        assert record.files is not calls[0][1]  # Store reconstructed the reservation.
        return prepare(record, **kwargs)

    monkeypatch.setattr(file_session_module, "prepare_submission", stage)

    def preprocess():
        reserved_directories.append(manager.store.get(run.id).execution.directory)

    run._preprocess = preprocess

    def stop(*args, **kwargs):
        record = manager.store.get(run.id)
        assert record.execution.directory == reserved_directories[0] == run.record.execution.directory
        assert record.execution.directory.remote == str(target)
        mapped_directory, mapped_manifest = calls[0]
        assert record.execution.directory == mapped_directory
        assert record.files.inputs == run.record.files.inputs
        assert (record.files.input_declarations is None)
        entry, = record.files.inputs
        assert entry.remote_path == mapped_manifest.input.remote_path
        assert entry.local_path == mapped_manifest.input.local_path
        assert record.files.outputs.stdout == mapped_manifest.outputs.stdout == run.record.files.outputs.stdout
        assert len(calls) == 1
        assert (target / "input").read_text() == "data"
        raise SubmissionNotStarted("stop before native execution")

    monkeypatch.setattr(run, "_submit_native", stop)
    with pytest.raises(SubmissionNotStarted, match="stop before native"):
        run.run()


def test_remote_staging_requires_committed_mapping(tmp_path):
    session = file_fixture(SshTarget("cluster"), FileManifest())
    spec = ExecutionSpec.from_declarations(("unused",),directory=tmp_path)
    with pytest.raises(SubmissionNotStarted, match="committed file mapping"):
        from kkrunner.runs.records import RunRecord

        record = RunRecord.new(target=session.target, files=session.files, directory=tmp_path)
        file_session_module.prepare_submission(record, spec=spec)



@pytest.mark.parametrize("backend", ["direct", "kkrunner", "psij"])
def test_remote_stdin_requires_a_named_file(tmp_path, backend):
    from io import BytesIO

    client = execution_configuration(backend, target=SshTarget("cluster"))
    spec = ExecutionSpec.from_declarations(
        ("ignored",),directory=tmp_path, stdin=BytesIO(b"required input"))
    with pytest.raises(ValueError, match="Remote execution requires named files"):
        configured_run(client, spec)


def test_manifest_mapping_resolves_shared_role_path_once_per_projection(tmp_path, monkeypatch):
    from kkrunner.files import FileEntry

    first, second = tmp_path / "first", tmp_path / "second"
    first.touch()
    second.touch()
    alias = tmp_path / "alias"
    alias.symlink_to(first)
    primary = FileEntry(local_path=str(alias))
    local = FileManifest(input_path=primary.local_path, input_declarations=(primary,), stdin_path=primary.local_path)
    from kkrunner.files.manifest import FileMapping
    mapping = FileMapping(tmp_path.resolve(), "/remote")
    original = FileMapping.map_local
    calls = []

    def observed(self, path):
        calls.append(path)
        return original(self, path)

    monkeypatch.setattr(FileMapping, "map_local", observed)
    directory = WorkingDirectory(str(tmp_path))
    _, mapped = file_session_module.map_submission(SshTarget("cluster"), local, directory, mapping)
    assert mapped.input is mapped.stdin is mapped.inputs[0]
    assert mapped.input.remote_path == "/remote/first"
    assert calls == [str(alias), str(tmp_path)]

    alias.unlink()
    alias.symlink_to(second)
    _, mapped = file_session_module.map_submission(SshTarget("cluster"), local, directory, mapping)
    assert mapped.input.remote_path == mapped.stdin.remote_path == "/remote/second"
    assert calls == [str(alias), str(tmp_path), str(alias), str(tmp_path)]


@pytest.mark.parametrize("shared", [False, True])
def test_unstarted_remote_cancel_needs_no_mapped_file_policy(tmp_path, monkeypatch, shared):
    from kkrunner import RunFileState

    client = execution_configuration("kkrunner", target=SshTarget("cluster"))
    run = configured_run(client, ExecutionSpec.from_declarations(
        ("ignored",),
        directory=tmp_path,
        output_file="out",
        mapping=FileMapping(local_root=tmp_path, shared_filesystem=shared),
    ))

    def unexpected(*args, **kwargs):
        pytest.fail("Unstarted cancellation must not resolve the remote root")

    monkeypatch.setattr(SshTarget, "resolve_path", unexpected)
    monkeypatch.setattr(SshTarget, "call", unexpected)
    assert run.record.files.mapping is None
    run.cancel()
    assert run.state is RunState.CANCELLED
    assert run.file_state is RunFileState.DONE
    cancelled = run.record
    assert cancelled.finished_at is not None
    with pytest.raises(asyncio.CancelledError):
        run.run()
    assert run.record is cancelled
    assert run.record.files.outputs.stdout.availability_state == "skipped"
    assert run.record.files.mapping is None
    assert not hasattr(run, "_file_session")


@pytest.mark.parametrize("shared", [False, True])
def test_rejected_remote_submission_classifies_existing_failure_from_manifest(tmp_path, monkeypatch, shared):
    from kkrunner import RunFileState
    from kkrunner.execution import FailurePhase

    client = execution_configuration("kkrunner", target=SshTarget("cluster"))
    run = configured_run(client, ExecutionSpec.from_declarations(
        ("ignored",),
        directory=tmp_path,
        output_file="out",
        mapping=FileMapping(local_root=tmp_path, remote_root="/remote", shared_filesystem=shared),
    ))

    # Supply a prepared diagnostic to exercise rejection after the mapping
    # has been committed and the remote staging session released.
    def prepare(record, **kwargs):
        manifest = record.files
        return {}, manifest.with_outputs(manifest.outputs.publish_results(pending=("failed", "existing file failure")))

    def reject(*args, **kwargs):
        assert not hasattr(run, "_file_session")
        assert run._submission_mapping is None
        assert run.record.files.shared_filesystem is shared
        raise SubmissionNotStarted("native rejection")

    monkeypatch.setattr(file_session_module, "prepare_submission", prepare)
    monkeypatch.setattr(run, "_submit_native", reject)
    with pytest.raises(SubmissionNotStarted, match="native rejection"):
        run.submit()
    assert run.state is RunState.FAILED
    assert run.file_state is RunFileState.FAILED
    assert run.record.file_failure_phase is (FailurePhase.FILES if shared else FailurePhase.DOWNLOAD)
    assert run.record.files.outputs.stdout.availability_message == "existing file failure"


def test_submission_keeps_original_canonical_local_root(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    root = tmp_path / "root"
    root.symlink_to(first, target_is_directory=True)
    spec = ExecutionSpec.from_declarations(
        ("ignored",),
        directory=root,
        output_file="out",
        mapping=FileMapping(local_root=root, remote_root="/remote"),
    )
    client = execution_configuration("kkrunner", target=SshTarget("cluster"))
    run = configured_run(client, spec)
    root.unlink()
    root.symlink_to(second, target_is_directory=True)

    def unexpected(*args, **kwargs):
        pytest.fail("A changed mapping must not reach remote execution or staging")

    def unexpected_submit(*args, **kwargs):
        unexpected(*args, **kwargs)

    monkeypatch.setattr(SshTarget, "run", unexpected)
    monkeypatch.setattr(run, "_submit_native", unexpected_submit)
    with pytest.raises(SubmissionNotStarted, match="outside mapped root"):
        run.submit()
    assert run.spec is None
    assert run._submission_mapping is None


@pytest.mark.parametrize("remote", [False, True])
def test_close_discards_only_unused_submission_declaration(tmp_path, remote):
    spec = ExecutionSpec.from_declarations(("true",), directory=tmp_path,
                                           mapping=FileMapping(tmp_path, "/remote"))
    run = Run.create(spec, target=SshTarget("cluster") if remote else None, detached=True)
    assert run.spec is spec
    assert run.record.files.mapping is None
    run.close()
    run.close()
    assert run.spec is None
    assert run._submission_mapping is None
    assert run.state is RunState.NEW
    with pytest.raises(SubmissionNotStarted, match="observation-only"):
        run.submit()


def test_remote_staging_without_transfers_needs_no_event_loop(tmp_path, monkeypatch):
    from subprocess import CompletedProcess
    from threading import get_ident
    from kkrunner.files import transport as file_transport
    from kkrunner.support import client_loop

    caller = get_ident()
    commands = []
    target = SshTarget("cluster")
    client = execution_configuration(target=target)
    spec = ExecutionSpec.from_declarations(("true",),
        directory=tmp_path, mapping=FileMapping(tmp_path),
        input_sync="never", output_sync="never", output_file="stdout",
    )

    def run(self, argv, **kwargs):
        assert self is target
        assert get_ident() == caller
        commands.append(tuple(argv))
        return CompletedProcess(argv, 0, stdout=b"/home/user", stderr=b"")

    def unexpected(*args, **kwargs):
        pytest.fail("No archive transfer or client loop is required")

    monkeypatch.setattr(SshTarget, "run", run)
    monkeypatch.setattr(SshTarget, "call", unexpected)
    monkeypatch.setattr(SshTarget, "call_stream", unexpected)
    monkeypatch.setattr(client_loop, "run_on_client_loop_sync", unexpected)
    staging_directory, session = mapped_file_session(client, spec)
    request, _ = file_session_module.prepare_submission(session.record, spec=spec)
    assert request["directory"] == "/home/user"
    assert commands == [("sh", "-c", 'printf "%s" "$HOME"'),
                        ("mkdir", "-p", "--", "/home/user")]
    assert target.home_directory() == "/home/user"
    assert len(commands) == 2


@pytest.mark.parametrize("files", [
    FileManifest(input_declarations=None, input_members=()),
    FileManifest(outputs=OutputFiles(declarations=None)),
])
def test_submission_cannot_remap_materialized_files(tmp_path, files, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("A materialized collection must not resolve a new namespace")

    monkeypatch.setattr(FileMapping, "resolve", unexpected)
    with pytest.raises(ValueError, match="unmaterialized declarations"):
        file_session_module.map_submission(
            SshTarget("cluster"), files, WorkingDirectory(tmp_path), FileMapping(tmp_path),
        )


@pytest.mark.parametrize("configured_root", ["/remote/work/../job", "/remote//job", "/remote/job/"])
def test_only_submission_resolves_configured_mapping_roots(tmp_path, configured_root):
    from kkrunner.files.manifest import FileManifest
    from kkrunner.client.file_session import validate_collection

    target = SshTarget("cluster")
    configured = FileMapping(tmp_path, configured_root)
    committed = configured.canonicalized(target).resolve(target)
    assert committed.remote_root == "/remote/job"
    committed.validate()
    with pytest.raises(ValueError, match="Recorded remote root must be canonical"):
        validate_collection(target, FileManifest(mapping=configured))
    assert configured.remote_root == configured_root


def test_committed_mapping_validation_rejects_retargeted_local_root(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    target = SshTarget("cluster")
    committed = FileMapping(root, "/remote/job").canonicalized(target).resolve(target)
    committed.validate()
    root.rename(tmp_path / "other")
    root.symlink_to(tmp_path / "other", target_is_directory=True)
    with pytest.raises(ValueError, match="Recorded local root is no longer canonical"):
        committed.validate()
