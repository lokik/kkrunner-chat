"""Backend outcome and client file delivery have independent lifecycles."""

from kkrunner import FilePlan
from kkrunner.files import OutputDeclarations
import subprocess

import pytest

from ._helpers import attached_file_fixture, collect_fixture, discover_fixture, file_fixture
from ._helpers import native_run, save_snapshot

from kkrunner import ExecutionSpec, RunState
from kkrunner.backends import SupervisedBackend
from kkrunner.execution import ExecutionStatus
from kkrunner.client import ExecutionClient
from kkrunner.files import transport as file_transport
from kkrunner.client.backend_execution import ExecutionBinding
from kkrunner.client import file_session
from kkrunner.client.file_session import map_submission
from kkrunner.targets import LocalTarget
from kkrunner.files.manifest import FileEntry, FileManifest, FileMapping
from kkrunner.runs.base import FailurePhase
from kkrunner.runs.model import WorkingDirectory

from .transfer_helpers import LoopbackFileTransfer


class _Transport(LoopbackFileTransfer):
    """Remote-like observation over real local files, with no SSH daemon."""

    is_local = False

    def __init__(self, state=RunState.FINISHED):
        super().__init__()
        object.__setattr__(self, "backend_state", RunState(state))
        object.__setattr__(self, "status_error", None)
        object.__setattr__(self, "follow_error", None)
        object.__setattr__(self, "follow_calls", 0)
        object.__setattr__(self, "status_calls", 0)

    def facts(self):
        return {
            "state": self.backend_state.value,
            "remote_id": "opaque-handle",
            "return_code": 17 if self.backend_state == RunState.FAILED else (
                0 if self.backend_state == RunState.FINISHED else None
            ),
            "failure_phase": "execution" if self.backend_state == RunState.FAILED else None,
            "error": "application failed" if self.backend_state == RunState.FAILED else None,
        }

    def call(self, operation, *args, **kwargs):
        if operation.method == "status":
            object.__setattr__(self, "status_calls", self.status_calls + 1)
            if self.status_error is not None:
                raise self.status_error
            return [self.facts() for _ in args[0]]
        if operation.method == "acknowledge":
            return True
        return super().call(operation, *args, **kwargs)

    async def follow(self, operation, identity, on_output, *, subscription=None, **options):
        object.__setattr__(self, "follow_calls", self.follow_calls + 1)
        if self.follow_error is not None:
            raise self.follow_error
        if self.status_error is not None:
            raise self.status_error
        if subscription is None or subscription.enabled:
            on_output(b"streamed\n", "out")
        return self.facts()


def _session(tmp_path, transport, spec, *, files=None):
    client = ExecutionClient(SupervisedBackend, target=transport)
    return client, (WorkingDirectory(spec.file_plan.directory, tmp_path),
                    file_fixture(client.target, files))


def _run(tmp_path, state=RunState.FINISHED):
    destination = tmp_path / "calculation.out"
    remote = tmp_path / "authoritative.out"
    remote.write_bytes(b"streamed\n")
    destination.write_bytes(b"old local output")
    spec = ExecutionSpec(argv=(), file_plan=FilePlan(output_file=destination, directory=tmp_path))
    files = FileManifest(
        outputs=OutputDeclarations(stdout=FileEntry(str(destination), str(remote), availability_state="pending")),
        mapping=FileMapping(str(tmp_path), str(tmp_path)),
    )
    transport = _Transport(state)
    client, session = _session(tmp_path, transport, spec, files=files)
    execution = ExecutionBinding(
        client.backend, transport,
    )
    return native_run(execution, session, client=client, backend_id="opaque-handle",
               initial_status=ExecutionStatus(RunState.RUNNING)), transport, destination


def test_terminal_backend_state_triggers_file_synchronization(tmp_path):
    run, transport, destination = _run(tmp_path)
    outcome = run.wait()
    assert outcome.return_code == 0
    assert outcome.output_file == str(destination)
    assert outcome.input_file is None
    assert outcome.error_file is None
    assert run.state == RunState.FINISHED
    assert destination.read_bytes() == b"streamed\n"
    assert run.files.availability_state == "available"
    assert transport.follow_calls == 1
    assert transport.status_calls == 0


def test_unknown_backend_state_preserves_existing_output_without_downloading(tmp_path, monkeypatch):
    run, _, destination = _run(tmp_path, RunState.UNKNOWN)

    def fail_sync(*args, **kwargs):
        raise AssertionError("Unknown execution must not download results")

    monkeypatch.setattr(file_transport, "get_files", fail_sync)
    outcome = run.wait()
    assert outcome.output_file == str(destination)
    assert run.state == RunState.UNKNOWN
    assert destination.read_bytes() == b"old local output"


@pytest.mark.parametrize(
    "state, expected_phase",
    [
        (RunState.FINISHED, None),
        (RunState.FAILED, FailurePhase.EXECUTION),
        (RunState.CANCELLED, None),
    ],
)
def test_diagnostic_transfer_error_preserves_backend_outcome(tmp_path, state, expected_phase, monkeypatch):
    run, _, _ = _run(tmp_path, state)

    def unavailable(*args, **kwargs):
        raise OSError("download unavailable")

    monkeypatch.setattr(file_transport, "get_files", unavailable)
    from kkrunner import RunFileState
    with pytest.raises(OSError, match="download unavailable"):
        run.wait()
    assert run.state == state
    assert run.file_state == RunFileState.FAILED
    assert run.file_failure_phase == FailurePhase.DOWNLOAD
    assert run.failure_phase == expected_phase
    assert run.files.stdout.availability_state == "failed"
    assert run.files.stdout.availability_message == "download unavailable"


def test_file_finalization_owns_pending_file_failures(tmp_path):
    from kkrunner.execution import ExecutionStatus

    run, _, destination = _run(tmp_path)
    session = attached_file_fixture(run.execution.target, run.files)
    (tmp_path / "authoritative.out").unlink()
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    discover_fixture(session, status)
    with pytest.raises(FileNotFoundError, match="was not created"):
        collect_fixture(session, status)
    assert session.files.stdout.availability_state == "failed"
    assert destination.read_bytes() == b"old local output"


@pytest.mark.parametrize("kind", ("follow", "status"))
def test_remote_transport_failure_is_recoverable_unknown(tmp_path, kind):
    run, transport, _ = _run(tmp_path, RunState.RUNNING)
    if kind == "follow":
        object.__setattr__(transport, "follow_error", ConnectionError("SSH disconnected"))
    else:
        object.__setattr__(transport, "status_error", OSError("SSH status unavailable"))
    result = run.wait()
    assert result.return_code is None
    assert run.state == RunState.UNKNOWN
    assert run.failure_phase is None


def test_lost_follow_with_confirmed_terminal_status_still_downloads_files(tmp_path, caplog):
    run, transport, destination = _run(tmp_path, RunState.FINISHED)
    object.__setattr__(
        transport, "follow_error", subprocess.CalledProcessError(17, ("ssh",)),
    )
    assert run.wait().return_code == 0
    assert "Output observation interrupted" in caplog.text
    assert transport.status_calls == 1
    assert destination.read_bytes() == b"streamed\n"
    assert run.state == RunState.FINISHED
    assert run.failure_phase is None


@pytest.mark.parametrize("terminal", (RunState.FINISHED, RunState.FAILED, RunState.CANCELLED))
def test_untracked_refresh_after_observation_loss_reports_pending_download(tmp_path, terminal):
    run, transport, destination = _run(tmp_path, RunState.RUNNING)
    object.__setattr__(transport, "follow_error", ConnectionError("SSH disconnected"))
    run.wait()
    assert run.state == RunState.UNKNOWN

    for native, expected in (
        (RunState.RUNNING, RunState.RUNNING),
        (RunState.RUNNING, RunState.RUNNING),
        (RunState.UNKNOWN, RunState.UNKNOWN),
        (terminal, terminal),
    ):
        object.__setattr__(transport, "backend_state", native)
        assert run.refresh() == expected
        assert run.state == expected
        assert destination.read_bytes() == b"old local output"
        assert run.files.stdout.availability_state == "pending"
    assert run.return_code == (0 if terminal == RunState.FINISHED else 17 if terminal == RunState.FAILED else None)
    assert run.refresh() == terminal
    assert transport.follow_calls == 1


@pytest.mark.parametrize("storage", ("local", "remote", "shared"))
@pytest.mark.parametrize("phase", (FailurePhase.LAUNCH, FailurePhase.SUBMISSION))
def test_no_execution_does_not_finalize_stale_outputs(tmp_path, storage, phase, monkeypatch):
    from kkrunner.execution import ExecutionStatus

    local = tmp_path / "local"
    remote = tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    for path in (local / "out", local / "result.dat", remote / "out", remote / "result.dat"):
        path.write_text("not produced by this run")
    spec = ExecutionSpec(
        argv=(),
        file_plan=FilePlan(directory=local, output_file="out", output_files=("result.dat",)),
    )
    client = ExecutionClient(target=LocalTarget() if storage == "local" else _Transport())
    mapping = FileMapping(
        local_root=local, remote_root=remote, shared_filesystem=storage == "shared",
    ).canonicalized(client.target)
    directory = WorkingDirectory(spec.file_plan.directory)
    files = FileManifest.from_plan(spec.file_plan, directory=directory.local)
    directory, files = map_submission(client.target, files, directory, mapping)
    session = file_fixture(client.target, files)

    def unexpected_transfer(*args, **kwargs):
        pytest.fail("A failed launch must not synchronize result files")

    from dataclasses import replace
    from kkrunner import RunFileState
    from kkrunner.runs import RunRecord
    from kkrunner.runs.processing import collect_result_files

    record = replace(RunRecord.new(directory=directory, target=client.target,
                                   files=session.files),
                     state=RunState.FAILED, return_code=127, failure_phase=phase,
                     file_state=RunFileState.COLLECTING)
    with pytest.raises(RuntimeError, match="confirmed uncaptured producer output"):
        collect_fixture(session, record.observed_status())
    monkeypatch.setattr(file_session, "validate_collection", unexpected_transfer)
    fields, error = collect_result_files(record)
    assert error is None
    assert fields["file_state"] is RunFileState.DONE
    final = fields["files"]
    assert final.captured_at is None
    assert not final.outputs.versions_by_path()
    assert not final.caches
    assert all(entry.availability_state == "skipped" for _, entries in final.outputs.result_groups() for entry in entries)
    assert (local / "result.dat").read_text() == "not produced by this run"


@pytest.mark.parametrize("observer", ["untracked", "tracked", "historical"])
def test_publication_error_never_collects_and_marks_pending_files(tmp_path, monkeypatch, observer):
    from kkrunner import MemoryRunStore, RunFileState, RunManager
    from kkrunner.execution import ExecutionStatus
    from kkrunner.files import availability
    from kkrunner.execution import ExecutionStatus

    destination = tmp_path / "out"
    destination.write_bytes(b"old local output")
    spec = ExecutionSpec(argv=(), file_plan=FilePlan(directory=tmp_path, output_file=destination))
    client = ExecutionClient(SupervisedBackend)
    files = FileManifest(outputs=OutputDeclarations(stdout=FileEntry(str(destination), availability_state="pending")))
    session = WorkingDirectory(spec.file_plan.directory), file_fixture(client.target, files)
    execution = ExecutionBinding(
        client.backend, client.target,
    )
    manager = record = None
    if observer != "untracked":
        manager = RunManager(MemoryRunStore())
        record = manager.store.save(manager.new_record(
            directory=tmp_path, target=client.target, backend=client.backend, files=files,
        ))
        record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                                    execution=record.execution.submitted("opaque-handle"))

    def unexpected(*args, **kwargs):
        pytest.fail("A failed publisher must not collect files")

    monkeypatch.setattr(availability, "local_manifest", unexpected)
    status = ExecutionStatus(RunState.FINISHED, return_code=0, file_error="publisher lost")
    if observer == "historical":
        result = manager._apply_file_observation(record.update_native(status))
    else:
        result = native_run(execution, session, client=client, manager=manager, record=record,
                     backend_id="opaque-handle" if record is None else None,
                     initial_status=ExecutionStatus(RunState.RUNNING))
        job = result

        def wait(**kwargs):
            result._record_native(status)

        monkeypatch.setattr(job, "_execute_native", wait)
        monkeypatch.setattr("kkrunner.client.backend_execution.acknowledge_native", lambda execution, operation: False)
        with pytest.raises(OSError, match="publisher lost"):
            result.wait()
    assert result.state == RunState.FINISHED
    assert result.file_state == RunFileState.FAILED
    assert result.file_failure_phase == FailurePhase.OUTPUT
    assert result.files.stdout.availability_state == "failed"
    assert result.files.stdout.availability_message == "publisher lost"
    assert result.files.captured_at is None
    assert destination.read_bytes() == b"old local output"
    if manager is not None:
        assert manager.store.get(record.id).files == result.files
