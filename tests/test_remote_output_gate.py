"""Backend outcome and client file delivery have independent lifecycles."""

from kkrunner.backends.contracts import decode_reply
from kkrunner.runs.records import RunRecord
from tests._helpers import execution_configuration

from kkrunner.files import OutputFiles
import subprocess

import pytest

from ._helpers import attached_file_fixture, collect_fixture, discover_fixture, file_fixture
from ._helpers import native_run, save_snapshot

from kkrunner import ExecutionSpec, RunState
from kkrunner.backends import SupervisedBackend
from kkrunner.execution import ExecutionStatus

from kkrunner.files import transport as file_transport
from kkrunner.client import file_session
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
        return decode_reply(dict(self.facts(), output_drained=True))


def _session(tmp_path, transport, spec, *, files=None):
    client = execution_configuration(SupervisedBackend, target=transport)
    return client, (WorkingDirectory(spec.directory, str(tmp_path)),
                    file_fixture(client.target, files))


def _run(tmp_path, state=RunState.FINISHED):
    destination = tmp_path / "calculation.out"
    remote = tmp_path / "authoritative.out"
    remote.write_bytes(b"streamed\n")
    destination.write_bytes(b"old local output")
    spec = ExecutionSpec.from_declarations(argv=("unused",),output_file=destination, directory=tmp_path)
    files = FileManifest(
        outputs=OutputFiles(declarations=(FileEntry(str(destination), str(remote), availability_state="pending"),), stdout_index=0),
        mapping=FileMapping(str(tmp_path), str(tmp_path)))
    transport = _Transport(state)
    client, session = _session(tmp_path, transport, spec, files=files)
    return native_run(files=session, client=client, backend_id="opaque-handle",
               initial_status=ExecutionStatus(RunState.RUNNING)), transport, destination


@pytest.mark.parametrize(
    "state, expected_phase, missing",
    [
        (RunState.FAILED, FailurePhase.EXECUTION, False),
        (RunState.CANCELLED, None, False),
        (RunState.FINISHED, None, True),
    ],
)
def test_diagnostic_transfer_error_preserves_backend_outcome(tmp_path, state, expected_phase, missing, monkeypatch):
    run, _, destination = _run(tmp_path, state)

    def unavailable(*args, **kwargs):
        raise OSError("download unavailable")

    monkeypatch.setattr(file_transport, "get_files", unavailable)
    from kkrunner import RunFileState
    if missing:
        (tmp_path / "authoritative.out").unlink()
        with pytest.raises(FileNotFoundError, match="was not created"):
            run.wait()
    else:
        with pytest.raises(OSError, match="download unavailable"):
            run.wait()
    assert run.state == state
    assert run.file_state == RunFileState.FAILED
    assert run.record.file_failure_phase == FailurePhase.DOWNLOAD
    assert run.record.failure_phase == expected_phase
    assert run.record.files.outputs.stdout.availability_state == "failed"
    if not missing:
        assert run.record.files.outputs.stdout.availability_message == "download unavailable"
    assert destination.read_bytes() == b"old local output"


@pytest.mark.parametrize("scenario, later", [
    ("finished", None), ("recovered", None),
    ("unknown", RunState.FINISHED), ("follow_error", RunState.FAILED),
    ("status_error", RunState.CANCELLED),
])
def test_remote_output_is_collected_only_after_confirmed_terminal_state(tmp_path, monkeypatch, caplog, scenario, later):
    terminal = scenario in ("finished", "recovered")
    state = RunState.FINISHED if terminal else RunState.UNKNOWN if scenario == "unknown" else RunState.RUNNING
    run, transport, destination = _run(tmp_path, state)
    if scenario in ("recovered", "follow_error"):
        object.__setattr__(transport, "follow_error", subprocess.CalledProcessError(17, ("ssh",)))
    elif scenario == "status_error":
        object.__setattr__(transport, "status_error", OSError("SSH status unavailable"))
    if not terminal:
        def fail_sync(*args, **kwargs):
            pytest.fail("Unknown execution must not download results")
        monkeypatch.setattr(file_transport, "get_files", fail_sync)

    outcome = run.wait()
    assert run.state == (RunState.FINISHED if terminal else RunState.UNKNOWN)
    assert outcome.return_code == (0 if terminal else None)
    assert outcome.output_file == (str(destination) if terminal else None)
    assert run.record.failure_phase is None
    assert destination.read_bytes() == (b"streamed\n" if terminal else b"old local output")
    assert transport.follow_calls == 1
    assert transport.status_calls == int(scenario in ("recovered", "follow_error", "status_error"))
    if terminal:
        assert outcome.input_file is None and outcome.error_file is None
        assert run.record.files.outputs.availability_state == "available"
    if scenario == "recovered":
        assert "Output observation interrupted" in caplog.text
    if later is not None:
        object.__setattr__(transport, "status_error", None)
        for native in (RunState.RUNNING, RunState.UNKNOWN, later):
            object.__setattr__(transport, "backend_state", native)
            assert run.refresh() == run.state == native
            assert run.record.files.outputs.stdout.availability_state == "pending"
            assert destination.read_bytes() == b"old local output"
        assert run.record.return_code == (0 if later == RunState.FINISHED else 17 if later == RunState.FAILED else None)
        assert transport.follow_calls == 1


@pytest.mark.parametrize("observer", ["tracked", "historical"])
def test_publication_error_never_collects_and_marks_pending_files(tmp_path, monkeypatch, observer):
    from kkrunner import MemoryRunStore, RunFileState, RunManager, Run
    from kkrunner.backends.support.messages import status_reply

    destination = tmp_path / "out"
    destination.write_bytes(b"old local output")
    client = execution_configuration(SupervisedBackend)
    files = FileManifest(outputs=OutputFiles(declarations=(FileEntry(str(destination), availability_state="pending"),), stdout_index=0))
    manager = RunManager(MemoryRunStore())
    record = RunRecord.new(store=manager.store,
        directory=tmp_path, target=client.target, backend=client.backend, files=files,
        detached=True)
    from dataclasses import replace
    fields = dict(state=RunState.RUNNING, file_state=RunFileState.WAITING,
                  execution=record.execution.submitted("opaque-handle"))
    record = save_snapshot(manager.store.save(record), **fields)
    facts = status_reply(RunState.FINISHED, 0, file_error="publisher lost")
    facts["output_drained"] = True

    async def follow(target, operation, identity, receive, **options):
        assert identity == record.execution.backend_id
        return decode_reply(facts)

    def call(target, operation, identity, *args, **kwargs):
        if operation.method == "status":
            return [facts]
        assert operation.method == "acknowledge"
        return True

    def unexpected(*args, **kwargs):
        pytest.fail("A failed publisher must not collect files")

    monkeypatch.setattr(LocalTarget, "follow", follow)
    monkeypatch.setattr(LocalTarget, "call", call)
    monkeypatch.setattr(file_session, "discover_results", unexpected)
    monkeypatch.setattr(file_session, "collect_results", unexpected)
    if observer == "historical":
        manager.refresh([record])
        result = manager.store.get(record.id)
    else:
        run = manager.attach(record)
        with pytest.raises(OSError, match="publisher lost"):
            run.wait()
        result = run.record
    assert (result.state, result.return_code) == (RunState.FINISHED, 0)
    assert result.file_state == RunFileState.FAILED
    assert result.file_failure_phase == FailurePhase.OUTPUT
    assert result.files.outputs.stdout.availability_state == "failed"
    assert result.files.outputs.stdout.availability_message == "publisher lost"
    assert result.files.outputs.captured_at is None
    assert destination.read_bytes() == b"old local output"
    assert manager.store.get(record.id) == result
