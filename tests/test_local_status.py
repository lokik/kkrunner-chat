"""Process backend status and recoverable submission identity."""

from tests._helpers import execution_configuration
from kkrunner.client.backend_execution import status_executions

from kkrunner.files import OutputDeclarations
from kkrunner.targets import LocalTarget
from kkrunner.backends.config import BackendConfig
import sys

import pytest

from kkrunner import RunState
from kkrunner.backends import SupervisedBackend
from kkrunner.remote.handles import encode_handle
from kkrunner.backends.implementations.supervised import backend as process_operations
from kkrunner.files import FileEntry, FileManifest
from kkrunner.runs import ExecutionMetadata, FailurePhase, WorkingDirectory


def test_disappeared_local_process_is_unknown(monkeypatch, tmp_path):
    executor = execution_configuration(SupervisedBackend)
    identity = process_operations.ProcessIdentity(
        12345, 0, "linux-ticks", "00000000-0000-0000-0000-000000000001",
    ) if sys.platform.startswith("linux") else process_operations.ProcessIdentity(12345, 0, "epoch")
    handle = encode_handle({
        "kind": "kkrunner",
        "identity": identity.to_dict(),
        "receipt_id": "a" * 32,
        "socket_path": str(tmp_path / "socket"),
    })
    execution = ExecutionMetadata(
        executor.target, WorkingDirectory(str(tmp_path)), handle, backend=executor.backend,
    )
    monkeypatch.setattr(process_operations.mailbox, "read_state", lambda receipt_id: None)

    def absent(cls, pid):
        assert pid == identity.pid
        return None

    monkeypatch.setattr(process_operations.ProcessIdentity, "read", classmethod(absent))
    (status,) = status_executions(execution)
    assert status.state == RunState.UNKNOWN
    assert status.return_code is None
    assert status.file_error == "Supervisor exited without an available output receipt"


def test_lost_is_not_a_run_state():
    with pytest.raises(ValueError):
        RunState("lost")


@pytest.mark.parametrize(
    "state, phase, stream_state",
    [
        (RunState.RUNNING, None, None),
        (RunState.UNKNOWN, None, None),
        (RunState.FINISHED, None, "available"),
        (RunState.CANCELLED, None, "available"),
        (RunState.FAILED, FailurePhase.EXECUTION, "available"),
        (RunState.FAILED, FailurePhase.LAUNCH, "skipped"),
        (RunState.FAILED, FailurePhase.OUTPUT, "failed"),
    ],
)
def test_local_status_preserves_native_facts_and_projects_stream_availability(
    monkeypatch, tmp_path, state, phase, stream_state,
):
    output = tmp_path / "run.out"
    output.write_bytes(b"partial output")
    files = FileManifest(outputs=OutputDeclarations(stdout=FileEntry(local_path=str(output), availability_state="pending")))
    facts = {
        "state": state.value,
        "return_code": 0 if state == RunState.FINISHED else 7,
        "error": "backend message",
        "failure_phase": None if phase is None else phase.value,
    }
    backend_id = "opaque-backend-reference"
    monkeypatch.setattr(
        process_operations,
        "_status_for_identity",
        lambda identity: facts if identity == backend_id else pytest.fail("Unexpected backend identity"),
    )
    endpoint = execution_configuration(SupervisedBackend)
    queried = status_executions(
        ExecutionMetadata(LocalTarget(), WorkingDirectory(str(tmp_path)), backend_id, backend=BackendConfig("kkrunner")),
    )[0]
    from kkrunner.files.availability import local_manifest
    projected = local_manifest(files, queried) if state.is_terminal else None
    assert queried.state == state
    assert queried.return_code == facts["return_code"]
    assert queried.message == "backend message"
    assert queried.failure_phase == phase
    if stream_state is None:
        assert files.outputs.stdout.availability_state == "pending"
    else:
        assert projected.outputs.stdout.availability_state == stream_state
        assert files.outputs.stdout.availability_state == "pending"
