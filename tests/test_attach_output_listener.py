"""Output listeners on reopened jobs must be installed before observation."""

from kkrunner.runs.records import RunRecord
from tests._helpers import execution_configuration

from kkrunner.files import OutputFiles

import asyncio
from dataclasses import replace

import pytest

from kkrunner import RunFileState, RunState, RunStore
from kkrunner.backends import PsijBackend, SupervisedBackend
from kkrunner.execution import ExecutionStatus
from kkrunner.backends.config import BackendConfig

from kkrunner import Run
from kkrunner.files import FileEntry, FileManifest
from kkrunner.runs.manager import RunManager
from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory


def _client_and_metadata(tmp_path, monkeypatch, backend_type=SupervisedBackend):
    client = execution_configuration(backend_type)
    backend_id = "test-backend-id"
    execution = ExecutionMetadata(
        client.target, WorkingDirectory(str(tmp_path)),
        backend_id, backend=client.backend,
    )
    files = FileManifest(outputs=OutputFiles(declarations=(FileEntry(local_path=str(tmp_path / "run.out")),), stdout_index=0))

    def status(identities):
        assert identities == [backend_id]
        return [{"state": "running", "return_code": None}]

    monkeypatch.setattr(backend_type, "status", staticmethod(status))
    monkeypatch.setattr("kkrunner.client.backend_execution.acknowledge_native",
                        lambda execution, operation: True)
    return client, execution, files


@pytest.fixture
def replay_observer(monkeypatch):
    async def observe(self, record, *, follow_options=None):
        self._output_observers.emit_bytes(b"replayed output\n", "out")
        await asyncio.sleep(0)
        return ExecutionStatus(RunState.FINISHED, return_code=0), None, None

    monkeypatch.setattr(Run, "_observe_native", observe)


@pytest.mark.parametrize("backend_type", [SupervisedBackend, PsijBackend])
def test_manager_attach_forwards_initial_output_listener(tmp_path, monkeypatch, replay_observer, backend_type):
    client, execution, files = _client_and_metadata(tmp_path, monkeypatch, backend_type)
    (tmp_path / "run.out").write_bytes(b"replayed output\n")
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = RunRecord.new(store=manager.store,
        directory=tmp_path, backend=client.backend,
        target=client.target, files=files,
    )
    manager.store.save(replace(
        record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
        execution=record.execution.submitted(execution.backend_id),
    ))
    output = []
    options = dict(output_listener=lambda text, kind: output.append((text, kind)))
    def unexpected_loop(*args, **kwargs):
        pytest.fail("Local attachment must not start a client loop")

    with monkeypatch.context() as patch:
        patch.setattr("kkrunner.client.backend_execution.run_on_client_loop_sync", unexpected_loop)
        patch.setattr("kkrunner.runs.run.wait_on_client_loop", unexpected_loop)
        patch.setattr(backend_type, "status", staticmethod(unexpected_loop))
        runner = manager.attach(record, **options)
        assert runner.record == manager.store.get(record.id)
    assert output == []
    result = runner.wait()
    assert result.return_code == 0
    assert output == [("replayed output\n", "out")]


def test_failed_attachment_does_not_claim_observation_ownership(tmp_path, monkeypatch, replay_observer):
    client, execution, files = _client_and_metadata(tmp_path, monkeypatch)
    (tmp_path / "run.out").write_bytes(b"replayed output\n")
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = RunRecord.new(store=manager.store,
        directory=tmp_path, backend=client.backend,
        target=client.target, files=files,
    )
    manager.store.save(replace(
        record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
        execution=record.execution.submitted(execution.backend_id),
    ))
    # The record does not permit application processing. Attachment does
    # not claim file ownership, even when construction fails.
    with pytest.raises(ValueError, match="processing"):
        manager.attach(record, process_result=lambda outcome: outcome)

    lock = manager.store.observation_lock(record)
    assert lock.acquire(blocking=False)
    lock.release()
    runner = manager.attach(record)
    assert runner.wait().return_code == 0
    assert (tmp_path / "run.out").read_bytes() == b"replayed output\n"
