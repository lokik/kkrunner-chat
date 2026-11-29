import asyncio

import pytest

from kkrunner import RunState, RunStore
from kkrunner.backends import SupervisedBackend
from kkrunner.backends.contracts import JobRef, RecoveryResult
from kkrunner.client import ExecutionClient
from kkrunner.files import FileEntry, FileManifest
from kkrunner.runs import DuplicateSubmissionError, RunStatus
from kkrunner.runs.manager import RunManager

from ._helpers import use_test_client


class _RecoveringExecutor(ExecutionClient):
    def __init__(self, recovered):
        super().__init__(SupervisedBackend)
        self.recovered = recovered
        self.recovery_calls = []

    async def acknowledge_submission_async(self, key, execution):
        pass

    async def status_async(self, *executions):
        return tuple(
            RunStatus(RunState.QUEUED, backend_id=item.backend_id)
            for item in executions
        )

    async def recover_submission_async(self, key, execution, *, submitted_at=None):
        self.recovery_calls.append((key, execution, submitted_at))
        return self.recovered


def _record(manager, client, tmp_path):
    return manager.new_record(
        directory=tmp_path, target=client.target, backend=client.backend_config,
        files=FileManifest(stdout=FileEntry(str(tmp_path / "shared.out"))),
        submission_key="submission-key",
    )


def test_missing_receipt_is_indeterminate(tmp_path, monkeypatch):
    client = ExecutionClient(SupervisedBackend)
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = _record(manager, client, tmp_path)

    async def no_receipt(name, *args, **kwargs):
        assert name == "recover"
        return None

    monkeypatch.setattr(client, "_invoke", no_receipt)
    recovery = client.recover_submission(record.execution.submission_key, record.execution)
    assert recovery == RecoveryResult.indeterminate("Remote submission receipt was not found")


@pytest.mark.parametrize(
    "recovered, expected_state, expected_backend",
    [
        (RecoveryResult.found(JobRef("kkrunner", "existing-job")), RunState.QUEUED, "existing-job"),
        (RecoveryResult.unsupported(), RunState.UNKNOWN, None),
        (RecoveryResult.indeterminate(), RunState.SUBMITTING, None),
    ],
)
def test_unresolved_or_recovered_submission_keeps_duplicate_protection(
    tmp_path, recovered, expected_state, expected_backend
):
    client = _RecoveringExecutor(recovered)
    manager = RunManager(RunStore(tmp_path / "runs"))
    use_test_client(manager, client)
    uncertain = manager.reserve(_record(manager, client, tmp_path))
    replacement = _record(manager, client, tmp_path)

    with pytest.raises(DuplicateSubmissionError):
        asyncio.run(manager.reserve_async(replacement, recover_conflicts=True))

    stored = manager.store.get(uncertain.id)
    assert stored.state == expected_state
    assert stored.execution.backend_id == expected_backend
    assert client.recovery_calls == [
        (uncertain.execution.submission_key, uncertain.execution, uncertain.updated_at)
    ]


def test_recovery_waits_for_owner_not_elapsed_time(tmp_path):
    client = _RecoveringExecutor(RecoveryResult.indeterminate())
    manager = RunManager(RunStore(tmp_path / "runs"))
    peer = RunManager(RunStore(tmp_path / "runs"))
    use_test_client(peer, client)
    record = _record(manager, client, tmp_path)
    with manager.store.observation_lock(record):
        reserved = manager.reserve(record)
        assert peer.recover_submitting(reserved) == reserved
        assert client.recovery_calls == []

    assert peer.recover_submitting(reserved) == reserved
    client.recovered = RecoveryResult.found(JobRef("kkrunner", "late-job"))
    recovered = peer.recover_submitting(reserved)
    assert recovered.execution.backend_id == "late-job"
    assert recovered.state == RunState.QUEUED
    assert len(client.recovery_calls) == 2
