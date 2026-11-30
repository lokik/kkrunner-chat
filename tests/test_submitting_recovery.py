import asyncio

import pytest

from kkrunner import RunState, RunStore
from kkrunner.backends import DirectBackend, SupervisedBackend
from kkrunner.backends.contracts import UnsupportedCapability
from kkrunner.client import ExecutionClient
from kkrunner.files import FileEntry, FileManifest
from kkrunner.runs import DuplicateSubmissionError
from kkrunner.execution import ExecutionStatus
from kkrunner.runs.manager import RunManager

from ._helpers import use_test_client


class _RecoveringExecutor(ExecutionClient):
    def __init__(self, recovered):
        super().__init__(SupervisedBackend)
        self.recovered = recovered
        self.recovery_calls = []

    async def acknowledge_submission_async(self, execution):
        pass

    async def status_async(self, *executions):
        return tuple(
            ExecutionStatus(RunState.QUEUED)
            for item in executions
        )

    async def recover_submission_async(self, execution, *, submitted_at=None):
        self.recovery_calls.append((execution.submission_key, execution, submitted_at))
        if isinstance(self.recovered, Exception):
            raise self.recovered
        if self.recovered is None:
            return None
        return dict(remote_id=self.recovered, directory=execution.directory.target,
                    output_file=None, error_file=None)


def _record(manager, client, tmp_path):
    return manager.new_record(
        directory=tmp_path, target=client.target, backend=client.backend,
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
    recovery = asyncio.run(client.recover_submission_async(record.execution))
    assert recovery is None


@pytest.mark.parametrize("reply", [{}, {"remote_id": ""}, {"remote_id": True}])
def test_malformed_receipt_does_not_confirm_submission(tmp_path, monkeypatch, reply):
    client = ExecutionClient(SupervisedBackend)
    record = _record(RunManager(), client, tmp_path)

    async def recover(*args, **kwargs):
        return reply

    monkeypatch.setattr(client, "_invoke", recover)
    with pytest.raises(RuntimeError, match="no valid remote_id"):
        asyncio.run(client.recover_submission_async(record.execution))


def test_unsupported_recovery_uses_existing_capability_error(tmp_path, monkeypatch):
    client = ExecutionClient(SupervisedBackend)
    record = _record(RunManager(), client, tmp_path)

    async def recover(*args, **kwargs):
        raise NotImplementedError("scheduler cannot recover")

    monkeypatch.setattr(client, "_invoke", recover)
    with pytest.raises(UnsupportedCapability, match="scheduler cannot recover"):
        asyncio.run(client.recover_submission_async(record.execution))


@pytest.mark.parametrize(
    "recovered, expected_state, expected_backend",
    [
        ("existing-job", RunState.QUEUED, "existing-job"),
        (UnsupportedCapability("unsupported"), RunState.UNKNOWN, None),
        (None, RunState.SUBMITTING, None),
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
    client = _RecoveringExecutor(None)
    manager = RunManager(RunStore(tmp_path / "runs"))
    peer = RunManager(RunStore(tmp_path / "runs"))
    use_test_client(peer, client)
    record = _record(manager, client, tmp_path)
    with manager.store.observation_lock(record):
        reserved = manager.reserve(record)
        assert peer.refresh((reserved,)) == (reserved,)
        assert client.recovery_calls == []

    assert peer.refresh((reserved,)) == (reserved,)
    client.recovered = "late-job"
    recovered, = peer.refresh((reserved,))
    assert recovered.execution.backend_id == "late-job"
    assert recovered.state == RunState.QUEUED
    assert len(client.recovery_calls) == 2


def test_recovered_identity_survives_failed_status_query(tmp_path, monkeypatch):
    client = _RecoveringExecutor("late-job")
    manager = RunManager(RunStore(tmp_path / "runs"))
    use_test_client(manager, client)
    reserved = manager.reserve(_record(manager, client, tmp_path))

    async def fail_status(*executions):
        saved = manager.store.get(reserved.id)
        assert saved.execution.backend_id == "late-job"
        raise ConnectionError("status unavailable")

    monkeypatch.setattr(client, "status_async", fail_status)
    with pytest.raises(ConnectionError, match="status unavailable"):
        manager.refresh((reserved,))
    saved = manager.store.get(reserved.id)
    assert saved.execution.backend_id == "late-job"
    owner = manager.store.observation_lock(saved)
    assert owner.acquire(blocking=False)
    owner.release()


@pytest.mark.parametrize("backend,key,message", [
    (DirectBackend, "submission-key", "The selected backend has no submission recovery"),
    (DirectBackend, None, "The selected backend has no submission recovery"),
    (SupervisedBackend, None, "No saved submission key"),
])
def test_unavailable_recovery_is_not_a_missing_receipt(tmp_path, monkeypatch, backend, key, message):
    client = ExecutionClient(backend)
    manager = RunManager(RunStore(tmp_path / "runs"))
    use_test_client(manager, client)
    record = manager.reserve(manager.new_record(
        directory=tmp_path, target=client.target, backend=client.backend,
        submission_key=key,
    ))

    async def unexpected(*args, **kwargs):
        pytest.fail("Recovery is unavailable; no backend operation should run")

    monkeypatch.setattr(client, "_invoke", unexpected)
    with pytest.raises(UnsupportedCapability, match=message):
        asyncio.run(client.recover_submission_async(record.execution))
    recovered, = manager.refresh((record,))
    assert recovered.state == RunState.UNKNOWN
    assert recovered.message == message
    assert recovered.execution.backend_id is None
    assert recovered.is_active
    assert manager.store.get(record.id) == recovered
