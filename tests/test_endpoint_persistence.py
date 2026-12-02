"""Target/backend persistence and reconstruction without application adapters."""

from kkrunner.files import FileManifest, FileMapping

from kkrunner.runs.records import RunRecord

from ._helpers import save_snapshot

from kkrunner import RunState, RunFileState, RunStore
from kkrunner.backends.config import BackendConfig
from kkrunner.targets import SshTarget
from kkrunner.runs.manager import RunManager


def test_restart_reconstructs_remote_execution_configuration(tmp_path):
    store = RunStore(tmp_path / "runs")
    target = SshTarget("cluster", options=("-p", "2222"), compression="zstd",
                       python_command=("python3.12",))
    backend = BackendConfig("psij", {"executor_name": "slurm", "url": "local://slurm"})
    record = store.save(RunRecord.new(
        directory=tmp_path, target=target, backend=backend, remote_directory="/work",
        files=FileManifest(mapping=FileMapping(tmp_path, "/work")),
        metadata={"example": {"task": "DOS", "dataset": "case"}}, processing_required=True,
    ))
    restored = RunStore(store.directory).get(record.id)
    assert restored.execution.target == target
    assert restored.execution.backend == backend
    assert restored.metadata == record.metadata


def test_attach_uses_persisted_configuration_without_client(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "runs")
    transport = SshTarget("cluster")
    backend = BackendConfig("kkrunner")
    manager = RunManager(store)
    record = RunRecord.new(store=manager.store,
        directory=tmp_path, target=transport, backend=backend, remote_directory="/remote/job",
        files=FileManifest(mapping=FileMapping(tmp_path, "/remote/job")),
        metadata={"example": {"task": "DOS"}}, processing_required=True,
    )
    store.save(record)
    record = save_snapshot(
        record, state=RunState.QUEUED, file_state=RunFileState.WAITING,
        execution=record.execution.submitted("native-job-42"),
    )

    openings = []

    def query(target, operation, identities):
        assert operation.method == "status"
        assert identities == ["native-job-42"]
        openings.append(target)
        return [{"state": "running"}]

    monkeypatch.setattr(SshTarget, "call", query)
    restarted = RunManager(store)
    attached = restarted.attach(record.id, process_result=lambda outcome: outcome)
    try:
        assert attached.record.execution.target == transport
        assert attached.record.execution.backend == backend
        assert attached.record == record
        assert attached.backend_id == "native-job-42"
        assert openings == []
        lock = store.observation_lock(record)
        assert lock.acquire(blocking=False)
        lock.release()
        assert attached.refresh() == RunState.RUNNING
        assert openings == [transport]
        assert attached.record.execution.target is openings[0]
    finally:
        attached.close()
    assert lock.acquire(blocking=False)
    lock.release()

