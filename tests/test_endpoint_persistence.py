"""Target/backend persistence and reconstruction without application adapters."""

from kkrunner.files import FileManifest, FileMapping

from tests._helpers import execution_configuration
from kkrunner.runs.records import RunRecord

from ._helpers import save_snapshot

from kkrunner import RunState, RunFileState, RunStore
from kkrunner.backends import PsijBackend, SupervisedBackend
from kkrunner.backends.config import BackendConfig
from kkrunner.targets import LocalTarget, SshTarget
from kkrunner.runs.manager import RunManager


def test_endpoint_transport_host():
    local = execution_configuration(target=LocalTarget())
    remote = execution_configuration(target=SshTarget("cluster"))
    assert local.target.host is None
    assert remote.target.host == "cluster"
    assert remote.target == SshTarget("cluster", python_command=("python3",))
    assert remote.target != SshTarget("cluster.example.org")
    assert local.target != remote.target


def test_run_store_roundtrips_transport_and_backend_independently(tmp_path):
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    transport = SshTarget("cluster", options=("-v",), compression="zstd")
    backend = BackendConfig("psij", {"executor_name": "slurm"})
    record = RunRecord.new(store=manager.store,
        directory=tmp_path, target=transport, backend=backend, remote_directory="/work",
        files=FileManifest(mapping=FileMapping(tmp_path, "/work")),
        metadata={"example": {"task": "DOS", "dataset": "case"}},
        processing_required=True,
    )
    store.save(record)
    loaded = store.get(record.id)
    assert loaded.execution.target == transport
    assert loaded.execution.backend == backend
    assert isinstance(loaded.execution.target, SshTarget)


def test_record_reconstructs_local_supervised_configuration_after_restart(tmp_path):
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = RunRecord.new(store=manager.store,
        directory=tmp_path, target=LocalTarget(), backend=BackendConfig("kkrunner"),
        metadata={"example": {"task": "DOS"}}, processing_required=True,
    )
    store.save(record)
    execution = RunManager(store).store.get(record.id).execution
    assert execution.target == LocalTarget()
    assert execution.backend.implementation is SupervisedBackend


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


def test_reconstructs_equivalent_ssh_execution_metadata(tmp_path):
    transport = SshTarget("cluster", options=("-p", "2222"), compression="zstd")
    backend = BackendConfig("psij", {"executor_name": "slurm", "url": "local://slurm"})
    record = RunRecord.new(directory=tmp_path, target=transport, backend=backend, remote_directory="/work",
                           files=FileManifest(mapping=FileMapping(tmp_path, "/work")))
    first = record.execution
    second = RunRecord.from_dict(record.to_dict()).execution
    assert first.target == second.target
    assert first.backend == second.backend
    assert first.target == transport
    assert first.target.options == ("-p", "2222")
    assert first.target.compression == "zstd"
    assert first.backend.implementation is PsijBackend
    assert dict(first.backend.options) == {"executor_name": "slurm", "url": "local://slurm"}


def test_default_psij_configuration_survives_record_reconstruction(tmp_path):
    live = execution_configuration(PsijBackend, target=SshTarget("cluster"))
    record = RunRecord.new(directory=tmp_path, target=live.target, backend=live.backend, remote_directory="/work",
                           files=FileManifest(mapping=FileMapping(tmp_path, "/work")))
    restored = RunRecord.from_dict(record.to_dict()).execution
    assert live.backend.name == "psij"
    assert live.backend == BackendConfig("psij", {"executor_name": "slurm"})
    assert restored.backend.implementation is PsijBackend
    assert restored.target == live.target
    assert dict(restored.backend.options) == {"executor_name": "slurm", "url": None}
