"""Target/backend persistence and reconstruction without application adapters."""

import pytest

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


@pytest.mark.parametrize("kind", ["local-supervised", "ssh-psij", "ssh-default-psij"])
def test_restart_reconstructs_target_and_backend_independently(tmp_path, kind):
    store = RunStore(tmp_path / "runs")
    if kind == "local-supervised":
        transport, backend = LocalTarget(), BackendConfig("kkrunner")
        remote = None
    else:
        remote = "/work"
        transport = SshTarget("cluster", options=("-p", "2222"), compression="zstd")
        backend = (BackendConfig("psij", {"executor_name": "slurm", "url": "local://slurm"})
                   if kind == "ssh-psij" else execution_configuration(PsijBackend).backend)
    files = FileManifest(mapping=FileMapping(tmp_path, remote)) if remote else FileManifest()
    record = store.save(RunRecord.new(
        directory=tmp_path, target=transport, backend=backend, remote_directory=remote, files=files,
        metadata={"example": {"task": "DOS", "dataset": "case"}}, processing_required=True,
    ))
    for restored in (RunRecord.from_dict(record.to_dict()), RunStore(store.directory).get(record.id)):
        execution = restored.execution
        assert execution.target == transport and type(execution.target) is type(transport)
        assert execution.backend == backend
        assert execution.backend.implementation is (SupervisedBackend if remote is None else PsijBackend)
        assert restored.metadata == record.metadata
        if remote:
            assert execution.target.options == ("-p", "2222")
            assert execution.target.compression == "zstd"
            assert dict(execution.backend.options) == {
                "executor_name": "slurm", "url": "local://slurm" if kind == "ssh-psij" else None,
            }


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

