"""Target/backend persistence and reconstruction without application adapters."""

from ._helpers import save_snapshot

from kkrunner import RunState, RunStore
from kkrunner.backends import PsijBackend, SupervisedBackend
from kkrunner.backends.config import BackendConfig
from kkrunner.execution import ExecutionStatus
from kkrunner.client import ExecutionClient, LocalTarget, SshTarget
from kkrunner.client.job import Job
from kkrunner.runs.manager import RunManager


def test_endpoint_transport_host():
    local = ExecutionClient(target=LocalTarget())
    remote = ExecutionClient(target=SshTarget("cluster"))
    assert local.target.host is None
    assert remote.target.host == "cluster"


def test_run_store_roundtrips_transport_and_backend_independently(tmp_path):
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    transport = SshTarget("cluster", options=("-v",), compression="zstd")
    backend = BackendConfig("psij", {"executor_name": "slurm"})
    record = manager.new_record(
        directory=tmp_path, target=transport, backend=backend,
        metadata={"example": {"task": "DOS", "dataset": "case"}},
        processing_required=True,
    )
    store.save(record)
    loaded = store.get(record.id)
    assert loaded.execution.target == transport
    assert loaded.execution.backend == backend
    assert isinstance(loaded.execution.target, SshTarget)


def test_manager_reconstructs_local_supervised_client_after_restart(tmp_path):
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = manager.new_record(
        directory=tmp_path, target=LocalTarget(), backend=BackendConfig("kkrunner"),
        metadata={"example": {"task": "DOS"}}, processing_required=True,
    )
    store.save(record)
    restarted = RunManager(store)
    client = restarted.client_for(store.get(record.id))
    assert isinstance(client, ExecutionClient)
    assert client.target == LocalTarget()
    assert isinstance(client.backend, SupervisedBackend)


def test_attach_reconstructs_client_and_passes_persisted_attachment(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "runs")
    transport = SshTarget("cluster")
    backend = BackendConfig("kkrunner")
    manager = RunManager(store)
    record = manager.new_record(
        directory=tmp_path, target=transport, backend=backend, remote_directory="/remote/job",
        metadata={"example": {"task": "DOS"}}, processing_required=True,
    )
    store.save(record)
    record = save_snapshot(
        record, state=RunState.RUNNING,
        execution=record.execution.submitted("native-job-42"),
    )

    openings = []

    async def fake_open(client, execution, manifest, *, callback=None, output_listener=None):
        openings.append((client, execution, manifest, callback, output_listener))
        from kkrunner.client.file_session import FileSession
        files = FileSession.from_attachment(client.target, execution, manifest)
        from kkrunner.client.backend_execution import bind_execution

        binding = bind_execution(
            client.backend, client.target,
            backend_id=execution.backend_id,
        )
        job = Job(binding, initial_status=ExecutionStatus(RunState.RUNNING))
        return job, files

    monkeypatch.setattr(ExecutionClient, "open_run_parts_async", fake_open)
    restarted = RunManager(store)
    attached = restarted.attach(record.id, process_result=lambda outcome: outcome)
    try:
        assert attached.client.target == transport
        assert attached.client.backend_config == backend
        assert attached.client is openings[0][0]
        assert openings[0][1:3] == (record.execution, record.files)
        assert openings[0][3:] == (None, None)
        assert attached.backend_id == "native-job-42"
        assert not attached._job.observing
    finally:
        attached.close()


def test_reconstructs_equivalent_ssh_clients_without_caching():
    transport = SshTarget("cluster", options=("-p", "2222"), compression="zstd")
    backend = BackendConfig("psij", {"executor_name": "slurm", "url": "local://slurm"})
    first = ExecutionClient.from_config(transport, backend)
    second = ExecutionClient.from_config(transport.to_dict(), {
        "name": backend.name, "options": dict(backend.options),
    })
    assert first is not second
    assert first.target == second.target
    assert first.backend_config == second.backend_config
    assert isinstance(first, ExecutionClient)
    assert first.target == transport
    assert first.target.options == ("-p", "2222")
    assert first.target.compression == "zstd"
    assert isinstance(first.backend, PsijBackend)
    assert dict(first.backend.options) == {"executor_name": "slurm", "url": "local://slurm"}


def test_default_psij_configuration_survives_client_reconstruction():
    live = ExecutionClient(PsijBackend, target=SshTarget("cluster"))
    restored = ExecutionClient.from_config(live.target.to_dict(), live.backend_config)
    assert live.backend_config.name == "psij"
    assert isinstance(restored, ExecutionClient)
    assert isinstance(restored.backend, PsijBackend)
    assert restored.target == live.target
    assert dict(restored.backend.options) == {"executor_name": "slurm", "url": None}
