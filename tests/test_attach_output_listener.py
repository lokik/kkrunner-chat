"""Output listeners on reopened jobs must be installed before observation."""

from tests._helpers import open_job_parts, drive_native

import asyncio
from dataclasses import replace

import pytest

from kkrunner import RunState, RunStore
from kkrunner.backends import PsijBackend, SupervisedBackend
from kkrunner.execution import ExecutionStatus
from kkrunner.backends.config import BackendConfig
from kkrunner.client import ExecutionClient
from kkrunner.client.backend_execution import ManagedExecution
from kkrunner.files import FileEntry, FileManifest
from kkrunner.runs.manager import RunManager
from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory


def _client_and_metadata(tmp_path, monkeypatch, backend_type=SupervisedBackend):
    client = ExecutionClient(backend_type)
    backend_id = "test-backend-id"
    execution = ExecutionMetadata(
        client.target, WorkingDirectory(str(tmp_path)),
        backend_id, backend=client.backend,
    )
    files = FileManifest(stdout=FileEntry(local_path=str(tmp_path / "run.out")))

    async def status(name, *args, **kwargs):
        if name == "status":
            assert args == (backend_id,)
            return {"state": "running", "return_code": None}
        if name in ("acknowledge", "acknowledge_submission"):
            return {"acknowledged": True}
        raise AssertionError(f"Unexpected backend operation: {name}")

    monkeypatch.setattr(client, "_invoke", status)
    return client, execution, files


@pytest.fixture
def replay_observer(monkeypatch):
    async def observe(self, backend_id, on_output, *, output_requested=None):
        on_output(b"replayed output\n", "out")
        await asyncio.sleep(0)
        return ExecutionStatus(RunState.FINISHED, return_code=0), None

    monkeypatch.setattr(ManagedExecution, "observe", observe)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_manager_attach_forwards_initial_output_listener(tmp_path, monkeypatch, replay_observer, asynchronous):
    client, execution, files = _client_and_metadata(tmp_path, monkeypatch)
    (tmp_path / "run.out").write_bytes(b"replayed output\n")
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.new_record(
        directory=tmp_path, backend=client.backend,
        target=client.target, files=files,
    )
    manager.store.save(replace(
        record, state=RunState.RUNNING,
        execution=record.execution.submitted(execution.backend_id),
    ))
    output = []
    options = dict(client=client, output_listener=lambda text, kind: output.append((text, kind)))
    if asynchronous:
        original = client._invoke

        async def exercise():
            loop = asyncio.get_running_loop()

            async def invoke(*args, **kwargs):
                assert asyncio.get_running_loop() is loop
                return await original(*args, **kwargs)

            monkeypatch.setattr(client, "_invoke", invoke)
            runner = await manager.attach_async(record, **options)
            assert output == []
            return await runner.wait_async()

        result = asyncio.run(exercise())
    else:
        runner = manager.attach(record, **options)
        assert output == []
        result = runner.wait()
    assert result.return_code == 0
    assert output == [("replayed output\n", "out")]


@pytest.mark.parametrize("backend_type", [SupervisedBackend, PsijBackend])
def test_attach_listener_is_installed_before_monitor(tmp_path, monkeypatch, replay_observer, backend_type):
    client, execution, files = _client_and_metadata(tmp_path, monkeypatch, backend_type)
    events = []
    part_job, part_files = asyncio.run(open_job_parts(client, 
        execution, files, output_listener=lambda text, kind: events.append((text, kind)),
    ))
    try:
        part_job.configure_observation(**part_files.observation())
        assert drive_native(part_job).return_code == 0
        assert events == [("replayed output\n", "out")]
    finally:
        part_files.close()


@pytest.mark.parametrize("backend_type", [SupervisedBackend, PsijBackend])
def test_attach_can_defer_monitor_start(tmp_path, monkeypatch, replay_observer, backend_type):
    client, execution, files = _client_and_metadata(tmp_path, monkeypatch, backend_type)
    events = []
    part_job, part_files = asyncio.run(open_job_parts(client, 
        execution, files, output_listener=lambda text, kind: events.append((text, kind)),
    ))
    try:
        assert not part_job.observing
        assert events == []
        part_job.configure_observation(**part_files.observation())
        assert drive_native(part_job).return_code == 0
        assert events == [("replayed output\n", "out")]
    finally:
        part_files.close()


def test_failed_attachment_releases_observation_ownership(tmp_path, monkeypatch, replay_observer):
    client, execution, files = _client_and_metadata(tmp_path, monkeypatch)
    (tmp_path / "run.out").write_bytes(b"replayed output\n")
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.new_record(
        directory=tmp_path, backend=client.backend,
        target=client.target, files=files,
    )
    manager.store.save(replace(
        record, state=RunState.RUNNING,
        execution=record.execution.submitted(execution.backend_id),
    ))
    with pytest.raises(TypeError, match="owned_resources"):
        manager.attach(record, client=client, owned_resources=object())

    # A rejected Run constructor must not prevent another attachment.
    runner = manager.attach(record, client=client)
    assert runner.wait().return_code == 0
    assert (tmp_path / "run.out").read_bytes() == b"replayed output\n"
