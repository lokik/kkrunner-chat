"""Durable persistent job management after client GUI restart."""

from dataclasses import replace

import pytest

from ._helpers import save_snapshot

from kkrunner import RunFileState
from kkrunner import RunManager, RunState, RunStore
from kkrunner.backends import BackendConfig
from kkrunner.backends.contracts import UnsupportedCapability
from kkrunner.client import ExecutionClient, LocalTarget
from kkrunner.runs import ActiveRunDeletionError
from kkrunner.execution import ExecutionStatus


def stored(manager, directory, *, state=RunState.UNKNOWN, backend="kkrunner"):
    record = manager.store.save(manager.new_record(
        directory=directory, backend=BackendConfig(backend),
        target=LocalTarget(), metadata={"test": {"task": "SCF"}},
    ))
    return save_snapshot(
        record, state=state, file_state=RunFileState.DONE if state.is_terminal else RunFileState.WAITING,
        execution=record.execution.submitted("opaque-42"),
    )


@pytest.mark.parametrize("state", [RunState.RUNNING, RunState.CANCELLED])
def test_cancel_unknown_preserves_native_reply_without_client(tmp_path, monkeypatch, state):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = stored(manager, tmp_path)
    seen = []

    async def invoke(target, operation, identity):
        seen.append((target, operation.method, identity))
        return {"state": state.value, "return_code": None}

    monkeypatch.setattr(LocalTarget, "call_async", invoke)
    monkeypatch.setattr(manager, "client_for", lambda _: pytest.fail("No client is needed"))
    latest = manager.cancel(record.id)
    assert seen == [(record.execution.target, "cancel", "opaque-42")]
    assert latest.state == state
    assert manager.store.get(record.id).state == state


def test_cancel_async_uses_callers_loop_and_persists_backend_reply(tmp_path, monkeypatch):
    import asyncio

    manager = RunManager(RunStore(tmp_path / "runs"))
    client = ExecutionClient("kkrunner")
    record = stored(manager, tmp_path)
    operations = []

    async def exercise():
        loop = asyncio.get_running_loop()

        async def invoke(target, operation, identity):
            assert target == client.target
            assert asyncio.get_running_loop() is loop
            assert identity == record.execution.backend_id
            operations.append(operation.method)
            assert operation.method == "cancel"
            return {"state": "cancelled", "return_code": None}

        monkeypatch.setattr(type(client.target), "call_async", invoke)
        return await manager.cancel_async(record)

    assert asyncio.run(exercise()).state == RunState.CANCELLED
    assert manager.store.get(record.id).state == RunState.CANCELLED
    assert operations == ["cancel"]
    assert manager.store.get(record.id).file_state == RunFileState.DISCOVERING


def test_cancellation_connection_error_preserves_unknown(tmp_path, monkeypatch):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = stored(manager, tmp_path)
    async def unavailable(target, operation, identity):
        raise ConnectionError("ssh unavailable")
    monkeypatch.setattr(LocalTarget, "call_async", unavailable)
    with pytest.raises(ConnectionError, match="ssh unavailable"):
        manager.cancel(record.id)
    assert manager.store.get(record.id) == record



@pytest.mark.parametrize("file_state", [RunFileState.WAITING, RunFileState.DISCOVERING, RunFileState.COLLECTING, RunFileState.POSTPROCESSING])
def test_cancel_after_native_exit_does_not_contact_backend(tmp_path, monkeypatch, file_state):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = stored(manager, tmp_path, state=RunState.FINISHED)
    record = manager.store.update(record, lambda current: replace(current, file_state=file_state))
    async def unexpected(*args, **kwargs):
        pytest.fail("Native execution has already ended")
    monkeypatch.setattr(LocalTarget, "call_async", unexpected)
    assert manager.cancel(record.id) == record
    assert manager.store.get(record.id) == record


@pytest.mark.parametrize("entrypoint", ["manager", "client", "binding"])
def test_direct_job_cannot_cancel_after_restart(tmp_path, entrypoint):

    manager = RunManager(RunStore(tmp_path / "runs"))
    record = stored(manager, tmp_path, backend="direct")
    with pytest.raises(UnsupportedCapability, match="cannot cancel"):
        if entrypoint == "manager":
            manager.cancel(record.id)
        elif entrypoint == "client":
            ExecutionClient("direct").cancel(record.execution)
        else:
            import asyncio
            from kkrunner.client.backend_execution import ExecutionBinding

            client = ExecutionClient("direct")
            binding = ExecutionBinding(client.backend, client.target)
            asyncio.run(binding.cancel(record.execution.backend_id, detached=record.detached))
    assert manager.store.get(record.id) == record


def test_forget_unknown_requires_force_and_does_not_delete_output(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = stored(manager, tmp_path)
    result_file = tmp_path / "answer.out"
    result_file.write_text("keep")
    with pytest.raises(ActiveRunDeletionError, match="force=True"):
        manager.forget(record.id)
    assert manager.store.get(record.id) == record
    assert manager.forget(record.id, force=True) == record
    assert result_file.read_text() == "keep"
    with pytest.raises(FileNotFoundError):
        manager.store.get(record.id)
    assert manager.store.runs() == ()


def test_forget_terminal_without_force(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = stored(manager, tmp_path, state=RunState.FINISHED)
    assert manager.forget(record.id) == record


def test_stale_monitor_cannot_restore_forgotten_record(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = stored(manager, tmp_path)
    manager.forget(record.id, force=True)
    separate_store = RunStore(manager.store.directory)
    with pytest.raises(FileNotFoundError):
        separate_store.update(record, lambda latest: replace(
            latest, state=RunState.FINISHED,
        ))
    with pytest.raises(FileNotFoundError):
        manager.complete(record, ExecutionStatus(RunState.FINISHED))
    with pytest.raises(FileNotFoundError):
        record.update_native(ExecutionStatus(RunState.FINISHED))
    assert separate_store.runs() == ()
    assert not (separate_store.directory / ".forgotten").exists()


def test_endpoint_cancel_uses_existing_backend_operation(tmp_path, monkeypatch):
    client = ExecutionClient(backend="kkrunner", target=LocalTarget())
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.new_record(
        directory=tmp_path, backend=BackendConfig("kkrunner"),
        target=LocalTarget(),
    )
    record = replace(record, execution=record.execution.submitted("opaque-42"))
    calls = []
    async def invoke(target, operation, *args, **kwargs):
        assert target == client.target
        calls.append((operation.method, args))
        return {"state": "cancelled", "return_code": 130}
    monkeypatch.setattr(type(client.target), "call_async", invoke)
    status = client.cancel(record.execution)
    assert calls == [("cancel", ("opaque-42",))]
    assert status.state == RunState.CANCELLED
