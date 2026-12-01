"""History I/O must not monopolize an asyncio loop or abandon file ownership."""


from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
import pytest

from kkrunner import MemoryRunStore, RunManager, RunStore, RunState, RunFileState
from kkrunner.execution import ExecutionStatus
from tests._helpers import save_snapshot


@pytest.mark.parametrize("memory", [False, True])
def test_history_lookup_respects_ownership_and_releases_it_on_interrupt(tmp_path, monkeypatch, memory):
    store = MemoryRunStore() if memory else RunStore(tmp_path / "history")
    manager = RunManager(store)
    record = store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    owner = store.observation_lock(record)
    original = store.get
    reads = []

    def get(run_id):
        reads.append(run_id)
        return original(run_id)

    monkeypatch.setattr(store, "get", get)
    assert owner.acquire(blocking=False)
    try:
        with manager._try_file_ownership(record, read_busy=False) as observed:
            assert observed == (None, None)
        with pytest.raises(RuntimeError, match="A live client owns"):
            with manager._try_file_ownership(record, required=True):
                pytest.fail("Busy files must not be acquired")
        assert reads == []
        with manager._try_file_ownership(record) as observed:
            assert observed == (record, None)
        assert reads == [record.id]
        busy = ValueError("custom ownership error")
        with pytest.raises(ValueError) as raised:
            with manager._try_file_ownership(record, required=True, busy_error=busy):
                pytest.fail("Busy files must not be acquired")
        assert raised.value is busy
    finally:
        owner.release()

    with manager._try_file_ownership(record, required=True) as (latest, acquired):
        assert latest == record
        assert acquired is not None
        assert not owner.acquire(blocking=False)

    def interrupted_read(run_id):
        assert not owner.acquire(blocking=False)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(store, "get", interrupted_read)
        with pytest.raises(KeyboardInterrupt):
            with manager._try_file_ownership(record, required=True):
                pytest.fail("Interrupted lookup must not enter the ownership scope")
    assert owner.acquire(blocking=False)
    owner.release()


@pytest.mark.parametrize("memory", [False, True])
def test_explicit_history_edits_require_ownership_and_forget_does_not_preread(
    tmp_path, monkeypatch, memory,
):
    from kkrunner.runs import manager as history

    store = MemoryRunStore() if memory else RunStore(tmp_path / "history")
    manager = RunManager(store)
    record = reserve_submitting(manager, RunRecord.new(store=manager.store, directory=tmp_path))
    owner = store.observation_lock(record)
    original = history.resolve_record
    reads = []

    def resolve(*args):
        reads.append(args[0])
        return original(*args)

    monkeypatch.setattr(history, "resolve_record", resolve)
    assert owner.acquire(blocking=False)
    try:
        with pytest.raises(RuntimeError, match="A live client owns"):
            manager.mark_failed(record.id)
        with pytest.raises(RuntimeError, match="A live client owns"):
            manager.forget(record.id, force=True)
        assert reads == []
    finally:
        owner.release()

    failed = manager.mark_failed(record.id)
    assert failed.file_state == RunFileState.FAILED
    assert reads == [record.id]
    assert manager.forget(record.id, force=True) == failed
    assert reads == [record.id]
    assert owner.acquire(blocking=False)
    owner.release()


@pytest.mark.parametrize("owned", [False, True])
def test_history_cancel_publishes_file_failure_only_without_live_owner(tmp_path, monkeypatch, owned):
    from kkrunner.client import backend_execution
    from kkrunner.execution import FailurePhase

    store = MemoryRunStore()
    manager = RunManager(store)
    record = store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                           execution=record.execution.submitted("native-job"))

    def cancel(*args, **kwargs):
        return ExecutionStatus(RunState.CANCELLED, return_code=-15, file_error="publication failed")

    monkeypatch.setattr(backend_execution, "cancel_native", cancel)
    owner = store.observation_lock(record)
    if owned:
        assert owner.acquire(blocking=False)
    try:
        cancelled = manager.cancel(record.id)
        assert cancelled.state == RunState.CANCELLED
        assert cancelled.return_code == -15
        assert cancelled.file_failure_phase == FailurePhase.OUTPUT
        assert cancelled.file_message == "publication failed"
        assert cancelled.file_state == (RunFileState.DISCOVERING if owned else RunFileState.FAILED)
        assert store.get(record.id) == cancelled
    finally:
        if owned:
            owner.release()
    assert owner.acquire(blocking=False)
    owner.release()


@pytest.mark.parametrize("memory", [False, True])
def test_sync_cancel_terminal_history_never_enters_client_loop(tmp_path, monkeypatch, memory):
    from threading import get_ident

    store = MemoryRunStore() if memory else RunStore(tmp_path / "history")
    manager = RunManager(store)
    record = store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    current = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    caller = get_ident()
    get = store.get
    reads = []

    def read(run_id):
        assert get_ident() == caller
        reads.append(run_id)
        return get(run_id)

    monkeypatch.setattr(store, "get", read)
    monkeypatch.setattr("kkrunner.support.client_loop._client_loop",
                        lambda *a, **k: pytest.fail("Terminal cancellation needs no event loop"))
    assert manager.cancel(record) == current
    assert reads == [record.id]


def test_sync_cancel_resolves_once_and_publishes_on_caller_thread(tmp_path, monkeypatch):
    from threading import get_ident
    from kkrunner.client import backend_execution

    store = MemoryRunStore()
    manager = RunManager(store)
    record = store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                           execution=record.execution.submitted("native-job"))
    caller = get_ident()
    get = store.get
    reads = []

    update = store.update
    writes = []

    def publish(*args, **kwargs):
        assert get_ident() == caller
        writes.append(True)
        return update(*args, **kwargs)

    monkeypatch.setattr(store, "update", publish)
    monkeypatch.setattr("kkrunner.support.client_loop._client_loop",
                        lambda *a, **k: pytest.fail("Cancellation needs no event loop"))

    def read(run_id):
        reads.append((run_id, get_ident()))
        return get(run_id)

    def cancel(execution):
        assert get_ident() == caller
        assert execution.backend_id == "native-job"
        assert reads == [(record.id, caller)]
        return ExecutionStatus(RunState.CANCELLED, return_code=-15, output_pending=True)

    monkeypatch.setattr(store, "get", read)
    monkeypatch.setattr(backend_execution, "cancel_native", cancel)
    result = manager.cancel(record.id)
    assert result.state == RunState.CANCELLED
    assert result.file_state == RunFileState.WAITING
    assert writes
    assert get(record.id) == result
