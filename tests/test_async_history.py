"""History I/O must not monopolize an asyncio loop or abandon file ownership."""

from kkrunner import FilePlan
import asyncio
from functools import partial
from threading import Event

import pytest

from kkrunner import MemoryRunStore, RunManager, RunStore, RunState, RunFileState
from kkrunner.execution import ExecutionStatus
from tests._helpers import save_snapshot


def test_refresh_history_scan_does_not_block_loop(monkeypatch):
    manager = RunManager(MemoryRunStore())
    entered, release = Event(), Event()
    original = manager.store.runs

    def scan(**kwargs):
        entered.set()
        assert release.wait(10)
        return original(**kwargs)

    monkeypatch.setattr(manager.store, "runs", scan)

    async def scenario():
        task = asyncio.create_task(manager.refresh_async())
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert not task.done()
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)

    asyncio.run(scenario())


@pytest.mark.parametrize("memory", [False, True])
def test_cancelled_history_lookup_releases_acquired_file_ownership(tmp_path, monkeypatch, memory):
    store = MemoryRunStore() if memory else RunStore(tmp_path / "history")
    manager = RunManager(store)
    record = manager.store.save(manager.new_record(directory=tmp_path))
    owner = store.observation_lock(record)
    entered, release = Event(), Event()
    original = store.get

    def get(run_id):
        entered.set()
        assert release.wait(10)
        return original(run_id)

    monkeypatch.setattr(store, "get", get)

    async def scenario():
        task = asyncio.create_task(manager.collect_files_async(record))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert not owner.acquire(blocking=False)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert owner.acquire(blocking=False)
        owner.release()

    asyncio.run(scenario())


def test_native_cancellation_publication_finishes_before_async_waiter_returns(tmp_path, monkeypatch):
    from kkrunner.client import backend_execution

    store = MemoryRunStore()
    manager = RunManager(store)
    record = store.save(manager.new_record(directory=tmp_path))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                           execution=record.execution.submitted("native-job"))
    entered, release = Event(), Event()
    original = store.update

    def update(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)

    async def cancel(*args, **kwargs):
        return ExecutionStatus(RunState.CANCELLED, return_code=-15, output_pending=True)

    monkeypatch.setattr(store, "update", update)
    monkeypatch.setattr(backend_execution, "cancel_native_async", cancel)

    async def scenario():
        task = asyncio.create_task(manager.cancel_async(record))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert not task.done()
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert store.get(record.id).state == RunState.CANCELLED
        assert store.get(record.id).file_state == RunFileState.WAITING

    asyncio.run(scenario())


def test_reservation_recovery_wait_does_not_block_loop(tmp_path, monkeypatch):
    manager = RunManager(MemoryRunStore())
    record = manager.new_record(directory=tmp_path)
    entered, release = Event(), Event()
    original = manager.store.save

    def save(value):
        entered.set()
        assert release.wait(10)
        return original(value)

    monkeypatch.setattr(manager.store, "save", save)

    async def scenario():
        task = asyncio.create_task(manager._reserve_recovering(
            partial(manager.reserve, record, preprocessing=True),
        ))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert not task.done()
        finally:
            release.set()
        saved = await asyncio.wait_for(task, 5)
        assert saved == manager.store.get(record.id)

    asyncio.run(scenario())


def test_cancelled_conflict_check_does_not_start_recovery(tmp_path, monkeypatch):
    from kkrunner import ExecutionSpec
    from kkrunner.files import FileManifest

    manager = RunManager(MemoryRunStore())
    files = FileManifest.from_plan(ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path, output_file="out")).file_plan)
    manager.reserve(manager.new_record(directory=tmp_path, files=files), preprocessing=True)
    record = manager.new_record(directory=tmp_path, files=files)
    entered, release = Event(), Event()
    original = manager._check_conflicts

    def check(*args):
        entered.set()
        assert release.wait(10)
        return original(*args)

    async def recover(*args, **kwargs):
        pytest.fail("A cancelled conflict check must not start recovery")

    monkeypatch.setattr(manager, "_check_conflicts", check)
    monkeypatch.setattr(manager, "refresh_async", recover)

    async def scenario():
        task = asyncio.create_task(manager._reserve_recovering(
            partial(manager.reserve, record, preprocessing=True),
        ))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        with pytest.raises(FileNotFoundError):
            manager.store.get(record.id)

    asyncio.run(scenario())


@pytest.mark.parametrize("memory", [False, True])
def test_busy_history_ownership_does_not_read_unless_requested(tmp_path, monkeypatch, memory):
    store = MemoryRunStore() if memory else RunStore(tmp_path / "history")
    manager = RunManager(store)
    record = store.save(manager.new_record(directory=tmp_path))
    owner = store.observation_lock(record)
    original = store.get
    reads = []

    def get(run_id):
        reads.append(run_id)
        return original(run_id)

    monkeypatch.setattr(store, "get", get)
    assert owner.acquire(blocking=False)
    try:
        assert manager._read_file_ownership(record, read_busy=False) == (None, None)
        with pytest.raises(RuntimeError, match="A live client owns"):
            manager._read_file_ownership(record, required=True)
        assert reads == []
        latest, acquired = manager._read_file_ownership(record)
        assert latest == record
        assert acquired is None
        assert reads == [record.id]
        busy = ValueError("custom ownership error")
        with pytest.raises(ValueError) as raised:
            manager._claim_client_files(record, busy_error=busy)
        assert raised.value is busy
    finally:
        owner.release()

    latest, acquired = manager._read_file_ownership(record, required=True)
    try:
        assert latest == record
        assert acquired is not None
        assert not owner.acquire(blocking=False)
    finally:
        acquired.release()
    assert owner.acquire(blocking=False)
    owner.release()


@pytest.mark.parametrize("memory", [False, True])
def test_explicit_history_edits_require_ownership_and_forget_does_not_preread(
    tmp_path, monkeypatch, memory,
):
    from kkrunner.runs import manager as history

    store = MemoryRunStore() if memory else RunStore(tmp_path / "history")
    manager = RunManager(store)
    record = manager.reserve(manager.new_record(directory=tmp_path))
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
    record = store.save(manager.new_record(directory=tmp_path))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                           execution=record.execution.submitted("native-job"))

    async def cancel(*args, **kwargs):
        return ExecutionStatus(RunState.CANCELLED, return_code=-15, file_error="publication failed")

    monkeypatch.setattr(backend_execution, "cancel_native_async", cancel)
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
    record = store.save(manager.new_record(directory=tmp_path))
    current = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    caller = get_ident()
    get = store.get
    reads = []

    def read(run_id):
        assert get_ident() == caller
        reads.append(run_id)
        return get(run_id)

    monkeypatch.setattr(store, "get", read)
    monkeypatch.setattr("kkrunner.runs.manager.run_on_client_loop_sync",
                        lambda *a, **k: pytest.fail("Terminal cancellation needs no event loop"))
    assert manager.cancel(record) == current
    assert reads == [record.id]


def test_sync_cancel_resolves_once_before_native_client_loop(tmp_path, monkeypatch):
    from threading import get_ident
    from kkrunner.client import backend_execution
    from kkrunner.support.client_loop import run_on_client_loop_sync

    store = MemoryRunStore()
    manager = RunManager(store)
    record = store.save(manager.new_record(directory=tmp_path))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                           execution=record.execution.submitted("native-job"))
    caller = get_ident()
    get = store.get
    reads = []

    async def get_loop():
        return asyncio.get_running_loop()

    shared = run_on_client_loop_sync(get_loop)

    def read(run_id):
        reads.append((run_id, get_ident()))
        return get(run_id)

    async def cancel(backend, target, backend_id):
        assert asyncio.get_running_loop() is shared
        assert backend_id == "native-job"
        assert reads == [(record.id, caller)]
        return ExecutionStatus(RunState.CANCELLED, return_code=-15, output_pending=True)

    monkeypatch.setattr(store, "get", read)
    monkeypatch.setattr(backend_execution, "cancel_native_async", cancel)
    result = manager.cancel(record.id)
    assert result.state == RunState.CANCELLED
    assert result.file_state == RunFileState.WAITING
    assert get(record.id) == result
