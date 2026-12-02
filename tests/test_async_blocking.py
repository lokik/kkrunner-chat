"""Blocking application work must not hold up unrelated async operations."""

from tests._helpers import execution_configuration, configured_run

import asyncio
import sys
from threading import Event

import pytest

from kkrunner import ExecutionSpec, MemoryRunStore, RunFileState, RunManager, RunState
from kkrunner.backends import DirectBackend

@pytest.mark.parametrize("stage, durable", [
    ("preprocess", False), ("submitted", False), ("process", False),
    ("completion", False), ("files", True), ("files", False),
    ("capture", False), ("accepted", False), ("terminal", False),
    ("input", False), ("discovery", False), ("output", False),
])
def test_blocking_work_isolated_from_unrelated_execution(tmp_path, monkeypatch, caplog, stage, durable):
    from concurrent.futures import ThreadPoolExecutor
    from kkrunner import RunStore
    from kkrunner.files import availability
    from kkrunner.runs import run as run_module
    from kkrunner.runs.records import RunRecord

    manager = RunManager(RunStore(tmp_path / "history") if durable else MemoryRunStore())
    client = execution_configuration(DirectBackend)
    entered, release = Event(), Event()

    def pause(*args):
        entered.set()
        assert release.wait(10)
        if stage == "completion":
            raise ValueError("callback failed")
        return args[0] if args else None

    source = tmp_path / "input"
    source.write_text("data")
    options = {
        "preprocess": {"preprocess": pause},
        "process": {"process_result": pause},
        "completion": {"callback": pause},
    }.get(stage, {})
    first = configured_run(client, ExecutionSpec.from_declarations(
        (sys.executable, "-c", "print('first')"), directory=tmp_path,
        input_file=source, output_file="first.out"), tracked=manager, **options)
    second = configured_run(client, ExecutionSpec.from_declarations(
        (sys.executable, "-c", "print('second')"), directory=tmp_path,
        output_file="second.out"))
    if stage == "files":
        update = RunRecord.update_files

        def publish(record, **fields):
            if record.id == first.id and fields.get("file_state") == RunFileState.DONE:
                pause()
            return update(record, **fields)

        monkeypatch.setattr(RunRecord, "update_files", publish)
    elif stage == "capture":
        capture = run_module.captured_outcome

        def outcome(record):
            if record.id == first.id:
                pause()
            return capture(record)

        monkeypatch.setattr(run_module, "captured_outcome", outcome)
    elif stage in ("accepted", "terminal"):
        update = RunRecord.update_native

        def publish(record, status, **fields):
            accepted = fields.get("backend_id") is not None
            if record.id == first.id and (accepted if stage == "accepted" else
                                          status.state.is_terminal and not accepted):
                pause()
            return update(record, status, **fields)

        monkeypatch.setattr(RunRecord, "update_native", publish)
    elif stage in ("input", "discovery", "output"):
        name = {"input": "snapshot_paths", "discovery": "local_manifest",
                "output": "snapshot_result_files"}[stage]
        original = getattr(availability, name)

        def observe(*args, **kwargs):
            if not entered.is_set():
                pause()
            return original(*args, **kwargs)

        monkeypatch.setattr(availability, name, observe)

    with ThreadPoolExecutor(max_workers=2) as pool:
        task = pool.submit(first.run, **({"on_submitted": pause} if stage == "submitted" else {}))
        owner = None
        try:
            assert entered.wait(5)
            if stage in ("preprocess", "process", "files", "capture"):
                owner = manager.store.observation_lock(first.record)
                assert not owner.acquire(blocking=False)
            if stage in ("accepted", "terminal"):
                first.stop_observation()
            assert pool.submit(second.run).result(timeout=5).return_code == 0
            if stage in ("preprocess", "process"):
                pool.submit(first.cancel).result(timeout=5)
            assert not task.done()
            if owner is not None:
                assert not owner.acquire(blocking=False)
        finally:
            release.set()
        if stage == "preprocess":
            with pytest.raises(asyncio.CancelledError):
                task.result(timeout=5)
        else:
            assert task.result(timeout=5).return_code == 0
    record = manager.store.get(first.id)
    assert record.state == (RunState.CANCELLED if stage == "preprocess" else RunState.FINISHED)
    assert record.file_state == (RunFileState.POSTPROCESSED if stage == "process" else RunFileState.DONE)
    assert not record.is_active
    assert (tmp_path / "second.out").read_text() == "second\n"
    if stage == "preprocess":
        assert first.backend_id is None
        assert not (tmp_path / "first.out").exists()
    else:
        assert (tmp_path / "first.out").read_text() == "first\n"
        assert first.result.return_code == 0
        assert first.exception is None
    if stage == "completion":
        assert "Completion observer failed" in caplog.text
    if owner is not None:
        assert owner.acquire(blocking=False)
        owner.release()


@pytest.mark.parametrize("memory", [False, True])
def test_cancel_during_reservation_adopts_committed_record(tmp_path, monkeypatch, memory):
    from kkrunner import RunStore, RunState

    manager = RunManager(MemoryRunStore() if memory else RunStore(tmp_path / "history"))
    entered, release = Event(), Event()
    original = manager.store.save

    def save(record):
        saved = original(record)
        entered.set()
        assert release.wait(10)
        return saved

    def preprocess():
        pytest.fail("A cancelled reservation must not enter preprocessing")

    monkeypatch.setattr(manager.store, "save", save)
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec.from_declarations(
            (sys.executable, "-c", "print('unexpected')"),directory=tmp_path, output_file="out"),
        tracked=manager, preprocess=preprocess,
    )

    async def scenario():
        task = asyncio.create_task(asyncio.to_thread(run.run))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            await asyncio.to_thread(run.cancel)
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        record = manager.store.get(run.id)
        assert not record.is_active
        assert record.execution.backend_id is None
        assert record.state == RunState.CANCELLED
        assert run.record == record
        assert run.record.store is manager.store
        assert not (tmp_path / "out").exists()
        owner = manager.store.observation_lock(record)
        assert owner.acquire(blocking=False)
        owner.release()

    asyncio.run(scenario())


@pytest.mark.parametrize("memory", [False, True])
def test_queued_cancel_during_submission_commit_does_not_block_other_run(tmp_path, monkeypatch, memory):
    from kkrunner import RunState, RunStore

    manager = RunManager(MemoryRunStore() if memory else RunStore(tmp_path / "history"))
    client = execution_configuration(DirectBackend)
    first = configured_run(client, 
        ExecutionSpec.from_declarations(
            (sys.executable, "-c", "import time; time.sleep(20)"),directory=tmp_path, output_file="first.out"),
        tracked=manager,
    )
    second = configured_run(client, 
        ExecutionSpec.from_declarations(
            (sys.executable, "-c", "print('second')"),directory=tmp_path, output_file="second.out"),
    )
    entered, release = Event(), Event()
    original = first._begin_native_submission

    def begin(prelaunch=None):
        with first._lock:
            entered.set()
            assert release.wait(10)
            original(prelaunch)

    monkeypatch.setattr(first, "_begin_native_submission", begin)

    async def scenario():
        task = asyncio.create_task(asyncio.to_thread(first.run))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            cancellation = asyncio.create_task(asyncio.to_thread(first.cancel))
            async def registered():
                while first._cancel_future is None:
                    await asyncio.sleep(0)
            await asyncio.wait_for(registered(), 5)
            assert not cancellation.done()
            assert not task.done()
            assert (await asyncio.wait_for(asyncio.to_thread(second.run), 5)).return_code == 0
            assert not (tmp_path / "first.out").exists()
        finally:
            release.set()
        await asyncio.wait_for(task, 5)
        await asyncio.wait_for(cancellation, 5)
        record = manager.store.get(first.id)
        assert record.state == RunState.CANCELLED
        assert not record.is_active
        assert record.execution.backend_id is not None
        assert record == first.record
        owner = manager.store.observation_lock(record)
        assert owner.acquire(blocking=False)
        owner.release()

    asyncio.run(scenario())


def test_tracked_submission_does_not_wait_on_record_lock_in_client_loop(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from kkrunner import RunState
    from kkrunner.support.client_loop import run_on_client_loop_sync

    manager = RunManager(MemoryRunStore())
    client = execution_configuration(DirectBackend)
    run = configured_run(client, 
        ExecutionSpec.from_declarations(
            (sys.executable, "-c", "print('unexpected')"),directory=tmp_path, output_file="cancelled.out"),
        tracked=manager,
        preprocess=lambda: pytest.fail("A cancelled reservation must not enter preprocessing"),
    )
    entered, release, reserving = Event(), Event(), Event()
    publish = run._record_native
    reserve = manager.reserve

    def slow_cancel(status, **kwargs):
        if status.state == RunState.CANCELLED:
            entered.set()
            assert release.wait(10)
        return publish(status, **kwargs)

    def reserve_attempt(*args, **kwargs):
        reserving.set()
        return reserve(*args, **kwargs)

    monkeypatch.setattr(run, "_record_native", slow_cancel)
    monkeypatch.setattr(manager, "reserve", reserve_attempt)

    async def ping():
        return True

    async def scenario():
        task = asyncio.create_task(asyncio.to_thread(run.run))
        try:
            assert await asyncio.to_thread(reserving.wait, 5)
            assert await asyncio.wait_for(asyncio.to_thread(run_on_client_loop_sync, ping), 3)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)

    with ThreadPoolExecutor(max_workers=1) as pool:
        cancellation = pool.submit(run.cancel)
        try:
            assert entered.wait(5)
            asyncio.run(scenario())
        finally:
            release.set()
        assert cancellation.result(timeout=5) is None
    assert run.state == RunState.CANCELLED
    assert run.record == manager.store.get(run.id)
    assert not run.record.is_active
    assert run.backend_id is None


def test_wait_history_lookup_does_not_block_shared_loop(tmp_path, monkeypatch):
    from kkrunner import RunStore
    from kkrunner.support.client_loop import run_on_client_loop_sync

    manager = RunManager(RunStore(tmp_path / "history"))
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec.from_declarations(
            (sys.executable, "-c", "print('done')"),directory=tmp_path, output_file="out"),
        tracked=manager, detached=True,
    )
    run.submit()
    owner = manager.store.observation_lock(run.record)
    entered, release = Event(), Event()
    get = manager.store.get

    def slow_get(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return get(*args, **kwargs)

    async def ping():
        return True

    async def scenario():
        task = asyncio.create_task(asyncio.to_thread(run.wait))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert not owner.acquire(blocking=False)
            assert await asyncio.wait_for(asyncio.to_thread(run_on_client_loop_sync, ping), 3)
            assert not task.done()
        finally:
            release.set()
        result = await asyncio.wait_for(task, 5)
        assert result.state == RunState.FINISHED
        assert result.return_code is None  # Detached Direct cannot recover the exit code.
        assert owner.acquire(blocking=False)
        owner.release()

    with monkeypatch.context() as patch:
        patch.setattr(manager.store, "get", slow_get)
        asyncio.run(scenario())
    assert run.result.return_code is None
    assert run.state == RunState.FINISHED
    assert (tmp_path / "out").read_text() == "done\n"
