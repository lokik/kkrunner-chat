"""Blocking application work must not hold up unrelated async operations."""

from kkrunner import FilePlan
import asyncio
import sys
from contextvars import ContextVar
from threading import Event

import pytest

from kkrunner import ExecutionSpec, MemoryRunStore, RunFileState, RunManager
from kkrunner.backends import DirectBackend
from kkrunner.client import ExecutionClient
from kkrunner.support.async_utils import run_blocking


def test_blocking_worker_retains_context_and_drains_repeated_cancellation():
    value = ContextVar("value")
    entered, release = Event(), Event()

    def work():
        assert value.get() == "request"
        entered.set()
        assert release.wait(5)

    async def scenario():
        value.set("request")
        task = asyncio.create_task(run_blocking(work))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)

    asyncio.run(scenario())


@pytest.mark.parametrize("stage", ["preprocess", "validate", "submitted", "process", "complete"])
def test_slow_callback_does_not_block_another_run(tmp_path, stage):
    entered, release = Event(), Event()

    def slow(*args):
        entered.set()
        assert release.wait(10)
        return args[0] if args else None

    client = ExecutionClient(DirectBackend)
    options = {
        "preprocess": {"preprocess": slow},
        "process": {"process_result": slow},
        "complete": {"callback": slow},
    }.get(stage, {})
    kwargs = {
        "validate": {"validate_inputs": slow},
        "submitted": {"on_submitted": slow},
    }.get(stage, {})
    first = client.create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print('first')"),
            file_plan=FilePlan(directory=tmp_path, output_file="first.out"),
        ),
        **options,
    )
    second = client.create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print('second')"),
            file_plan=FilePlan(directory=tmp_path, output_file="second.out"),
        ),
    )

    async def scenario():
        task = asyncio.create_task(first.run_async(**kwargs))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            result = await asyncio.wait_for(second.run_async(), 5)
            assert result.return_code == 0
            assert not task.done()
            assert not release.is_set()
        finally:
            release.set()
            await asyncio.wait_for(task, 5)

    asyncio.run(scenario())


@pytest.mark.parametrize("stage", ["preprocess", "process"])
def test_cancelled_async_run_keeps_file_ownership_until_callback_returns(tmp_path, stage):
    entered, release = Event(), Event()
    manager = RunManager(MemoryRunStore())

    def work(*args):
        entered.set()
        assert release.wait(10)
        return args[0] if args else None

    spec = ExecutionSpec(
        (sys.executable, "-c", "print('result')"),
        file_plan=FilePlan(directory=tmp_path, output_file="out"),
    )
    run = ExecutionClient(DirectBackend).create_run(
        spec, tracked=manager,
        **({"preprocess": work} if stage == "preprocess" else {"process_result": work}),
    )

    async def scenario():
        task = asyncio.create_task(run.run_async())
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            owner = manager.store.observation_lock(run.record)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            assert not owner.acquire(blocking=False)
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert owner.acquire(blocking=False)
        owner.release()
        record = manager.store.get(run.id)
        if stage == "process":
            assert record.file_state == RunFileState.POSTPROCESSED
            assert run.result.return_code == 0
        else:
            assert record.file_state == RunFileState.FAILED
            assert run.backend_id is None

    asyncio.run(scenario())


def test_cancelled_result_capture_preserves_completed_files(tmp_path, monkeypatch):
    from kkrunner.runs import run as run_module

    entered, release = Event(), Event()
    original = run_module.captured_outcome

    def capture(*args):
        entered.set()
        assert release.wait(10)
        return original(*args)

    monkeypatch.setattr(run_module, "captured_outcome", capture)
    manager = RunManager(MemoryRunStore())
    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print('result')"),
            file_plan=FilePlan(directory=tmp_path, output_file="out"),
        ),
        tracked=manager,
    )

    async def scenario():
        task = asyncio.create_task(run.run_async())
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert manager.store.get(run.id).file_state == RunFileState.DONE
        assert run.result.return_code == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("explicit_cancel", [False, True])
def test_cancel_during_reservation_adopts_committed_record(tmp_path, monkeypatch, memory, explicit_cancel):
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
    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print('unexpected')"),
            file_plan=FilePlan(directory=tmp_path, output_file="out"),
        ),
        tracked=manager, preprocess=preprocess,
    )

    async def scenario():
        task = asyncio.create_task(run.run_async())
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            if explicit_cancel:
                await asyncio.wrap_future(run.cancel())
            else:
                task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        record = manager.store.get(run.id)
        assert not record.is_active
        assert record.execution.backend_id is None
        assert record.state == (RunState.CANCELLED if explicit_cancel else RunState.NEW)
        assert run.record == record
        assert run.record.store is manager.store
        assert not (tmp_path / "out").exists()
        owner = manager.store.observation_lock(record)
        assert owner.acquire(blocking=False)
        owner.release()

    asyncio.run(scenario())


@pytest.mark.parametrize("memory", [False, True])
def test_slow_terminal_commit_does_not_block_another_run(tmp_path, monkeypatch, memory):
    from kkrunner import RunStore

    manager = RunManager(MemoryRunStore() if memory else RunStore(tmp_path / "history"))
    client = ExecutionClient(DirectBackend)
    first = client.create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print('first')"),
            file_plan=FilePlan(directory=tmp_path, output_file="first.out"),
        ),
        tracked=manager,
    )
    second = client.create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print('second')"),
            file_plan=FilePlan(directory=tmp_path, output_file="second.out"),
        ),
    )
    entered, release = Event(), Event()
    original = first._set_file_state

    def publish(file_state, **fields):
        if file_state == RunFileState.DONE:
            entered.set()
            assert release.wait(10)
        return original(file_state, **fields)

    monkeypatch.setattr(first, "_set_file_state", publish)

    async def scenario():
        task = asyncio.create_task(first.run_async())
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            owner = manager.store.observation_lock(first.record)
            assert not owner.acquire(blocking=False)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            assert (await asyncio.wait_for(second.run_async(), 5)).return_code == 0
            assert not owner.acquire(blocking=False)
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert manager.store.get(first.id).file_state == RunFileState.DONE
        assert first.result.return_code == 0
        assert owner.acquire(blocking=False)
        owner.release()

    asyncio.run(scenario())


@pytest.mark.parametrize("stage", ["accepted", "terminal"])
def test_slow_native_commit_does_not_block_control_or_another_run(tmp_path, monkeypatch, stage):
    from kkrunner import RunState

    manager = RunManager(MemoryRunStore())
    client = ExecutionClient(DirectBackend)
    first = client.create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print('first')"),
            file_plan=FilePlan(directory=tmp_path, output_file="first.out"),
        ),
        tracked=manager,
    )
    second = client.create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print('second')"),
            file_plan=FilePlan(directory=tmp_path, output_file="second.out"),
        ),
    )
    entered, release = Event(), Event()
    original = first._record_native

    def publish(status, **kwargs):
        block = (kwargs.get("backend_id") is not None if stage == "accepted"
                 else status.state.is_terminal and kwargs.get("backend_id") is None)
        if block:
            with first._lock:
                entered.set()
                assert release.wait(10)
                return original(status, **kwargs)
        return original(status, **kwargs)

    monkeypatch.setattr(first, "_record_native", publish)

    async def scenario():
        task = asyncio.create_task(first.run_async())
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            first.stop_observation()
            assert (await asyncio.wait_for(second.run_async(), 5)).return_code == 0
            assert not task.done()
        finally:
            release.set()
        result = await asyncio.wait_for(task, 5)
        assert result.return_code == 0
        assert first.state == RunState.FINISHED

    asyncio.run(scenario())


@pytest.mark.parametrize("memory", [False, True])
def test_cancelled_submission_commit_does_not_launch_or_block_other_run(tmp_path, monkeypatch, memory):
    from kkrunner import RunState, RunStore

    manager = RunManager(MemoryRunStore() if memory else RunStore(tmp_path / "history"))
    client = ExecutionClient(DirectBackend)
    first = client.create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print('unexpected')"),
            file_plan=FilePlan(directory=tmp_path, output_file="first.out"),
        ),
        tracked=manager,
    )
    second = client.create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print('second')"),
            file_plan=FilePlan(directory=tmp_path, output_file="second.out"),
        ),
    )
    entered, release = Event(), Event()
    original = first._begin_native_submission

    def begin(prelaunch=None):
        with first._lock:
            entered.set()
            assert release.wait(10)
            original(prelaunch)

    async def unexpected(*args, **kwargs):
        pytest.fail("A cancelled submission boundary must not start a producer")

    monkeypatch.setattr(first, "_begin_native_submission", begin)
    monkeypatch.setattr(first._binding, "submit", unexpected)

    async def scenario():
        task = asyncio.create_task(first.run_async())
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            cancellation = first.cancel()
            assert not cancellation.done()
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            assert (await asyncio.wait_for(second.run_async(), 5)).return_code == 0
            assert not (tmp_path / "first.out").exists()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        await asyncio.wait_for(asyncio.wrap_future(cancellation), 5)
        record = manager.store.get(first.id)
        assert record.state == RunState.CANCELLED
        assert not record.is_active
        assert record.execution.backend_id is None
        assert not (tmp_path / "first.out").exists()
        assert record == first.record
        owner = manager.store.observation_lock(record)
        assert owner.acquire(blocking=False)
        owner.release()

    asyncio.run(scenario())


@pytest.mark.parametrize("stage", ["input", "discovery", "output"])
def test_slow_local_file_observation_keeps_independent_run_responsive(tmp_path, monkeypatch, stage):
    from kkrunner.files import availability

    manager = RunManager(MemoryRunStore())
    client = ExecutionClient(DirectBackend)
    source = tmp_path / "input"
    source.write_text("data")
    first = client.create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print('first')"),
            file_plan=FilePlan(directory=tmp_path, input_file=source, output_file="first.out"),
        ),
        tracked=manager,
    )
    second = client.create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print('second')"),
            file_plan=FilePlan(directory=tmp_path, output_file="second.out"),
        ),
    )
    entered, release = Event(), Event()
    name = {"input": "snapshot_paths", "discovery": "local_manifest",
            "output": "snapshot_result_files"}[stage]
    original = getattr(availability, name)

    def slow(*args, **kwargs):
        if not entered.is_set():
            entered.set()
            assert release.wait(10)
        return original(*args, **kwargs)

    monkeypatch.setattr(availability, name, slow)

    async def scenario():
        task = asyncio.create_task(first.run_async())
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert (await asyncio.wait_for(second.run_async(), 5)).return_code == 0
            assert not task.done()
        finally:
            release.set()
        assert (await asyncio.wait_for(task, 5)).return_code == 0
        assert first.file_state == RunFileState.DONE

    asyncio.run(scenario())


def test_tracked_submission_does_not_wait_on_record_lock_in_client_loop(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from kkrunner import RunState
    from kkrunner.support.client_loop import run_on_client_loop

    manager = RunManager(MemoryRunStore())
    client = ExecutionClient(DirectBackend)
    run = client.create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print('unexpected')"),
            file_plan=FilePlan(directory=tmp_path, output_file="cancelled.out"),
        ),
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
        task = asyncio.create_task(run.run_async())
        try:
            assert await asyncio.to_thread(reserving.wait, 5)
            assert await asyncio.wait_for(run_on_client_loop(ping), 3)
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
        cancellation.result(timeout=5).result(timeout=5)
    assert run.state == RunState.CANCELLED
    assert run.record == manager.store.get(run.id)
    assert not run.record.is_active
    assert run.backend_id is None


def test_wait_history_lookup_does_not_block_shared_loop(tmp_path, monkeypatch):
    from kkrunner import RunStore
    from kkrunner.support.client_loop import run_on_client_loop

    manager = RunManager(RunStore(tmp_path / "history"))
    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print('done')"),
            file_plan=FilePlan(directory=tmp_path, output_file="out"),
        ),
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
        task = asyncio.create_task(run.wait_async())
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert not owner.acquire(blocking=False)
            assert await asyncio.wait_for(run_on_client_loop(ping), 3)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert owner.acquire(blocking=False)
        owner.release()

    with monkeypatch.context() as patch:
        patch.setattr(manager.store, "get", slow_get)
        asyncio.run(scenario())
    # The interrupted setup never began observation or consumed the files.
    assert run.wait().return_code == 0
