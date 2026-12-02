"""Blocking application work must not hold up unrelated async operations."""

from tests._helpers import execution_configuration, configured_run

import asyncio
import sys
from threading import Event

import pytest

from kkrunner import ExecutionSpec, MemoryRunStore, RunFileState, RunManager, RunState
from kkrunner.backends import DirectBackend, SupervisedBackend

@pytest.mark.parametrize("stage", ["reservation", "preprocess", "validate", "process", "files", "acknowledgement"])
def test_blocking_work_isolated_from_unrelated_execution(tmp_path, monkeypatch, stage):
    from concurrent.futures import ThreadPoolExecutor
    from kkrunner import RunStore
    from kkrunner.runs.records import RunRecord

    reserving = stage == "reservation"
    prelaunch = stage in ("reservation", "preprocess", "validate")
    acknowledging = stage == "acknowledgement"
    manager = RunManager(RunStore(tmp_path / "history") if stage in ("files", "acknowledgement") else MemoryRunStore())
    client = execution_configuration(SupervisedBackend if acknowledging else DirectBackend)
    if acknowledging:
        monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    entered, release = Event(), Event()

    def pause(*args):
        entered.set()
        assert release.wait(10)
        return args[0] if args else None

    source = tmp_path / "input"
    source.write_text("data")
    options = {
        "reservation": {"preprocess": lambda: pytest.fail("Cancelled reservation reached preprocessing")},
        "preprocess": {"preprocess": pause},
        "process": {"process_result": pause},
    }.get(stage, {})
    first = configured_run(client, ExecutionSpec.from_declarations(
        (sys.executable, "-c", "print('first')"), directory=tmp_path,
        input_file=source, output_file="first.out"), tracked=manager, **options)
    second = configured_run(client, ExecutionSpec.from_declarations(
        (sys.executable, "-c", "print('second')"), directory=tmp_path,
        output_file="second.out"), tracked=manager if acknowledging else False)
    if acknowledging:
        from kkrunner.targets import LocalTarget
        original_call = LocalTarget.call
        def acknowledge(target, operation, *args, **kwargs):
            if operation.method == "acknowledge":
                run = first if args[0] == first.backend_id else second
                saved = manager.store.get(run.id)
                assert saved.file_state == RunFileState.DONE and saved.execution.backend_id == args[0]
                owner = manager.store.observation_lock(saved)
                assert owner.acquire(blocking=False)
                owner.release()
                if run is first:
                    pause()
            return original_call(target, operation, *args, **kwargs)
        monkeypatch.setattr(LocalTarget, "call", acknowledge)
    if stage == "files":
        update = RunRecord.update_files

        def publish(record, **fields):
            if record.id == first.id and fields.get("file_state") == RunFileState.DONE:
                pause()
            return update(record, **fields)

        monkeypatch.setattr(RunRecord, "update_files", publish)

    if reserving:
        attempting = Event()
        publish, reserve = first._record_native, manager.reserve

        def slow_cancel(status, **kwargs):
            if status.state == RunState.CANCELLED:
                pause()
            return publish(status, **kwargs)

        def reserve_attempt(*args, **kwargs):
            attempting.set()
            return reserve(*args, **kwargs)

        monkeypatch.setattr(first, "_record_native", slow_cancel)
        monkeypatch.setattr(manager, "reserve", reserve_attempt)

    with ThreadPoolExecutor(max_workers=3) as pool:
        cancellation = pool.submit(first.cancel) if reserving else None
        owner = None
        try:
            if reserving:
                assert entered.wait(5)
            task = pool.submit(first.run, validate_inputs=pause if stage == "validate" else None)
            assert (attempting if reserving else entered).wait(5)
            if not reserving and not acknowledging:
                owner = manager.store.observation_lock(first.record)
                assert not owner.acquire(blocking=False)
            assert pool.submit(second.run).result(timeout=5).return_code == 0
            if acknowledging:
                assert manager.store.get(second.id).file_state == RunFileState.DONE
                assert not task.done()
            if prelaunch and not reserving:
                assert first.state is RunState.NEW
            if not reserving and (prelaunch or stage == "process"):
                pool.submit(first.cancel).result(timeout=5)
            if prelaunch and not reserving:
                assert first.state is RunState.CANCELLED
                assert first.file_state is RunFileState.PREPROCESSING
                assert source.read_text() == "data"
            assert not task.done()
            if owner is not None:
                assert not owner.acquire(blocking=False)
        finally:
            release.set()
        if cancellation is not None:
            assert cancellation.result(timeout=5) is None
        if prelaunch:
            with pytest.raises(asyncio.CancelledError):
                task.result(timeout=5)
        else:
            assert task.result(timeout=5).return_code == 0
    record = manager.store.get(first.id)
    assert first.record == record
    assert record.state == (RunState.CANCELLED if prelaunch else RunState.FINISHED)
    assert record.file_state == (RunFileState.POSTPROCESSED if stage == "process" else RunFileState.DONE)
    assert not record.is_active
    assert (tmp_path / "second.out").read_text() == "second\n"
    if prelaunch:
        assert first.backend_id is None
        assert source.read_text() == "data"
        assert not (tmp_path / "first.out").exists()
    else:
        assert (tmp_path / "first.out").read_text() == "first\n"
        assert first.result.return_code == 0
        assert first.exception is None
    if owner is not None:
        assert owner.acquire(blocking=False)
        owner.release()
