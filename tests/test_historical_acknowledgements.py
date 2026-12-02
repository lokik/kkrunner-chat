from kkrunner.files import FileManifest
from kkrunner.files import FileMapping
from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from tests._helpers import execution_configuration, configured_run
from kkrunner.client.backend_execution import recover_submission, acknowledge_native


from ._helpers import save_snapshot

from kkrunner import RunFileState
"""Refreshing live runs must not contact backends for historical receipts."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from kkrunner import RunState, RunStore

from kkrunner.backends import SupervisedBackend
from kkrunner.execution import ExecutionStatus

from kkrunner.runs.manager import RunManager


@pytest.mark.parametrize("mode", ["active", "finished", "missing"])
def test_receipt_reconciliation_is_explicit_and_needs_no_history_scan(tmp_path, monkeypatch, mode):
    from threading import get_ident
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    client = execution_configuration(SupervisedBackend)
    record = store.save(RunRecord.new(store=store,
        directory=tmp_path, target=client.target, backend=client.backend, submission_key=None if mode == "missing" else "a" * 32,
    ))
    record = save_snapshot(record, state=RunState.RUNNING,
                           execution=record.execution.submitted("native-job"))
    if mode != "active":
        record = save_snapshot(record, state=RunState.FINISHED, return_code=0, file_state=RunFileState.DONE)

    caller, calls, acknowledged = get_ident(), [], []
    def invoke(target, operation, identity):
        assert get_ident() == caller
        calls.append(operation.method)
        if operation.method == "status":
            assert mode == "active" and identity == ["native-job"]
            return [{"state": "running"}]
        assert mode != "active" and operation.method == "acknowledge"
        assert identity == record.execution.backend_id
        if acknowledged:
            return False
        acknowledged.append(record.id)
        return True

    monkeypatch.setattr(type(client.target), "call", invoke)
    manager = RunManager(store)
    for _ in range(2):
        refreshed = manager.refresh()
        assert tuple(item.state for item in refreshed) == ((RunState.RUNNING,) if mode == "active" else ())
    assert calls == (["status", "status"] if mode == "active" else [])
    assert not acknowledged
    calls.clear()
    monkeypatch.setattr("kkrunner.support.client_loop._client_loop",
                        lambda *a, **k: pytest.fail("Explicit ACK must not enter the loop"))
    monkeypatch.setattr(store, "runs", lambda *a, **k: pytest.fail("Selected receipt needs no history scan"))
    expected = ["acknowledge"] if mode != "active" else []
    assert manager.reconcile_acknowledgements(record.id) is (mode != "active")
    assert calls == expected
    calls.clear()
    assert manager.reconcile_acknowledgements(record.id) is False
    assert calls == expected
    assert acknowledged == ([record.id] if mode != "active" else [])


def test_slow_receipt_ack_does_not_block_another_run_completion(tmp_path, monkeypatch):
    from kkrunner.backends.config import BackendConfig
    from kkrunner.targets import SshTarget

    manager = RunManager(RunStore(tmp_path / "runs"))

    def ended(host):
        record = manager.store.save(RunRecord.new(store=manager.store,
            directory=tmp_path, remote_directory="/work",
            target=SshTarget(host), backend=BackendConfig(SupervisedBackend.name),
            files=FileManifest(mapping=FileMapping(tmp_path, "/work")),
        ))
        return record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0),
                                    backend_id=host + "-job")

    slow, fast = ended("slow"), ended("fast")
    entered, release, fast_ack = Event(), Event(), Event()

    def acknowledge(target, operation, identity):
        assert operation.method == "acknowledge"
        record = slow if identity == "slow-job" else fast
        assert identity == record.execution.backend_id
        assert target == record.execution.target
        assert manager.store.get(record.id).file_state == RunFileState.DONE
        if record.id == slow.id:
            entered.set()
            assert release.wait(5), "Slow ACK was not released"
        else:
            fast_ack.set()
        return True

    monkeypatch.setattr(SshTarget, "call", acknowledge)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(manager.collect_files, slow)
        try:
            assert entered.wait(5)
            second = pool.submit(manager.collect_files, fast)
            assert second.result(timeout=2).file_state == RunFileState.DONE
            assert fast_ack.is_set()
        finally:
            release.set()
        assert first.result(timeout=5).file_state == RunFileState.DONE


@pytest.mark.parametrize("ack_error, tracked", [(OSError, True), (ValueError, False)])
def test_completion_uses_best_effort_receipt_operation(tmp_path, monkeypatch, ack_error, tracked):
    import sys
    from threading import get_ident
    caller = get_ident()
    from kkrunner.runs.base import ExecutionSpec

    client = execution_configuration(SupervisedBackend)
    acknowledged = []
    run = None
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "backend-state"))
    original = type(client.target).call

    def acknowledge(target, operation, *args, **kwargs):
        if operation.method != "acknowledge":
            return original(target, operation, *args, **kwargs)
        assert get_ident() == caller
        identity, = args
        assert identity is not None
        assert target == client.target
        if run is not None:
            assert run.record.file_state == RunFileState.DONE
        if tracked:
            record, = manager.store.runs()
            assert record.file_state == RunFileState.DONE
            assert record.execution.backend_id == identity
            assert record.execution.backend == client.backend
            owner = manager.store.observation_lock(record)
            assert owner.acquire(blocking=False)
            owner.release()
        acknowledged.append(identity)
        result = original(target, operation, *args, **kwargs)
        if ack_error:
            raise ack_error("receipt acknowledgement failed")
        return result

    original_async = type(client.target).call_async

    async def invoke_async(target, operation, *args, **kwargs):
        assert operation.method != "acknowledge"
        return await original_async(target, operation, *args, **kwargs)

    monkeypatch.setattr(type(client.target), "call_async", invoke_async)
    monkeypatch.setattr(type(client.target), "call", acknowledge)
    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else None
    argv = (sys.executable, "-c", "pass")
    run = configured_run(client, ExecutionSpec.from_declarations(argv,directory=tmp_path), tracked=manager if tracked else False)
    result = run.run()
    assert result.return_code == 0
    assert len(acknowledged) == 1
    assert not list((tmp_path / "backend-state/remote-outcomes").glob("*.json"))
    if tracked:
        record, = manager.store.runs()
        assert record.return_code == 0
        assert record.file_state == RunFileState.DONE


@pytest.mark.parametrize("backend, identity, state, file_state", [
    ("direct", "native", RunState.FINISHED, RunFileState.DONE),
    ("kkrunner", None, RunState.SUBMITTING, RunFileState.WAITING),
    ("kkrunner", "native", RunState.RUNNING, RunFileState.WAITING),
])
def test_no_eligible_historical_receipts_need_no_client_loop(
    tmp_path, monkeypatch, backend, identity, state, file_state,
):
    from threading import get_ident
    from kkrunner import MemoryRunStore
    from kkrunner.backends.config import BackendConfig

    store = MemoryRunStore()
    manager = RunManager(store)
    record = store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, backend=BackendConfig(backend), submission_key=None,
    ))
    execution = record.execution if identity is None else record.execution.submitted(identity)
    current = save_snapshot(record, state=state, file_state=file_state, execution=execution)
    caller = get_ident()
    get = store.get
    reads = []

    def read(run_id):
        assert get_ident() == caller
        reads.append(run_id)
        return get(run_id)

    monkeypatch.setattr(store, "get", read)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", lambda *_: pytest.fail("No eligible receipt"))
    monkeypatch.setattr("kkrunner.support.client_loop._client_loop",
                        lambda *a, **k: pytest.fail("No receipt operation needs the client loop"))
    assert manager.reconcile_acknowledgements(record) is False
    assert reads == [record.id]
    assert get(record.id) == current


@pytest.mark.parametrize("backend, present", [("kkrunner", True), ("kkrunner", False),
    ("direct", True), ("psij", True), ("slurm", True)])
def test_sync_acknowledgement_dispatches_only_supported_saved_identity(
    tmp_path, monkeypatch, backend, present,
):
    from dataclasses import replace
    from threading import get_ident

    supported = backend == "kkrunner"
    client = execution_configuration(backend)
    execution = RunRecord.new(store=None,
        directory=tmp_path, target=client.target, backend=client.backend,
        submission_key="submission",
    ).execution.submitted("native")
    if not present:
        execution = replace(execution, backend_id=None)
    calls = []
    caller = get_ident()

    def invoke(target, selected, identity):
        assert get_ident() == caller
        calls.append((selected.method, identity))
        return True

    monkeypatch.setattr(type(client.target), "call", invoke)
    assert acknowledge_native(execution) is (supported and present)
    assert calls == ([("acknowledge", execution.backend_id)] if supported and present else [])
