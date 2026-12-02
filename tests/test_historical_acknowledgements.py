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


@pytest.mark.parametrize("mode", ["active", "finished", "missing", "no_identity", "direct"])
def test_receipt_reconciliation_is_explicit_and_needs_no_history_scan(tmp_path, monkeypatch, mode):
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    client = execution_configuration("direct" if mode == "direct" else SupervisedBackend)
    record = store.save(RunRecord.new(store=store, directory=tmp_path, target=client.target,
        backend=client.backend, submission_key=None if mode in ("missing", "no_identity") else "a" * 32))
    if mode == "no_identity":
        record = save_snapshot(record, state=RunState.SUBMITTING, file_state=RunFileState.WAITING)
    else:
        record = save_snapshot(record, state=RunState.RUNNING, execution=record.execution.submitted("native-job"))
        if mode != "active":
            record = save_snapshot(record, state=RunState.FINISHED, return_code=0, file_state=RunFileState.DONE)
    calls = []

    def invoke(target, operation, identity):
        calls.append(operation.method)
        if operation.method == "status":
            return [{"state": "running"}]
        assert operation.method == "acknowledge" and identity == record.execution.backend_id
        return calls.count("acknowledge") == 1

    monkeypatch.setattr(type(client.target), "call", invoke)
    if mode != "no_identity":
        manager.refresh()
    assert calls == (["status"] if mode == "active" else [])
    monkeypatch.setattr(store, "runs", lambda *a, **k: pytest.fail("Selected receipt needs no history scan"))
    eligible = mode in ("finished", "missing")
    assert manager.reconcile_acknowledgements(record.id) is eligible
    assert not manager.reconcile_acknowledgements(record)
    assert calls.count("acknowledge") == (2 if eligible else 0)
    assert store.get(record.id) == record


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


@pytest.mark.parametrize("ack_error, tracked, explicit_wait", [
    (OSError, True, False), (ValueError, False, False), (None, False, True),
])
def test_completion_uses_best_effort_receipt_operation(tmp_path, monkeypatch, ack_error, tracked, explicit_wait):
    import sys
    from threading import get_ident
    caller = get_ident()
    from kkrunner.runs.base import ExecutionSpec

    client = execution_configuration(SupervisedBackend)
    acknowledged = []
    final_state = RunFileState.POSTPROCESSED if tracked else RunFileState.DONE
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "backend-state"))
    original = type(client.target).call

    def acknowledge(target, operation, *args, **kwargs):
        if operation.method != "acknowledge":
            return original(target, operation, *args, **kwargs)
        assert get_ident() == caller
        identity, = args
        assert identity is not None
        assert target == client.target
        assert run.record.file_state == final_state
        if tracked:
            record, = manager.store.runs()
            assert record.file_state == final_state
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

    monkeypatch.setattr(type(client.target), "call", acknowledge)
    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else None
    argv = (sys.executable, "-c", "print('finished')")
    run = configured_run(client, ExecutionSpec.from_declarations(argv, directory=tmp_path, output_file="out.txt"),
                         tracked=manager if tracked else False, detached=True,
                         process_result=(lambda outcome: outcome) if tracked else None)
    if explicit_wait:
        run.submit()
    result = run.wait() if explicit_wait else run.run()
    assert result.return_code == 0
    assert len(acknowledged) == 1
    assert (tmp_path / "out.txt").read_text() == "finished\n"
    assert SupervisedBackend.status([run.backend_id])[0]["return_code"] is None
    if not tracked:
        assert run.record.store is None and run.manager is None
    assert not list((tmp_path / "backend-state/remote-outcomes").glob("*.json"))
    if tracked:
        record, = manager.store.runs()
        assert record.return_code == 0
        assert record.file_state == final_state


