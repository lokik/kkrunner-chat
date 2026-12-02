"""Recover interrupted observations without rewriting their delivered results."""

import pytest

from kkrunner import RunFileState, RunState, RunStore, RunManager
from kkrunner.backends.config import BackendConfig
from kkrunner.backends.contracts import decode_reply
from kkrunner.execution import ExecutionStatus
from kkrunner.runs.records import RunRecord
from kkrunner.targets import LocalTarget


@pytest.mark.parametrize("route", ["refresh", "reattach", "commit_failure"])
def test_observation_recovery_preserves_delivered_results_and_confirmed_history(tmp_path, monkeypatch, route):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(directory=tmp_path, backend=BackendConfig("kkrunner"), detached=True))
    record = record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="backend-job")
    record = record.update_files(file_state=RunFileState.WAITING)
    delivered, acknowledgements = [], []
    outcome = {"state": "unknown", "error": "connection lost"}
    terminal = {"state": "finished", "return_code": 0}
    if route == "refresh":
        terminal = {"state": "failed", "return_code": 7, "failure_phase": "execution", "error": "program failed"}

    async def follow(target, operation, identity, receive, **options):
        assert operation.method == "follow" and identity == "backend-job"
        return decode_reply(dict(outcome, output_drained=True))

    def call(target, operation, identity):
        if operation.method == "status":
            assert identity == ["backend-job"]
            return [terminal]
        assert operation.method == "acknowledge" and identity == "backend-job"
        acknowledgements.append(identity)
        return True

    monkeypatch.setattr(LocalTarget, "follow", follow)
    monkeypatch.setattr(LocalTarget, "call", call)
    first = manager.attach(record, callback=lambda *pair: delivered.append(pair))
    if route == "commit_failure":
        outcome = terminal
        attempted = []
        def fail_commit(record, updater):
            attempted.append(updater(record).state)
            raise OSError("history unavailable")
        monkeypatch.setattr(manager.store, "_update", fail_commit)
        with pytest.raises(OSError, match="history unavailable"):
            first.wait()
        assert attempted == [RunState.FINISHED]
        assert manager.store.get(record.id) == record
        assert not acknowledgements
        return

    result = first.wait()
    saved = manager.store.get(record.id)
    assert (saved.state, saved.file_state, saved.finished_at) == (RunState.UNKNOWN, RunFileState.WAITING, None)
    assert saved.message == "connection lost" and saved.return_code is None
    assert delivered == [(saved, result)] and not acknowledgements
    outcome = terminal
    if route == "refresh":
        first.refresh()
        current = first.record
        assert delivered == [(saved, result)]
    else:
        second = manager.attach(saved, callback=lambda *pair: delivered.append(pair))
        new_result = second.wait()
        current = second.record
        assert delivered == [(saved, result), (current, new_result)]
    assert current == manager.store.get(record.id)
    expected, _ = decode_reply(terminal)
    assert (current.state, current.return_code, current.failure_phase, current.message) == (
        expected.state, expected.return_code, expected.failure_phase, expected.message)
    assert current.files.outputs.captured_at is not None
    assert acknowledgements == ["backend-job"]
    assert first.result is result and result.state == RunState.UNKNOWN
    with pytest.raises(RuntimeError, match="observation already completed"):
        first.wait()
    assert (first if route == "refresh" else second).cancel() is None
