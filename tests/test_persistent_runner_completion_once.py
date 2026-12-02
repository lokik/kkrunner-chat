"""Durable Run completion: passive reads, once-only commits and observation recovery."""

from kkrunner.backends.contracts import decode_reply
from kkrunner.runs.records import RunRecord

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from ._helpers import save_snapshot

from kkrunner import RunFileState
from kkrunner import RunState, RunStore
from kkrunner.backends import SupervisedBackend

from kkrunner.runs.manager import RunManager
from kkrunner.files import FileManifest


def _run(tmp_path, monkeypatch, *, manager=None, acknowledgements=None, record=None,
         callback=None, output_file=None):
    """Attach to a record and control only the native transport replies."""
    from kkrunner.targets import LocalTarget
    from kkrunner.backends.config import BackendConfig
    from kkrunner.backends.support.messages import status_reply

    manager = manager or RunManager(RunStore(tmp_path / "runs"))
    acknowledgements = [] if acknowledgements is None else acknowledgements
    if record is None:
        files = FileManifest.from_declarations(directory=tmp_path, output_file=output_file)
        record = manager.store.save(RunRecord.new(
            store=manager.store, directory=tmp_path, backend=BackendConfig(SupervisedBackend.name),
            files=files, detached=True,
        ))
        record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                               execution=record.execution.submitted("backend-job"))
    run = manager.attach(record, callback=callback)
    complete, observing = Event(), Event()
    reply = None
    status = {"state": "running"}

    async def follow(target, operation, identity, receive, **options):
        assert operation.method == "follow" and identity == run.backend_id
        observing.set()
        assert await asyncio.to_thread(complete.wait, 5)
        return decode_reply(reply)

    def call(target, operation, identity, *args, **kwargs):
        if operation.method == "status":
            assert identity == [run.backend_id]
            return [status]
        assert operation.method == "acknowledge" and identity == run.backend_id
        acknowledgements.append(identity)
        return True

    def finish(state, message=None, *, file_error=None, return_code=None):
        nonlocal reply
        reply = status_reply(state, 0 if state == RunState.FINISHED else return_code,
                             error=message, file_error=file_error,
                             failure_phase="execution" if state == RunState.FAILED else None)
        reply["output_drained"] = True
        complete.set()

    def set_status(value):
        nonlocal status
        status = value

    monkeypatch.setattr(LocalTarget, "follow", follow)
    monkeypatch.setattr(LocalTarget, "call", call)
    return run, manager, acknowledgements, finish, observing, set_status


@pytest.mark.parametrize("route, return_code", [("refresh", 7), ("reattach", 0)])
def test_unknown_observation_can_be_recovered_without_rewriting_old_result(tmp_path, monkeypatch, route, return_code):
    from kkrunner.runs import FailurePhase

    delivered = []
    first, manager, acknowledgements, finish, _, set_status = _run(tmp_path, monkeypatch, callback=lambda *pair: delivered.append(pair))
    finish(RunState.UNKNOWN, "connection lost")
    result = first.wait()
    saved = manager.store.get(first.id)
    assert (saved.state, saved.file_state, saved.finished_at) == (RunState.UNKNOWN, RunFileState.WAITING, None)
    assert saved.message == "connection lost" and saved.return_code is None
    assert delivered == [(saved, result)] and not acknowledgements

    state = RunState.FINISHED if return_code == 0 else RunState.FAILED
    phase = None if return_code == 0 else FailurePhase.EXECUTION
    message = None if return_code == 0 else "program failed"
    if route == "refresh":
        set_status({"state": state.value, "return_code": return_code,
                    "failure_phase": None if phase is None else phase.value, "error": message})
        assert first.refresh() == state
        current = first.record
        assert delivered == [(saved, result)]
    else:
        second, _, _, finish, _, _ = _run(
            tmp_path, monkeypatch, manager=manager, acknowledgements=acknowledgements,
            record=saved, callback=lambda *pair: delivered.append(pair),
        )
        finish(RunState.FINISHED)
        new_result = second.wait()
        current = second.record
        assert delivered == [(saved, result), (current, new_result)]
    assert current == manager.store.get(first.id)
    assert current.state == state and current.return_code == return_code
    assert current.failure_phase == phase and current.message == message
    assert current.files.outputs.captured_at is not None
    assert acknowledgements == [first.backend_id]
    assert first.result is result and result.state == RunState.UNKNOWN
    with pytest.raises(RuntimeError, match="observation already completed"):
        first.wait()
    assert (first if route == "refresh" else second).cancel() is None


def test_failed_native_commit_is_not_rewritten_as_observation_loss(tmp_path, monkeypatch):
    run, manager, _, finish, _, _ = _run(tmp_path, monkeypatch)
    finish(RunState.FINISHED)
    attempted = []

    def fail_commit(record, updater):
        attempted.append(updater(record).state)
        raise OSError("history unavailable")

    monkeypatch.setattr(manager.store, "_update", fail_commit)
    with pytest.raises(OSError, match="history unavailable"):
        run.wait()
    assert attempted == [RunState.FINISHED]
    saved = manager.store.get(run.id)
    assert saved.state == RunState.RUNNING
    assert saved.file_state == RunFileState.WAITING
