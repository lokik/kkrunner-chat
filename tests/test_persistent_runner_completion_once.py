"""Durable Run completion: passive reads, once-only commits and observation recovery."""

from kkrunner.runs.records import RunRecord
from tests._helpers import execution_configuration

import kkrunner.client.file_session as file_session_module
from kkrunner import FilePlan

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from unittest.mock import AsyncMock, Mock

from tests._helpers import live_cancel

import pytest

from ._helpers import save_snapshot

from kkrunner import RunFileState
from kkrunner import ExecutionSpec, Run, RunState, RunStore
from kkrunner.backends import SupervisedBackend
from kkrunner.execution import ExecutionStatus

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
        files = FileManifest.from_plan(FilePlan(directory=tmp_path, output_file=output_file))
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
        return reply

    def call(target, operation, identity, *args, **kwargs):
        if operation.method == "status":
            assert identity == [run.backend_id]
            return [status]
        assert operation.method == "acknowledge" and identity == run.backend_id
        acknowledgements.append(identity)
        return True

    def finish(state, message=None, *, file_error=None):
        nonlocal reply
        reply = status_reply(state, 0 if state == RunState.FINISHED else None,
                             error=message, file_error=file_error)
        reply["output_drained"] = True
        complete.set()

    def set_status(value):
        nonlocal status
        status = value

    monkeypatch.setattr(LocalTarget, "follow", follow)
    monkeypatch.setattr(LocalTarget, "call", call)
    return run, manager, acknowledgements, finish, observing, set_status


def test_publication_failure_is_persisted_without_changing_native_exit(tmp_path, monkeypatch):
    from kkrunner.runs import FailurePhase

    run, manager, acknowledgements, finish, _, _ = _run(tmp_path, monkeypatch, output_file=tmp_path / "stdout")
    finish(RunState.FINISHED, file_error="publisher lost")
    with pytest.raises(OSError, match="publisher lost"):
        run.wait()

    saved = manager.store.get(run.id)
    assert (saved.state, saved.return_code) == (RunState.FINISHED, 0)
    assert saved.file_state == RunFileState.FAILED
    assert saved.file_failure_phase == FailurePhase.OUTPUT
    assert saved.files.outputs.stdout.availability_state == "failed"
    assert saved.files.outputs.stdout.availability_message == "publisher lost"


@pytest.mark.parametrize("return_code", [0, 7])
def test_refresh_of_settled_run_exposes_current_terminal_facts(tmp_path, monkeypatch, return_code):
    from kkrunner.runs import FailurePhase
    from kkrunner.execution import ExecutionStatus

    run, manager, acknowledgements, finish, _, set_status = _run(tmp_path, monkeypatch)
    finish(RunState.UNKNOWN, "connection lost")
    result = run.wait()
    assert run.record.message == "connection lost"
    assert run.record.return_code is None

    state = RunState.FINISHED if return_code == 0 else RunState.FAILED
    phase = None if return_code == 0 else FailurePhase.EXECUTION
    message = None if return_code == 0 else "program failed"
    assert run.file_state == RunFileState.WAITING
    assert not acknowledgements
    set_status({"state": state.value, "return_code": return_code,
                "failure_phase": None if phase is None else phase.value, "error": message})
    assert run.refresh() == state
    assert run.record == manager.store.get(run.id)
    assert run.record.return_code == return_code
    assert run.record.failure_phase == phase
    assert run.record.message == message
    assert run.record.files.outputs.captured_at is not None
    # Refresh updates recorded facts, not the result of the completed observation.
    assert run.result is result
    assert result.state == RunState.UNKNOWN
    with pytest.raises(RuntimeError, match="observation already completed"):
        run.wait()

    assert run.cancel() is None


def test_new_observer_can_complete_after_unknown_observation(tmp_path, monkeypatch):
    delivered = []
    first, manager, acknowledgements, finish, _, _ = _run(tmp_path, monkeypatch, callback=delivered.append)
    finish(RunState.UNKNOWN, "connection lost")
    first.wait()
    assert len(delivered) == 1
    saved = manager.store.get(first.id)
    assert (saved.state, saved.file_state, saved.finished_at) == (RunState.UNKNOWN, RunFileState.WAITING, None)
    assert not acknowledgements

    second, _, _, finish, _, _ = _run(
        tmp_path, monkeypatch, manager=manager, acknowledgements=acknowledgements,
        record=saved, callback=delivered.append,
    )
    finish(RunState.FINISHED)
    second.wait()

    assert len(delivered) == 2
    assert manager.store.get(first.id).state == RunState.FINISHED
    assert acknowledgements == [first.backend_id]


@pytest.mark.parametrize("terminal", [RunState.FINISHED, RunState.CANCELLED])
def test_tracked_run_publishes_finalization_after_native_exit(tmp_path, monkeypatch, terminal):
    completed = []
    run, manager, acknowledgements, finish, _, _ = _run(tmp_path, monkeypatch, callback=completed.append)
    entered, release = Event(), Event()

    finalize = file_session_module.collect_results

    def blocked_finalize(target, files, **kwargs):
        assert run.state == terminal
        entered.set()
        assert release.wait(5), "Finalization was never released"
        return finalize(target, files, **kwargs)

    monkeypatch.setattr(file_session_module, "collect_results", blocked_finalize)
    finish(terminal)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run.wait)
        try:
            assert entered.wait(5), "Native completion was not observed"
            with monkeypatch.context() as patch:
                patch.setattr(manager.store, "update", lambda *args: pytest.fail("Reading state must not persist anything"))
                assert run.state == terminal
                assert run.file_state == RunFileState.COLLECTING
                stored = manager.store.get(run.id)
                assert stored == run.record
                assert stored.return_code == (0 if terminal == RunState.FINISHED else None)
                assert stored.finished_at is None
            assert not completed and not acknowledgements
        finally:
            release.set()
        result = future.result(timeout=5)
    saved = manager.store.get(run.id)
    assert saved.state == terminal
    assert saved.file_state == RunFileState.DONE
    assert completed == [result] and run.result is result
    assert acknowledgements == [run.backend_id]


@pytest.mark.parametrize("stale", [False, True])
def test_refresh_is_authoritative_while_original_observer_is_running(tmp_path, monkeypatch, stale):
    run, manager, _, finish, observing, set_status = _run(tmp_path, monkeypatch)
    states = ((RunState.QUEUED,) if stale else
              (RunState.RUNNING, RunState.UNKNOWN, RunState.RUNNING, RunState.FINISHED))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run.wait)
        try:
            assert observing.wait(5)
            for state in states:
                message = "requeued" if stale else None
                set_status({"state": state.value, "return_code": 0 if state == RunState.FINISHED else None,
                            "error": message})
                assert run.refresh() == state
                assert run.record.state == run.state == state
                assert run.record.message == message
                assert run.record.is_active
                assert run.record.file_state == (
                    RunFileState.DISCOVERING if state.is_terminal else RunFileState.WAITING
                )
        finally:
            if stale:
                finish(RunState.UNKNOWN, "old observer disconnected")
            else:
                finish(RunState.FINISHED)
        future.result(timeout=5)
    assert run.state == states[-1]
    assert manager.store.get(run.id).state == states[-1]
    if stale:
        assert run.record.message == "requeued"


def test_result_ack_does_not_hold_file_ownership(tmp_path, monkeypatch):
    from kkrunner.targets import LocalTarget

    run, manager, _, finish, _, _ = _run(tmp_path, monkeypatch)
    entered, release = Event(), Event()

    def acknowledge(target, operation, identity):
        assert operation.method == "acknowledge" and identity == run.backend_id
        assert manager.store.get(run.id).file_state == RunFileState.DONE
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(LocalTarget, "call", acknowledge)
    finish(RunState.FINISHED)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run.wait)
        try:
            assert entered.wait(5)
            # Completion is already committed and an unrelated network
            # acknowledgement must not retain the client's file lock.
            lock = manager.store.observation_lock(run.record)
            assert lock.acquire(blocking=False)
            lock.release()
        finally:
            release.set()
        assert future.result(timeout=5).state == RunState.FINISHED


def test_failed_native_commit_is_not_rewritten_as_observation_loss(tmp_path, monkeypatch):
    run, manager, _, finish, _, _ = _run(tmp_path, monkeypatch)
    finish(RunState.FINISHED)
    attempted = []

    def fail_commit(record, updater):
        attempted.append(updater(record).state)
        raise OSError("history unavailable")

    monkeypatch.setattr(manager.store, "update", fail_commit)
    with pytest.raises(OSError, match="history unavailable"):
        run.wait()
    assert attempted == [RunState.FINISHED]
    saved = manager.store.get(run.id)
    assert saved.state == RunState.RUNNING
    assert saved.file_state == RunFileState.WAITING


def test_manifest_merge_failure_releases_reservation_and_preserves_files(tmp_path, monkeypatch):
    run, manager, _, finish, _, _ = _run(tmp_path, monkeypatch, output_file="out")
    output = tmp_path / "out"
    output.write_text("result")
    finish(RunState.FINISHED)
    from kkrunner.runs import records
    change = records._changed_record

    def reject_capture(record, **fields):
        files = fields.get("files")
        if files is not None and files.outputs.captured_at is not None:
            raise OSError("manifest publication failed")
        return change(record, **fields)

    monkeypatch.setattr(records, "_changed_record", reject_capture)
    with pytest.raises(OSError, match="manifest publication failed"):
        run.wait()

    assert output.read_text() == "result"
    assert manager.store.get(run.id).file_state == RunFileState.COLLECTING
    lock = manager.store.observation_lock(run.record)
    assert lock.acquire(blocking=False)
    lock.release()
