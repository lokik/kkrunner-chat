"""Durable Run completion: passive reads, once-only commits and observation recovery."""

from ._helpers import use_test_client

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from unittest.mock import AsyncMock

import pytest

from ._helpers import save_snapshot

from kkrunner import RunFileState
from kkrunner import ExecutionSpec, Run, RunState, RunStore
from kkrunner.backends import SupervisedBackend
from kkrunner.execution import ExecutionStatus
from kkrunner.client import ExecutionClient
from kkrunner.runs.manager import RunManager
from kkrunner.files import FileManifest


def _run(tmp_path, *, manager=None, client=None, record=None, callback=None, output_file=None):
    """Use an attached Run, controlling only backend observation."""
    manager = manager or RunManager(RunStore(tmp_path / "runs"))
    client = client or ExecutionClient(SupervisedBackend)
    acknowledgements = getattr(client, "_test_acknowledgements", None)
    if acknowledgements is None:
        acknowledgements = []
        client._test_acknowledgements = acknowledgements
        async def acknowledge(execution):
            acknowledgements.append(execution.backend_id)

        async def acknowledge_submission(key, execution):
            pass

        client.acknowledge_async = acknowledge
        client.acknowledge_submission_async = acknowledge_submission
    use_test_client(manager, client)

    spec = ExecutionSpec(("true",), directory=str(tmp_path), output_file=output_file)
    if record is None:
        record = manager.store.save(manager.new_record(
            directory=tmp_path, target=client.target, backend=client.backend,
            files=FileManifest.from_spec(spec),
        ))
        record = save_snapshot(
            record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
            execution=record.execution.submitted("backend-job"),
        )
    from kkrunner.client.backend_execution import ExecutionBinding

    binding = ExecutionBinding(client.backend, client.target)
    run = Run(binding, client=client, manager=manager, record=record, callback=callback,
              initial_status=ExecutionStatus(RunState.RUNNING))
    job = run
    complete = Event()

    observed = None
    observation_entered = Event()

    async def wait_for_backend(**kwargs):
        nonlocal observed
        observed = run.record
        observation_entered.set()
        assert await asyncio.to_thread(complete.wait, 5), "fake backend never completed"

    def finish(state, message=None, *, file_error=None):
        run._record_native(ExecutionStatus(
            state,
            return_code=0 if state == RunState.FINISHED else None,
            message=message, file_error=file_error,
        ), before=observed)
        complete.set()

    job._execute_native = wait_for_backend
    job.observation_entered = observation_entered
    job.finish = finish
    return run, job, manager, client


def test_reading_state_does_not_write_to_store(tmp_path, monkeypatch):
    run, _, manager, _ = _run(tmp_path)

    def unexpected_transition(*args, **kwargs):
        raise AssertionError("Reading state must not persist anything")

    monkeypatch.setattr(manager.store, "update", unexpected_transition)
    assert run.state == RunState.RUNNING
    assert run.record.state == RunState.RUNNING


def test_finalization_publishes_one_result_and_releases_resources(tmp_path):
    completed = []
    run, job, manager, client = _run(tmp_path, callback=completed.append)
    job.finish(RunState.FINISHED)
    result = run.wait()
    saved = manager.store.get(run.id)
    assert saved.state == RunState.FINISHED
    assert saved.file_state == RunFileState.DONE
    assert run.result is result
    assert manager.store.get(run.id) == saved
    assert completed == [result]
    assert client._test_acknowledgements == [run.backend_id]


def test_publication_failure_is_persisted_without_changing_native_exit(tmp_path):
    from kkrunner.runs import FailurePhase

    run, job, manager, _ = _run(tmp_path, output_file=tmp_path / "stdout")
    job.finish(RunState.FINISHED, file_error="publisher lost")
    with pytest.raises(OSError, match="publisher lost"):
        run.wait()

    saved = manager.store.get(run.id)
    assert (saved.state, saved.return_code) == (RunState.FINISHED, 0)
    assert saved.file_state == RunFileState.FAILED
    assert saved.file_failure_phase == FailurePhase.OUTPUT
    assert saved.files.stdout.availability_state == "failed"
    assert saved.files.stdout.availability_message == "publisher lost"


def test_unknown_observation_does_not_finalize_execution(tmp_path):
    run, job, manager, client = _run(tmp_path)
    job.finish(RunState.UNKNOWN, "scheduler disconnected")
    run.wait()
    stored = manager.store.get(run.id)
    assert stored.state == RunState.UNKNOWN
    assert stored.message == "scheduler disconnected"
    assert stored.file_state == RunFileState.WAITING
    assert stored.finished_at is None
    assert client._test_acknowledgements == []



@pytest.mark.parametrize("return_code", [0, 7])
def test_refresh_of_settled_run_exposes_current_terminal_facts(tmp_path, monkeypatch, return_code):
    from kkrunner.runs import FailurePhase
    from kkrunner.execution import ExecutionStatus

    run, job, manager, client = _run(tmp_path)
    job.finish(RunState.UNKNOWN, "connection lost")
    run.wait()
    assert run.failure_message == "connection lost"
    assert run.return_code is None

    state = RunState.FINISHED if return_code == 0 else RunState.FAILED
    phase = None if return_code == 0 else FailurePhase.EXECUTION
    message = None if return_code == 0 else "program failed"
    monkeypatch.setattr(client, "status_async", AsyncMock(side_effect=lambda *records: tuple(
        ExecutionStatus(state,
                  return_code=return_code, failure_phase=phase, message=message)
        for record in records
    )))
    assert run.refresh() == state
    assert run.record == manager.store.get(run.id)
    assert run.return_code == return_code
    assert run.failure_phase == phase
    assert run.failure_message == message
    assert run.files.captured_at is not None
    assert run.files == run.record.files

    async def unexpected_cancel(backend_id, *, detached):
        pytest.fail("Native execution already finished")

    monkeypatch.setattr(job._binding, "cancel", unexpected_cancel)
    assert run.cancel().result(timeout=1) is None


def test_new_observer_can_complete_after_unknown_observation(tmp_path):
    delivered = []
    first, job, manager, client = _run(tmp_path, callback=delivered.append)
    job.finish(RunState.UNKNOWN, "connection lost")
    first.wait()
    assert len(delivered) == 1
    assert manager.store.get(first.id).state == RunState.UNKNOWN

    second, second_job, _, _ = _run(
        tmp_path, manager=manager, client=client,
        record=manager.store.get(first.id), callback=delivered.append,
    )
    second_job.finish(RunState.FINISHED)
    second.wait()

    assert len(delivered) == 2
    assert manager.store.get(first.id).state == RunState.FINISHED
    assert client._test_acknowledgements == [first.backend_id]


@pytest.mark.parametrize("terminal", [RunState.FINISHED, RunState.CANCELLED])
def test_tracked_run_publishes_finalization_after_native_exit(tmp_path, monkeypatch, terminal):
    run, job, manager, _ = _run(tmp_path)
    entered, release = Event(), Event()
    from kkrunner.client.file_session import FileSession

    assert not hasattr(run, "_file_session")
    finalize = FileSession.finalize_async

    async def blocked_finalize(session, status, **kwargs):
        assert run.state == terminal
        entered.set()
        assert await asyncio.to_thread(release.wait, 5), "Finalization was never released"
        return await finalize(session, status, **kwargs)

    monkeypatch.setattr(FileSession, "finalize_async", blocked_finalize)
    job.finish(terminal)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run.wait)
        try:
            assert entered.wait(5), "Native completion was not observed"
            assert run.state == terminal
            assert run.file_state == RunFileState.COLLECTING
            stored = manager.store.get(run.id)
            assert stored.state == terminal
            assert stored.file_state == RunFileState.COLLECTING
            assert stored.return_code == (0 if terminal == RunState.FINISHED else None)
            assert stored.finished_at is None
        finally:
            release.set()
        future.result(timeout=5)
    assert manager.store.get(run.id).state == terminal


def test_refresh_is_authoritative_while_original_observer_is_running(tmp_path, monkeypatch):
    from kkrunner.execution import ExecutionStatus

    run, job, manager, client = _run(tmp_path)
    entered = job.observation_entered
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run.wait)
        try:
            assert entered.wait(5)
            for state in (RunState.RUNNING, RunState.UNKNOWN, RunState.RUNNING, RunState.FINISHED):
                monkeypatch.setattr(client, "status_async", AsyncMock(side_effect=lambda *records: tuple(
                    ExecutionStatus(state,
                              return_code=0 if state == RunState.FINISHED else None)
                    for record in records
                )))
                expected = state
                assert run.refresh() == expected
                assert run.record.state == expected
                assert run.state == expected
                assert run.record.is_active
                assert run.record.file_state == (RunFileState.DISCOVERING if state.is_terminal else RunFileState.WAITING)
        finally:
            job.finish(RunState.FINISHED)
        future.result(timeout=5)
    assert run.state == RunState.FINISHED


def test_result_ack_does_not_hold_file_ownership(tmp_path, monkeypatch):
    run, job, manager, client = _run(tmp_path)
    entered, release = Event(), Event()

    async def acknowledge(execution):
        assert execution.backend_id == run.backend_id
        assert manager.store.get(run.id).file_state == RunFileState.DONE
        entered.set()
        assert await asyncio.to_thread(release.wait, 5)

    monkeypatch.setattr(client, "acknowledge_async", acknowledge)
    job.finish(RunState.FINISHED)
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


def test_late_nonterminal_observation_cannot_replace_newer_refresh(tmp_path, monkeypatch):
    from kkrunner.execution import ExecutionStatus

    run, job, manager, client = _run(tmp_path)
    entered = job.observation_entered
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run.wait)
        try:
            assert entered.wait(5)
            monkeypatch.setattr(client, "status_async", AsyncMock(return_value=(
                ExecutionStatus(RunState.QUEUED, message="requeued"),
            )))
            assert run.refresh() == RunState.QUEUED
            assert run.failure_message == "requeued"
        finally:
            job.finish(RunState.UNKNOWN, "old observer disconnected")
        future.result(timeout=5)
    assert run.state == RunState.QUEUED
    assert run.failure_message == job.record.observed_status().message == "requeued"
    assert manager.store.get(run.id).state == RunState.QUEUED


def test_live_native_exit_is_immediately_visible_in_record(tmp_path):
    run, job, manager, _ = _run(tmp_path)
    job.finish(RunState.FINISHED)
    assert run.state == run.record.state == RunState.FINISHED
    assert run.return_code == run.record.return_code == 0
    assert manager.store.get(run.id).return_code == 0
    assert run.file_state == RunFileState.DISCOVERING
    assert run.wait().return_code == 0


def test_refresh_does_not_overwrite_native_exit_committed_during_query(tmp_path, monkeypatch):
    run, job, manager, _ = _run(tmp_path)

    def refresh(records):
        job.finish(RunState.FINISHED)
        return records

    monkeypatch.setattr(manager, "refresh", refresh)
    assert run.refresh() == RunState.FINISHED
    assert run.record.return_code == 0
    assert run.wait().return_code == 0


def test_live_exit_code_refines_confirmed_cancellation(tmp_path, monkeypatch):
    run, job, manager, _ = _run(tmp_path)

    def refresh(records):
        saved = save_snapshot(records[0], state=RunState.CANCELLED, return_code=None)
        job.finish(RunState.FINISHED)
        return (saved,)

    monkeypatch.setattr(manager, "refresh", refresh)
    assert run.refresh() == RunState.CANCELLED
    assert run.return_code == 0
    assert run.wait().state == RunState.CANCELLED
    assert manager.store.get(run.id).return_code == 0


def test_application_cleanup_does_not_hold_native_lock(tmp_path):
    from kkrunner.runs.base import ExecutionResources

    run, job, manager, _ = _run(tmp_path)
    checked = []

    def inspect():
        assert job.record.observed_status().state == RunState.FINISHED
        return run.refresh()

    # The durable path detaches application resources rather than deleting
    # their files; the detach callback must also remain outside the lock.
    def detach():
        from threading import Thread
        from concurrent.futures import Future

        result = Future()

        def worker():
            try:
                result.set_result(inspect())
            except BaseException as exc:
                result.set_exception(exc)

        thread = Thread(target=worker, daemon=True)
        thread.start()
        checked.append(result.result(timeout=5))
        thread.join(5)

    run._owned_resources = ExecutionResources(on_detach=detach)
    job.finish(RunState.FINISHED)
    assert run.wait().state == RunState.FINISHED
    assert checked == [RunState.FINISHED]
    assert manager.store.get(run.id).file_state == RunFileState.DONE


def test_failed_native_commit_is_not_rewritten_as_observation_loss(tmp_path, monkeypatch):
    run, job, manager, _ = _run(tmp_path)
    job._execute_native = Run._execute_native.__get__(job)

    async def observe(*args, **kwargs):
        return ExecutionStatus(RunState.FINISHED, return_code=0), None

    monkeypatch.setattr(job._binding, "observe", observe)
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


def test_manifest_merge_failure_releases_resources_and_reservation(tmp_path, monkeypatch):
    from kkrunner.runs.base import ExecutionResources

    run, job, manager, _ = _run(tmp_path, output_file="out")
    output = tmp_path / "out"
    output.write_text("result")
    released = []

    def detach():
        lock = manager.store.observation_lock(run.record)
        acquired = lock.acquire(blocking=False)
        if acquired:
            lock.release()
        released.append((acquired, manager.store.get(run.id).file_state))

    class Resource:
        def close(self):
            output.unlink()

    resources = ExecutionResources(Resource(), on_detach=detach)
    run._owned_resources = resources
    job.finish(RunState.FINISHED)
    merge = FileManifest.merge_result

    def reject_capture(self, files):
        if files.captured_at is not None:
            raise OSError("manifest merge failed")
        return merge(self, files)

    monkeypatch.setattr(FileManifest, "merge_result", reject_capture)
    with pytest.raises(OSError, match="manifest merge failed"):
        run.wait()

    assert resources.closed
    assert released == [(False, RunFileState.COLLECTING)]
    assert output.read_text() == "result"
    assert manager.store.get(run.id).file_state == RunFileState.COLLECTING
    lock = manager.store.observation_lock(run.record)
    assert lock.acquire(blocking=False)
    lock.release()
