"""Cancellation races across the Run submission and observation boundaries."""

from kkrunner.support import client_loop
from threading import get_ident
from types import SimpleNamespace
from kkrunner.runs import run as run_module

from tests._helpers import native_run, prepare_native_submission, drive_native, live_cancel, released_call

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from kkrunner import RunState
from kkrunner.backends.contracts import SubmissionNotStarted
from kkrunner.execution import ExecutionStatus


def _cancel_at(pool, job, monkeypatch, owner, method):
    entered = Event()
    original = getattr(owner, method)

    def reached(*args, **kwargs):
        entered.set()
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(owner, method, reached)
        request = pool.submit(job.cancel)
        assert entered.wait(5)
    return request


def _queued_cancel(pool, job, monkeypatch):
    request = _cancel_at(pool, job, monkeypatch, run_module, "Future")
    with job._control_lock:
        assert job._cancel_future is not None
    return request


def _join_cancel(pool, job, monkeypatch):
    return _cancel_at(pool, job, monkeypatch, job._cancel_future, "result")


class _ControlledExecution:
    """Minimal native operation fake with a controlled asynchronous submit boundary."""

    def __init__(self, reply=None):
        self.reply = reply
        self.entered = Event()
        self.release = Event()
        self.cancelled = Event()
        self.cancel_calls = 0
        self.observation_calls = 0

    def submit(self, record, request, *, submit_only=False, follow_options=None):
        self.entered.set()
        if not self.release.wait(5):
            raise TimeoutError("test did not release submit")
        if self.reply == "unknown":
            raise OSError("submit reply lost")
        if self.reply == "rejected":
            raise SubmissionNotStarted("submission rejected")
        status = ExecutionStatus(RunState.FINISHED, 0) if self.reply == "finished" else ExecutionStatus(RunState.QUEUED)
        return "job-1", status, None

    async def _observe(self, record, *, follow_options=None):
        self.observation_calls += 1
        if not await asyncio.to_thread(self.cancelled.wait, 5):
            raise TimeoutError("test did not cancel job")
        return ExecutionStatus(RunState.CANCELLED), {}

    @live_cancel
    async def cancel(self, record):
        self.cancel_calls += 1
        self.cancelled.set()


def _controlled_job(*, reply=None, already_running=False, **options):
    execution = _ControlledExecution(reply)
    job = native_run(execution, backend_id="job-1" if already_running else None,
                     initial_status=ExecutionStatus(RunState.RUNNING if already_running else RunState.NEW),
                     detached=True, **options)
    return job, execution, None if already_running else prepare_native_submission(job, {"argv": ["program"]})


@pytest.mark.parametrize("mode", ["stop", "unknown", "finished", "rejected"])
def test_queued_cancellation_uses_confirmed_submission_facts(mode, monkeypatch):
    job, execution, request = _controlled_job(reply=mode)
    submit_only = mode != "stop"

    with ThreadPoolExecutor(max_workers=2) as pool:
        with released_call(pool, execution.release.set, drive_native, job, request=request, submit_only=submit_only) as outcome:
            assert execution.entered.wait(5)
            assert job.state == RunState.SUBMITTING
            assert job.backend_id is None
            cancellation = _queued_cancel(pool, job, monkeypatch)
            assert not cancellation.done()
            if mode == "stop":
                job.stop_observation()
        if mode in ("rejected", "unknown"):
            with pytest.raises(SubmissionNotStarted if mode == "rejected" else OSError):
                outcome.result(timeout=5)
        else:
            outcome.result(timeout=5)
        if mode == "unknown":
            with pytest.raises(RuntimeError, match="No execution reference"):
                cancellation.result(timeout=5)
        else:
            assert cancellation.result(timeout=5) is None
    assert execution.cancel_calls == int(mode not in ("unknown", "finished", "rejected"))
    assert execution.observation_calls == 0
    assert job.state == {
        "stop": RunState.UNKNOWN, "unknown": RunState.SUBMITTING, "finished": RunState.FINISHED,
        "rejected": RunState.FAILED,
    }[mode]
    assert job.record.return_code == (0 if mode == "finished" else None)


@pytest.mark.parametrize("observe, first_outcome, interrupted", [
    (False, "running", False), (True, "error", False),
    (False, "cancelled", True), (False, "error", True), (False, "finished", False),
    *((False, stage, False) for stage in ("publish_error_loop", "publish_interrupt", "finish_error")),
])
def test_concurrent_cancellation_shares_result_and_allows_retry(observe, first_outcome, interrupted, monkeypatch, tmp_path):
    job, execution, _ = _controlled_job(already_running=True)
    entered, release, observing = Event(), Event(), Event()
    publication = first_outcome.startswith("publish")
    finish_error = first_outcome == "finish_error"
    failure = OSError("publication failed" if publication or finish_error else "connection lost")
    if finish_error:
        from kkrunner import RunManager, RunStore
        from kkrunner.runs import observation

        manager = RunManager(RunStore(tmp_path / "runs"))
        job._record = manager.store.save(job.record)

        def finish(record, *args, **kwargs):
            assert record.state == manager.store.get(job.id).state == RunState.CANCELLED
            assert not job._cancel_future.done()
            attempts.append(record.id)
            entered.set()
            assert release.wait(5)
            raise failure

        monkeypatch.setattr(observation, "finish_observed_files", finish)
    interruption = KeyboardInterrupt("requester interrupted")
    attempts, requester = [], None
    status = (ExecutionStatus(RunState.FINISHED, return_code=0) if first_outcome == "finished"
              else ExecutionStatus(RunState.CANCELLED, return_code=-15))
    original_observe = execution._observe
    original_wait = client_loop.wait_on_client_loop

    async def observe_job(*args, **kwargs):
        observing.set()
        return await original_observe(*args, **kwargs)

    @live_cancel
    async def cancel(record):
        assert record.execution.backend_id == "job-1"
        if publication:
            assert get_ident() != requester
        execution.cancel_calls += 1
        if execution.cancel_calls == 1 and not finish_error:
            entered.set()
            assert await asyncio.to_thread(release.wait, 5)
            if first_outcome == "error":
                raise failure
            if first_outcome == "running":
                return ExecutionStatus(RunState.RUNNING)
        execution.cancelled.set()
        return status

    def wait_for_native(*args, **kwargs):
        assert kwargs["cancel_on_interrupt"] is False
        value, error, deferred = original_wait(*args, **kwargs)
        assert deferred is None
        return value, error, interruption if execution.cancel_calls == 1 else None

    def request_cancel():
        nonlocal requester
        requester = get_ident()
        if first_outcome == "publish_error_loop":
            async def request():
                return job.cancel()
            return asyncio.run(request())
        return job.cancel()

    if publication:
        original = job._apply_observation

        def publish(reply, before):
            assert get_ident() == requester
            attempts.append(reply)
            if len(attempts) == 1:
                raise interruption if first_outcome == "publish_interrupt" else failure
            return original(reply, before)

        monkeypatch.setattr(job, "_apply_observation", publish)
    execution.cancel = cancel
    execution._observe = observe_job
    if interrupted:
        monkeypatch.setattr(client_loop, "wait_on_client_loop", wait_for_native)
    with ThreadPoolExecutor(max_workers=3) as pool:
        observation = pool.submit(drive_native, job) if observe else None
        try:
            if observe:
                assert observing.wait(5)
            first = pool.submit(request_cancel)
            assert entered.wait(5)
            second = _join_cancel(pool, job, monkeypatch)
            release.set()
            for caller in (first, second):
                if (interrupted or first_outcome == "publish_interrupt") and caller is first:
                    with pytest.raises(KeyboardInterrupt) as caught:
                        caller.result(timeout=5)
                    assert caught.value is interruption
                    if first_outcome == "error":
                        assert caught.value.__cause__ is failure
                elif first_outcome in ("error", "publish_error_loop", "finish_error"):
                    with pytest.raises(OSError) as caught:
                        caller.result(timeout=5)
                    assert caught.value is failure
                else:
                    assert caller.result(timeout=5) == (
                        ExecutionStatus(RunState.RUNNING) if first_outcome == "running" else status
                    )
            assert execution.cancel_calls == 1
            if finish_error:
                assert attempts == [job.id] and job.state == RunState.CANCELLED
                return
            retry = first_outcome in ("running", "error", "publish_error_loop")
            if retry:
                assert job.state == RunState.RUNNING
                assert request_cancel() == status
            if observation is not None:
                observation.result(timeout=5)
            assert (job.state, job.record.return_code) == (status.state, status.return_code)
            assert job.cancel() is None
            assert execution.cancel_calls == 1 + int(retry)
            if publication:
                assert attempts == [status, status]
        finally:
            release.set()
            execution.cancelled.set()


@pytest.mark.parametrize("mode, cancel_error, interrupt_cleanup", [
    ("history", None, False), ("late", None, False),
    ("live", None, True), ("live", OSError, False), ("live", SystemExit, False),
    ("undispatched", None, False),
])
def test_completion_drains_dispatched_cancellation(mode, cancel_error, interrupt_cleanup, monkeypatch, tmp_path):
    from kkrunner import ExecutionSpec, RunFileState
    from kkrunner.client import backend_execution
    from tests._helpers import execution_configuration

    finishing = mode in ("history", "late")
    undispatched = mode == "undispatched"
    run, execution, _ = _controlled_job(already_running=True,
        client=execution_configuration("psij" if mode == "late" else "direct"),
        spec=ExecutionSpec.from_declarations(("unused",), directory=tmp_path),
        process_result=(lambda _: pytest.fail("Confirmed cancellation forbids processing")) if finishing else None)
    entered, release, observing, draining = Event(), Event(), Event(), Event()
    failure = cancel_error("cancel failed") if cancel_error else None
    status = (ExecutionStatus(RunState.FINISHED, return_code=0) if failure else
              ExecutionStatus(RunState.CANCELLED, output_pending=None if mode == "history" else False))
    closed = []
    original_wait = run_module.wait

    @live_cancel
    async def cancel(record):
        entered.set()
        assert await asyncio.to_thread(release.wait, 5)
        if failure is not None:
            raise failure
        return status

    async def observe(*args, **kwargs):
        observing.set()
        if undispatched or mode == "late":
            return ExecutionStatus(RunState.UNKNOWN), {}
        assert await asyncio.to_thread(entered.wait, 5)
        return status if failure else ExecutionStatus(RunState.RUNNING), {}

    async def close():
        if undispatched:
            draining.set()
            assert release.wait(5)
        else:
            closed.append(pending.done())

    def wait(futures):
        first = not draining.is_set()
        draining.set()
        if first and interrupt_cleanup:
            raise KeyboardInterrupt
        return original_wait(futures)

    if not undispatched:
        execution.cancel = cancel
    if finishing:
        execution._observe = observe
        monkeypatch.setattr(backend_execution, "status_executions",
                            lambda *_: [(0, ExecutionStatus(RunState.FINISHED,
                                                           output_pending=None if mode == "history" else False))])
    else:
        run._call = SimpleNamespace(wait=lambda _: observe(), close=close)
    monkeypatch.setattr(run_module, "wait", wait)
    cancellation = None
    with ThreadPoolExecutor(max_workers=2) as pool:
        def confirm_exit_during_cancel():
            nonlocal cancellation
            assert run._native_scope is None
            cancellation = pool.submit(run.cancel)
            assert entered.wait(5)
            assert run.refresh() == RunState.FINISHED
            assert run.file_state == (RunFileState.READY if mode == "history" else RunFileState.FINALIZING)

        finish = run._finish

        def late_finish(**kwargs):
            confirm_exit_during_cancel()
            return finish(**kwargs)

        try:
            if mode == "history":
                confirm_exit_during_cancel()
            elif mode == "late":
                monkeypatch.setattr(run, "_finish", late_finish)
            observation = pool.submit(run.wait if finishing else lambda: drive_native(run))
            if not finishing:
                assert observing.wait(5)
                if not undispatched:
                    cancellation = pool.submit(run.cancel)
            assert draining.wait(5)
            pending = run._cancel_future
            assert not observation.done()
            if undispatched:
                with pytest.raises(RuntimeError, match="before cancellation was dispatched"):
                    run.cancel()
                assert execution.cancel_calls == 0
            else:
                assert not cancellation.done() and not closed
        finally:
            release.set()
        if undispatched:
            observation.result(timeout=5)
            assert run.state == RunState.UNKNOWN
            run.cancel()
            assert execution.cancel_calls == 1
            return
        if failure is not None:
            with pytest.raises(cancel_error) as caught:
                cancellation.result(timeout=5)
            assert caught.value is failure
        else:
            assert cancellation.result(timeout=5).state is RunState.CANCELLED
        if interrupt_cleanup:
            with pytest.raises(KeyboardInterrupt):
                observation.result(timeout=5)
        else:
            outcome = observation.result(timeout=5)
    assert closed == ([] if finishing else [True])
    assert (run.state, run.record.return_code) == (status.state, status.return_code)
    assert run._native_scope is run._cancel_future is None
    if finishing:
        assert (outcome.state, outcome.return_code, run.file_state) == (status.state, status.return_code, RunFileState.DONE)
        assert observing.is_set() == (mode == "late")


@pytest.mark.parametrize("stage, error_type, queued", [
    ("before_commit", None, True), ("before_commit", OSError, True), ("committed", OSError, True),
    ("before_commit", KeyboardInterrupt, True), ("committed", KeyboardInterrupt, False),
    ("accepted", KeyboardInterrupt, True),
])
def test_submission_checkpoint_races_with_cancellation(stage, error_type, queued, monkeypatch):
    job, execution, request = _controlled_job()
    execution.release.set()
    entered, release = Event(), Event()
    from kkrunner.runs.records import RunRecord

    commit_record, publish = job._commit_record, job._publish_status
    failure = error_type("submission checkpoint failed") if error_type is not None else None
    closed, accepted = [], []

    def interrupt():
        entered.set()
        assert release.wait(5)
        if failure is not None:
            raise failure

    begin = RunRecord.begin_submission

    def before_commit(record):
        interrupt()
        return begin(record)

    def fail(operation, *args, **kwargs):
        result = commit_record(operation, *args, **kwargs)
        if operation is begin:
            interrupt()
        return result

    def commit(status, **kwargs):
        if kwargs.get("backend_id") is not None and not entered.is_set():
            job._call = SimpleNamespace(close=close)
            interrupt()
        return publish(status, **kwargs)

    async def close():
        assert pending is None or pending.done()
        closed.append(True)

    if stage == "accepted":
        monkeypatch.setattr(job, "_publish_status", commit)
    else:
        if stage == "before_commit":
            monkeypatch.setattr(RunRecord, "begin_submission", before_commit)
        else:
            monkeypatch.setattr(job, "_commit_record", fail)
        monkeypatch.setattr(job._output_observers, "finish_bytes",
                            lambda: pytest.fail("No observer was started"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        with released_call(pool, release.set, drive_native, job, request=request, submit_only=stage != "accepted", on_submitted=lambda run: accepted.append(run.backend_id)) as submission:
            assert entered.wait(5)
            cancellation = _queued_cancel(pool, job, monkeypatch) if queued else None
            pending = job._cancel_future
            assert (pending is not None and not pending.done()) == queued
        if failure is None:
            submission.result(timeout=5)
        else:
            with pytest.raises(error_type) as caught:
                submission.result(timeout=5)
            assert caught.value is failure
        if error_type is OSError and stage == "committed":
            with pytest.raises(RuntimeError, match="No execution reference"):
                cancellation.result(timeout=5)
        elif cancellation is not None:
            assert cancellation.result(timeout=5) is None
    assert closed == ([True] if stage == "accepted" else [])
    assert job._native_scope is job._cancel_future is None
    if stage == "accepted" or failure is None:
        assert job.backend_id == "job-1" and accepted == ["job-1"]
        assert execution.cancel_calls == 1 and execution.observation_calls == 0
        if failure is None:
            assert job.state == RunState.QUEUED
    else:
        assert not execution.entered.is_set() and not accepted
        assert job.state == (RunState.CANCELLED if error_type is KeyboardInterrupt or queued and stage == "before_commit"
                             else RunState.SUBMITTING)


def test_stop_racing_native_observer_registration_does_not_follow(monkeypatch):
    job, execution, _ = _controlled_job(already_running=True)
    wait_for_native = run_module.wait_on_client_loop

    def dispatch(*args, **kwargs):
        job.stop_observation()
        return wait_for_native(*args, **kwargs)

    monkeypatch.setattr(run_module, "wait_on_client_loop", dispatch)
    drive_native(job)
    assert execution.observation_calls == 0
    assert job.state == RunState.UNKNOWN
    assert job._observer is None
