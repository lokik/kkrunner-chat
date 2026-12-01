"""Cancellation races across the Run submission and observation boundaries."""

from tests._helpers import execution_configuration, configured_run

from ._helpers import mapped_file_session
from kkrunner import FilePlan
from tests._helpers import native_run, prepare_native_submission, drive_native, live_cancel
from kkrunner.support.client_loop import run_on_client_loop_sync

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from kkrunner import ExecutionSpec, FileSpec, RunFileState, RunState
from kkrunner.backends.contracts import SubmissionNotStarted
from kkrunner.execution import FailurePhase, ExecutionStatus

from kkrunner.runs.run import Run


def _queued_cancel(pool, job, monkeypatch):
    """Start a cancellation and wait for its owner to reach the identity gate."""
    entered = Event()
    original = job._control_lock.wait_for

    def wait_for(*args, **kwargs):
        entered.set()
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(job._control_lock, "wait_for", wait_for)
        request = pool.submit(job.cancel)
        assert entered.wait(5)
    return request


def _join_cancel(pool, job, monkeypatch):
    """Start a second caller and establish that it shares the first result."""
    entered = Event()
    original = job._cancel_future.result

    def result(*args, **kwargs):
        entered.set()
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(job._cancel_future, "result", result)
        request = pool.submit(job.cancel)
        assert entered.wait(5)
    return request


class _ControlledExecution:
    """Minimal native operation fake with a controlled asynchronous submit boundary."""

    def __init__(self, *, fail_submit=False, already_running=False):
        self.native_status = ExecutionStatus(RunState.RUNNING if already_running else RunState.NEW)
        self.fail_submit = fail_submit
        self.entered = Event()
        self.release = Event()
        self.cancelled = Event()
        self.cancel_calls = 0
        self.observation_calls = 0

    def submit(self, record, request, *, submit_only=False, follow_options=None):
        self.entered.set()
        if not self.release.wait(5):
            raise TimeoutError("test did not release submit")
        if self.fail_submit == "unknown":
            raise OSError("submit reply lost")
        if self.fail_submit:
            raise SubmissionNotStarted("submission rejected")
        return "job-1", ExecutionStatus(RunState.QUEUED), None

    async def _observe(self, record, *, follow_options=None):
        self.observation_calls += 1
        if not await asyncio.to_thread(self.cancelled.wait, 5):
            raise TimeoutError("test did not cancel job")
        return ExecutionStatus(RunState.CANCELLED), None, None

    def status(self, backend_id):
        return self.native_status

    @live_cancel
    async def cancel(self, record):
        self.cancel_calls += 1
        self.cancelled.set()

    def close(self):
        return None, None


def _controlled_job(*, fail_submit=False, already_running=False, prepare=True, detached=True, **options):
    execution = _ControlledExecution(fail_submit=fail_submit, already_running=already_running)
    job = native_run(execution, initial_status=execution.native_status,
                     backend_id="job-1" if already_running else None, detached=detached, **options)
    request = None
    if not already_running and prepare:
        request = prepare_native_submission(job, {"argv": ["program"]})
    return job, execution, request


@pytest.mark.parametrize("backend, detached", [("direct", False), ("direct", True), ("kkrunner", True)])
def test_prelaunch_cancellation_preserves_application_input(tmp_path, monkeypatch, backend, detached):
    path = tmp_path / "input"
    path.write_text("data")
    run = configured_run(execution_configuration(backend), 
        ExecutionSpec(("true",), file_plan=FilePlan(
            directory=tmp_path, input_file=path, output_files=("missing.out", "*.result"),
        )),
        detached=detached,
        process_result=lambda outcome: pytest.fail("A cancelled Run cannot process results"),
    )
    def unexpected(*args, **kwargs):
        pytest.fail("A cancelled unsubmitted run must not contact the backend")

    monkeypatch.setattr(run, "_submit_native", unexpected)
    monkeypatch.setattr(run, "_cancel_native", unexpected)
    assert run.cancel() is None
    assert run.backend_id is None
    assert run.record.return_code is None
    assert run.state is RunState.CANCELLED
    assert run.file_state is RunFileState.DONE
    assert not run.record.is_active
    cancelled = run.record
    assert cancelled.finished_at is not None
    assert run.record.files.outputs.captured_at is None
    assert all(entry.availability_state == "skipped" for entry in run.record.files.outputs.entries)
    assert run.cancel() is None
    for start in ((run.run, run.submit) if detached else (run.run,)):
        with pytest.raises(asyncio.CancelledError):
            start()
    assert run.record == cancelled
    run.close()
    assert path.read_text() == "data"


def test_cancellation_during_preprocessing_leaves_cleanup_to_submission(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    entered, release = Event(), Event()
    path = tmp_path / "input"

    def preprocess():
        path.write_text("data")
        entered.set()
        assert release.wait(5)
        assert path.read_text() == "data"

    run = configured_run(execution_configuration(), 
        ExecutionSpec(
            ("true",),
            file_plan=FilePlan(directory=tmp_path, input_file=FileSpec(path, write=True)),
        ), preprocess=preprocess,
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        outcome = pool.submit(run.run)
        try:
            assert entered.wait(5)
            assert run.cancel() is None
            assert run.state is RunState.CANCELLED
            assert run.file_state is RunFileState.PREPROCESSING
            assert path.read_text() == "data"
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            outcome.result(timeout=5)
    assert path.read_text() == "data"
    assert run.backend_id is None
    assert run.file_state is RunFileState.DONE


@pytest.mark.parametrize("submit_only", [False, True])
def test_cancel_during_submit_is_dispatched_after_submission(submit_only, monkeypatch):
    job, execution, request = _controlled_job()
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcome = pool.submit(drive_native, job, request=request, submit_only=submit_only)
        try:
            assert execution.entered.wait(5)
            assert job.state == RunState.SUBMITTING
            assert job.record.state == RunState.SUBMITTING
            assert job.record.return_code is None
            assert job.record.failure_phase is None
            assert job.record.message is None
            cancellation = _queued_cancel(pool, job, monkeypatch)
            assert not cancellation.done()
        finally:
            execution.release.set()
        assert cancellation.result(timeout=5) is None
        outcome.result(timeout=5)
    assert execution.cancel_calls == 1
    assert execution.observation_calls == (0 if submit_only else 1)
    if submit_only:
        assert job.state == RunState.QUEUED
    else:
        assert job.state == RunState.CANCELLED
        assert job.cancel() is None
        assert execution.cancel_calls == 1


@pytest.mark.parametrize("observe", [False, True])
@pytest.mark.parametrize("first_fails", [False, True])
def test_cancel_can_be_retried_while_job_remains_active(observe, first_fails, monkeypatch):
    job, execution, _ = _controlled_job(already_running=True)
    entered, release, observing = Event(), Event(), Event()
    original_observe = execution._observe

    async def observe_job(*args, **kwargs):
        observing.set()
        return await original_observe(*args, **kwargs)

    @live_cancel
    async def cancel(record):
        execution.cancel_calls += 1
        if execution.cancel_calls == 1:
            entered.set()
            assert await asyncio.to_thread(release.wait, 5)
            if first_fails:
                raise OSError("connection lost")
            return ExecutionStatus(RunState.RUNNING)
        execution.cancelled.set()
        return ExecutionStatus(RunState.CANCELLED)

    execution.cancel = cancel
    execution._observe = observe_job
    with ThreadPoolExecutor(max_workers=3) as pool:
        observation = pool.submit(drive_native, job) if observe else None
        try:
            if observe:
                assert observing.wait(5)
            first = pool.submit(job.cancel)
            assert entered.wait(5)
            second = _join_cancel(pool, job, monkeypatch)
            release.set()
            for caller in (first, second):
                if first_fails:
                    with pytest.raises(OSError, match="connection lost"):
                        caller.result(timeout=5)
                else:
                    assert caller.result(timeout=5).state == RunState.RUNNING
            assert job._cancel_future is None
            assert job.cancel().state == RunState.CANCELLED
            assert job._cancel_future is None
            assert execution.cancel_calls == 2
            if observation is not None:
                observation.result(timeout=5)
                assert job.state == RunState.CANCELLED
                assert job.cancel() is None
                assert execution.cancel_calls == 2
        finally:
            release.set()
            execution.cancelled.set()


@pytest.mark.parametrize("in_loop", [False, True])
def test_idle_cancel_publishes_before_resolving_request(in_loop, monkeypatch):
    from threading import get_ident

    job, execution, _ = _controlled_job(already_running=True)
    original = job._record_native
    attempts = []
    caller = get_ident()

    @live_cancel
    async def cancel(record):
        assert record.execution.backend_id == "job-1"
        assert get_ident() != caller
        return ExecutionStatus(RunState.CANCELLED, return_code=1)

    def publish(status, **kwargs):
        assert get_ident() == caller
        attempts.append(status)
        if len(attempts) == 1:
            raise OSError("record publication failed")
        return original(status, **kwargs)

    monkeypatch.setattr(execution, "cancel", cancel)
    monkeypatch.setattr(job, "_record_native", publish)

    async def request():
        return job.cancel()

    def invoke():
        return asyncio.run(request()) if in_loop else job.cancel()

    with pytest.raises(OSError, match="record publication failed"):
        invoke()
    assert job.state is RunState.RUNNING
    assert job._cancel_future is None
    assert invoke().state is RunState.CANCELLED
    assert job._cancel_future is None
    assert job.state is RunState.CANCELLED
    assert len(attempts) == 2


@pytest.mark.parametrize("newer_observation", [False, True])
def test_cancel_reply_uses_native_observation_merge(newer_observation):
    job, execution, _ = _controlled_job(already_running=True)
    run = job
    run._record_native(ExecutionStatus(RunState.UNKNOWN))

    @live_cancel
    async def cancel(record):
        if newer_observation:
            run._record_native(ExecutionStatus(RunState.RUNNING))
        return ExecutionStatus(RunState.QUEUED)

    execution.cancel = cancel
    assert job.cancel().state == RunState.QUEUED
    assert run.state == (RunState.RUNNING if newer_observation else RunState.QUEUED)


def test_cancel_while_observation_closes_reports_undispatched_request():
    job, execution, _ = _controlled_job(already_running=True)
    closing, release_close = Event(), Event()

    async def observe(*args, **kwargs):
        return ExecutionStatus(RunState.UNKNOWN), None, None

    def close():
        closing.set()
        assert release_close.wait(5)
        return None, None

    execution._observe = observe
    execution.close = close
    with ThreadPoolExecutor(max_workers=1) as pool:
        observation = pool.submit(drive_native, job)
        try:
            assert closing.wait(5)
            with pytest.raises(RuntimeError, match="before cancellation was dispatched"):
                job.cancel()
            assert execution.cancel_calls == 0
        finally:
            release_close.set()
        observation.result(timeout=5)
    assert job.state == RunState.UNKNOWN
    job.cancel()
    assert execution.cancel_calls == 1


def test_cancel_without_execution_reference_does_not_leave_unresolved_future():
    execution = _ControlledExecution()
    execution.native_status = ExecutionStatus(RunState.UNKNOWN)
    job = native_run(execution, initial_status=execution.native_status, detached=True)
    with pytest.raises(RuntimeError, match="No execution reference"):
        job.cancel()
    assert execution.cancel_calls == 0


def test_cancel_during_submission_survives_detaching_observation(monkeypatch):
    job, execution, request = _controlled_job()
    with ThreadPoolExecutor(max_workers=2) as pool:
        observation = pool.submit(drive_native, job, request=request)
        try:
            assert execution.entered.wait(5)
            cancellation = _queued_cancel(pool, job, monkeypatch)
            job.stop_observation()
        finally:
            execution.release.set()
            execution.cancelled.set()
        cancellation.result(timeout=5)
        observation.result(timeout=5)
    assert job.state == RunState.UNKNOWN
    assert execution.cancel_calls == 1
    assert execution.observation_calls == 0


def test_cancel_during_uncertain_submission_does_not_claim_success(monkeypatch):
    job, execution, request = _controlled_job(fail_submit="unknown")
    with ThreadPoolExecutor(max_workers=2) as pool:
        submission = pool.submit(drive_native, job, request=request, submit_only=True)
        try:
            assert execution.entered.wait(5)
            cancellation = _queued_cancel(pool, job, monkeypatch)
        finally:
            execution.release.set()
        with pytest.raises(OSError):
            submission.result(timeout=5)
        with pytest.raises(RuntimeError, match="No execution reference"):
            cancellation.result(timeout=5)
    assert job.state == RunState.SUBMITTING
    assert execution.cancel_calls == 0


def test_cancel_before_native_caller_does_not_launch(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    execution = _ControlledExecution()
    client = execution_configuration()
    spec = ExecutionSpec(("program",), file_plan=FilePlan(directory=tmp_path))
    run = native_run(execution, mapped_file_session(client, spec.file_plan), client=client, spec=spec)
    entered, release = Event(), Event()
    original = run._execute_native

    def run_sync(**kwargs):
        entered.set()
        assert release.wait(5)
        return original(**kwargs)

    monkeypatch.setattr(run, "_execute_native", run_sync)
    execution.release.set()
    with ThreadPoolExecutor(max_workers=1) as pool:
        outcome = pool.submit(run.run)
        try:
            assert entered.wait(5)
            assert run.record.state == RunState.NEW
            assert run.cancel() is None
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            outcome.result(timeout=5)
    assert run.record.state == RunState.CANCELLED
    assert execution.cancel_calls == 0
    assert not execution.entered.is_set()


def test_cancel_after_committed_boundary_before_native_submit(tmp_path, monkeypatch):
    execution = _ControlledExecution()
    client = execution_configuration()
    spec = ExecutionSpec(("program",), file_plan=FilePlan(directory=tmp_path))
    run = native_run(execution, mapped_file_session(client, spec.file_plan), client=client, spec=spec)
    entered, release = Event(), Event()
    original = run._monitor_native

    def monitor(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(run, "_monitor_native", monitor)
    execution.release.set()
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcome = pool.submit(run.run)
        try:
            assert entered.wait(5)
            assert run.record.state == RunState.SUBMITTING
            assert run._native_scope == "open"
            cancelled = _queued_cancel(pool, run, monkeypatch)
            assert not cancelled.done()
        finally:
            release.set()
        cancelled.result(timeout=5)
        assert outcome.result(timeout=5).state == RunState.CANCELLED
    assert execution.cancel_calls == 1


def test_native_scope_closes_binding_even_if_monitor_fails_before_backend(tmp_path, monkeypatch):
    execution = _ControlledExecution()
    run = native_run(execution, detached=True)
    request = prepare_native_submission(run, {"directory": str(tmp_path)})
    closed = []

    def monitor(*args, **kwargs):
        assert run._native_scope == "open"
        assert run._output_observers._waiting is None
        raise RuntimeError("native operation failed before backend call")

    def close():
        closed.append((run._observer, run._output_observers._waiting, run._native_scope))
        return None, None

    monkeypatch.setattr(run, "_monitor_native", monitor)
    monkeypatch.setattr(execution, "close", close)
    with pytest.raises(RuntimeError, match="native operation failed"):
        run._execute_native(request=request)
    assert closed == [(None, None, "closing")]
    assert run._native_scope is None
    assert not execution.entered.is_set()


def test_subscription_reused_across_submission_and_observation(monkeypatch):
    from kkrunner.support import client_loop

    run, execution, request = _controlled_job()
    subscription = run._output_observers
    seen = []

    def listener(*_):
        pass

    original = execution.submit

    def unexpected(*args, **kwargs):
        pytest.fail("No subscription waiter exists")

    def submit(*args, **kwargs):
        assert kwargs["submit_only"]
        with monkeypatch.context() as patch:
            patch.setattr(client_loop, "_client_loop", unexpected)
            run.remove_output_listener(listener)
            assert not subscription.enabled
            run.add_output_listener(listener)
            assert subscription.enabled
        return original(*args, **kwargs)

    async def observe(*args, **kwargs):
        assert subscription.enabled
        seen.append(subscription)
        return ExecutionStatus(RunState.FINISHED, return_code=0), None, None

    with monkeypatch.context() as patch:
        patch.setattr(client_loop, "_client_loop", unexpected)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(run.add_output_listener, listener).result(timeout=5)
        assert subscription.enabled
    monkeypatch.setattr(execution, "submit", submit)
    monkeypatch.setattr(execution, "_observe", observe)
    execution.release.set()
    drive_native(run, request=request, submit_only=True)
    assert run._output_observers is subscription
    assert subscription._waiting is None
    drive_native(run)
    assert seen == [subscription]
    assert run._output_observers is subscription
    assert subscription._waiting is None
    with monkeypatch.context() as patch:
        patch.setattr(client_loop, "_client_loop", unexpected)
        run.remove_output_listener(listener)
        assert not subscription.enabled


@pytest.mark.parametrize("idle, cancel_error, interrupt_cleanup", [
    (True, None, False),
    (True, None, True),
    (False, None, True),
    (False, OSError, False),
    (False, SystemExit, False),
])
def test_native_cleanup_drains_dispatched_cancellation(idle, cancel_error, interrupt_cleanup, monkeypatch):
    from kkrunner.runs import run as run_module

    run, execution, _ = _controlled_job(already_running=True)
    entered, release, observing, draining = Event(), Event(), Event(), Event()
    failure = cancel_error("cancel failed") if cancel_error else None
    status = ExecutionStatus(RunState.FINISHED, return_code=0) if failure else ExecutionStatus(RunState.CANCELLED)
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
        assert await asyncio.to_thread(entered.wait, 5)
        return status if failure else ExecutionStatus(RunState.RUNNING), None, None

    def close():
        closed.append(pending.done())
        return None, None

    def wait(futures):
        first = not draining.is_set()
        draining.set()
        if first and interrupt_cleanup:
            raise KeyboardInterrupt
        return original_wait(futures)

    execution.cancel = cancel
    execution._observe = observe
    execution.close = close
    monkeypatch.setattr(run_module, "wait", wait)
    with ThreadPoolExecutor(max_workers=2) as pool:
        if idle:
            cancellation = pool.submit(run.cancel)
        observation = pool.submit(drive_native, run)
        try:
            assert observing.wait(5)
            if not idle:
                cancellation = pool.submit(run.cancel)
            assert draining.wait(5)
            pending = run._cancel_future
            assert not observation.done()
            assert not cancellation.done()
            assert not closed
        finally:
            release.set()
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
            observation.result(timeout=5)
    assert closed == [True]
    assert (run.state, run.record.return_code) == (status.state, status.return_code)


def test_queued_cancel_does_not_contact_backend_after_native_completion(monkeypatch):
    run, execution, request = _controlled_job()
    original_submit = execution.submit

    def submit(*args, **kwargs):
        identity, _, interrupted = original_submit(*args, **kwargs)
        return identity, ExecutionStatus(RunState.FINISHED, return_code=0), interrupted

    execution.submit = submit
    with ThreadPoolExecutor(max_workers=2) as pool:
        submission = pool.submit(drive_native, run, request=request, submit_only=True)
        try:
            assert execution.entered.wait(5)
            cancellation = _queued_cancel(pool, run, monkeypatch)
        finally:
            execution.release.set()
        assert cancellation.result(timeout=5) is None
        submission.result(timeout=5)
    assert execution.cancel_calls == 0
    assert run.state is RunState.FINISHED
    assert run.record.return_code == 0


def test_idle_cancel_uses_record_identity_and_detachment(monkeypatch):
    run, execution, _ = _controlled_job(already_running=True, detached=True)
    before = run.record

    def unexpected(_):
        pytest.fail("Cancellation must use the committed record")

    @live_cancel
    async def cancel(record):
        assert record is before
        return ExecutionStatus(RunState.CANCELLED)

    monkeypatch.setattr(type(run), "backend_id", property(unexpected))
    monkeypatch.setattr(type(run), "detached", property(unexpected))
    monkeypatch.setattr(execution, "cancel", cancel)
    assert run.cancel().state is RunState.CANCELLED


def test_cancel_during_acceptance_commit_dispatches_before_native_cleanup(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import get_ident

    job, execution, request = _controlled_job()
    execution.release.set()
    entered, release = Event(), Event()
    original = job._record_native
    notifications = []
    caller = []

    def publish(status, **kwargs):
        if kwargs.get("backend_id") is not None:
            assert get_ident() == caller[0]
            if not entered.is_set():
                entered.set()
                assert release.wait(5)
                raise KeyboardInterrupt("interrupted acceptance publication")
        return original(status, **kwargs)

    def accepted():
        assert get_ident() == caller[0]
        notifications.append(job.backend_id)

    closed = []

    def close():
        closed.append(execution.cancel_calls)
        return None, None

    monkeypatch.setattr(job, "_record_native", publish)
    monkeypatch.setattr(execution, "close", close)

    def execute():
        caller.append(get_ident())
        job._execute_native(request=request, on_submitted=accepted)

    with ThreadPoolExecutor(max_workers=2) as pool:
        task = pool.submit(execute)
        try:
            assert entered.wait(5)
            cancellation = _queued_cancel(pool, job, monkeypatch)
            assert not cancellation.done()
        finally:
            release.set()
        with pytest.raises(KeyboardInterrupt, match="interrupted acceptance publication"):
            task.result(timeout=5)
        cancellation.result(timeout=5)
    assert notifications == ["job-1"]
    assert job.backend_id == "job-1"
    assert execution.observation_calls == 0
    assert closed == [1]


def test_cancel_during_submission_commit_is_queued_until_backend_acceptance(monkeypatch):
    job, execution, request = _controlled_job()
    execution.release.set()
    entered, release = Event(), Event()
    original = job._begin_native_submission

    def begin(prelaunch=None):
        with job._lock:
            entered.set()
            assert release.wait(5)
            original(prelaunch)

    monkeypatch.setattr(job, "_begin_native_submission", begin)
    with ThreadPoolExecutor(max_workers=3) as pool:
        task = pool.submit(drive_native, job, request=request)
        try:
            assert entered.wait(5)
            assert job.state == RunState.NEW
            cancellation = _queued_cancel(pool, job, monkeypatch)
            other = _join_cancel(pool, job, monkeypatch)
            assert not cancellation.done()
            assert not execution.entered.is_set()
        finally:
            release.set()
        assert cancellation.result(timeout=5) is other.result(timeout=5) is None
        task.result(timeout=5)
    assert execution.cancel_calls == 1
    assert job.state == RunState.CANCELLED


def test_prelaunch_cancel_publication_does_not_hold_native_control_lock(monkeypatch):
    job, execution, request = _controlled_job()
    execution.release.set()
    entered, release, beginning = Event(), Event(), Event()
    publish = job._record_native
    original_begin = job._begin_native_submission

    def slow_publish(status, **kwargs):
        if status.state == RunState.CANCELLED:
            entered.set()
            assert release.wait(5)
        return publish(status, **kwargs)

    def begin(prelaunch=None):
        beginning.set()
        return original_begin(prelaunch)

    monkeypatch.setattr(job, "_record_native", slow_publish)
    monkeypatch.setattr(job, "_begin_native_submission", begin)
    with ThreadPoolExecutor(max_workers=3) as pool:
        cancelled = pool.submit(job.cancel)
        try:
            assert entered.wait(5)
            task = pool.submit(drive_native, job, request=request)
            assert beginning.wait(5)
            assert job._native_scope == "open"
            assert not task.done()
            assert not execution.entered.is_set()
            other = _join_cancel(pool, job, monkeypatch)
            assert not other.done()
        finally:
            release.set()
        assert cancelled.result(timeout=5) is other.result(timeout=5) is None
        with pytest.raises(SubmissionNotStarted, match="cancelled before submission"):
            task.result(timeout=5)
    assert job.state == RunState.CANCELLED
    assert job._cancel_future is None
    assert not execution.entered.is_set()
    assert execution.cancel_calls == 0


def test_native_submission_transaction_runs_on_caller_thread(monkeypatch):
    from threading import get_ident

    job, execution, request = _controlled_job()
    execution.release.set()
    caller = get_ident()
    begin = job._begin_native_submission
    submit = execution.submit

    def commit(prelaunch=None):
        assert get_ident() == caller
        return begin(prelaunch)

    def native_submit(*args, **kwargs):
        assert get_ident() == caller
        assert job.state == RunState.SUBMITTING
        return submit(*args, **kwargs)

    monkeypatch.setattr(job, "_begin_native_submission", commit)
    monkeypatch.setattr(execution, "submit", native_submit)
    drive_native(job, request=request, submit_only=True)
    assert job.state == RunState.QUEUED


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("error_type", [OSError, KeyboardInterrupt])
def test_prelaunch_failure_drains_queued_cancellation_before_scope_release(committed, error_type, monkeypatch):
    job, execution, request = _controlled_job()
    entered, release = Event(), Event()
    begin = job._begin_native_submission
    failure = error_type("submission checkpoint failed")
    closed, flushed = [], []

    def fail(prelaunch=None):
        if committed:
            begin(prelaunch)
        entered.set()
        assert release.wait(5)
        raise failure

    def close():
        assert job._native_scope == "closing"
        assert job._cancel_future is None
        assert pending.done()
        closed.append(True)
        return None, None

    monkeypatch.setattr(job, "_begin_native_submission", fail)
    monkeypatch.setattr(execution, "close", close)
    monkeypatch.setattr(job._output_observers, "finish_bytes",
                        lambda: flushed.append(True))
    with ThreadPoolExecutor(max_workers=2) as pool:
        submission = pool.submit(drive_native, job, request=request, submit_only=True)
        try:
            assert entered.wait(5)
            cancellation = _queued_cancel(pool, job, monkeypatch)
            pending = job._cancel_future
            assert pending is not None and not pending.done()
        finally:
            release.set()
        with pytest.raises(error_type) as caught:
            submission.result(timeout=5)
        assert caught.value is failure
        if error_type is KeyboardInterrupt:
            assert cancellation.result(timeout=5) is None
            assert job.state == RunState.CANCELLED
        else:
            with pytest.raises(RuntimeError, match="No execution reference"):
                cancellation.result(timeout=5)
            assert job.state == (RunState.SUBMITTING if committed else RunState.NEW)
    assert closed == [True]
    assert not flushed
    assert job._native_scope is None
    assert not execution.entered.is_set()


def test_interrupted_submission_transaction_never_calls_native_backend(monkeypatch):
    job, execution, request = _controlled_job()
    begin = job._begin_native_submission

    def interrupt(prelaunch=None):
        begin(prelaunch)
        raise KeyboardInterrupt

    monkeypatch.setattr(job, "_begin_native_submission", interrupt)
    with pytest.raises(KeyboardInterrupt):
        drive_native(job, request=request, submit_only=True)
    assert job.state == RunState.CANCELLED
    assert job._native_scope is None
    assert not execution.entered.is_set()

def test_native_observation_and_notification_commit_on_caller(monkeypatch):
    from threading import get_ident

    job, execution, request = _controlled_job()
    execution.release.set()
    caller = get_ident()
    events = []
    publish = job._record_native

    def commit(status, **kwargs):
        assert get_ident() == caller
        if status.state.is_terminal:
            events.append("terminal")
        elif kwargs.get("backend_id") is not None:
            events.append("identity")
        return publish(status, **kwargs)

    def accepted():
        assert get_ident() == caller
        assert job.backend_id == "job-1"
        events.append("accepted")

    async def observe(*args, **kwargs):
        assert get_ident() != caller
        events.append("observe")
        return ExecutionStatus(RunState.FINISHED, return_code=0), None, None

    def close():
        assert get_ident() == caller
        events.append("close")
        return None, None

    def finish_bytes():
        assert get_ident() == caller
        events.append("finish")

    monkeypatch.setattr(job, "_record_native", commit)
    monkeypatch.setattr(execution, "_observe", observe)
    monkeypatch.setattr(execution, "close", close)
    monkeypatch.setattr(job._output_observers, "finish_bytes", finish_bytes)
    job._execute_native(request=request, on_submitted=accepted)
    assert events == ["identity", "accepted", "observe", "terminal", "close", "finish"]
    assert job.state == RunState.FINISHED


@pytest.mark.parametrize("submit_only", [False, True])
@pytest.mark.parametrize("queued", [False, True])
def test_submission_callback_can_wait_for_cancellation(monkeypatch, submit_only, queued):
    job, execution, request = _controlled_job()
    events = []

    @live_cancel
    async def cancel(record):
        execution.cancel_calls += 1
        execution.cancelled.set()
        events.append("cancelled")
        return ExecutionStatus(RunState.CANCELLED)

    def accepted():
        assert job.backend_id == "job-1"
        job.cancel()
        assert job.state == RunState.CANCELLED
        events.append("notified")

    def close():
        events.append("closed")
        return None, None

    monkeypatch.setattr(execution, "cancel", cancel)
    monkeypatch.setattr(execution, "close", close)
    with ThreadPoolExecutor(max_workers=2) as pool:
        task = pool.submit(job._execute_native, request=request, on_submitted=accepted,
                           submit_only=submit_only)
        try:
            assert execution.entered.wait(5)
            pending = _queued_cancel(pool, job, monkeypatch) if queued else None
        finally:
            execution.release.set()
        task.result(timeout=5)
        if pending is not None:
            assert pending.result(timeout=5).state == RunState.CANCELLED
    assert events == ["cancelled", "notified", "closed"]
    assert execution.cancel_calls == 1
    assert job.state == RunState.CANCELLED
    assert job._native_scope is None


@pytest.mark.parametrize("publication_error", [OSError, KeyboardInterrupt])
def test_prelaunch_wait_does_not_raise_cancellation_publication_error(publication_error):
    from concurrent.futures import Future

    job, execution, _ = _controlled_job()
    future = Future()
    future.set_running_or_notify_cancel()
    error = publication_error("cancellation publication failed")
    future.set_exception(error)

    job._begin_native_submission(future)
    assert job.state == RunState.SUBMITTING
    assert future.exception() is error
    assert not execution.entered.is_set()


def test_prelaunch_wait_propagates_its_own_interrupt(monkeypatch):
    from concurrent.futures import Future
    from kkrunner.runs import run as run_module

    job, execution, _ = _controlled_job()
    future = Future()
    future.set_running_or_notify_cancel()

    def interrupt(futures):
        assert tuple(futures) == (future,)
        raise KeyboardInterrupt

    monkeypatch.setattr(run_module, "wait", interrupt)
    with pytest.raises(KeyboardInterrupt):
        job._begin_native_submission(future)
    assert job.state == RunState.NEW
    assert not execution.entered.is_set()


def test_cancellation_rejected_on_shared_client_loop():
    job, execution, _ = _controlled_job(already_running=True)

    async def exercise():
        with pytest.raises(RuntimeError, match="Blocking KKRunner operations"):
            job.cancel()

    run_on_client_loop_sync(exercise)
    assert job._cancel_future is None
    assert execution.cancel_calls == 0


def test_native_observer_retires_before_terminal_publication(monkeypatch):
    job, execution, _ = _controlled_job(already_running=True)
    execution.cancelled.set()
    publish = job._record_received
    seen = []

    def record(status, **facts):
        assert job._observer is None
        job.stop_observation()
        seen.append(status.state)
        return publish(status, **facts)

    monkeypatch.setattr(job, "_record_received", record)
    drive_native(job)
    assert seen == [RunState.CANCELLED]
    assert job.state == RunState.CANCELLED
    assert job._observer is None


def test_stop_racing_native_observer_registration_does_not_follow(monkeypatch):
    from kkrunner.runs import run as run_module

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


def test_confirmed_cancellation_is_committed_on_requester_after_publication_interrupt(monkeypatch):
    run, binding, _ = _controlled_job(already_running=True)
    from threading import get_ident
    caller = get_ident()
    status = ExecutionStatus(RunState.CANCELLED, return_code=-15)
    interruption = KeyboardInterrupt("publication interrupted")
    calls = []
    attempts = []
    original = run._publish_cancellation

    @live_cancel
    async def cancel(record):
        assert get_ident() != caller
        calls.append(record.execution.backend_id)
        return status

    def publish(reply, before):
        assert get_ident() == caller
        attempts.append(reply)
        if len(attempts) == 1:
            raise interruption
        return original(reply, before)

    monkeypatch.setattr(binding, "cancel", cancel)
    monkeypatch.setattr(run, "_publish_cancellation", publish)
    with pytest.raises(KeyboardInterrupt) as caught:
        run.cancel()
    assert caught.value is interruption
    assert calls == ["job-1"]
    assert attempts == [status, status]
    assert run.state is RunState.CANCELLED
    assert run.record.return_code == -15
    assert run._cancel_future is None
    assert run.cancel() is None


@pytest.mark.parametrize("fails", [False, True])
def test_interrupted_requester_does_not_replace_shared_outcome(monkeypatch, fails):
    from kkrunner.support import client_loop

    run, binding, _ = _controlled_job(already_running=True)
    entered, release = Event(), Event()
    status = ExecutionStatus(RunState.CANCELLED, return_code=-15)
    interruption = KeyboardInterrupt("requester interrupted")
    failure = OSError("native cancellation failed")
    calls = []
    original_wait = client_loop.wait_on_client_loop

    @live_cancel
    async def cancel(record):
        import asyncio
        calls.append(record.execution.backend_id)
        entered.set()
        assert await asyncio.to_thread(release.wait, 5)
        if fails:
            raise failure
        return status

    def wait_for_native(*args, **kwargs):
        assert kwargs["cancel_on_interrupt"] is False
        value, error, interrupted = original_wait(*args, **kwargs)
        assert interrupted is None
        return value, error, interruption

    monkeypatch.setattr(binding, "cancel", cancel)
    monkeypatch.setattr(client_loop, "wait_on_client_loop", wait_for_native)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(run.cancel)
        try:
            assert entered.wait(5)
            second = _join_cancel(pool, run, monkeypatch)
        finally:
            release.set()
        with pytest.raises(KeyboardInterrupt) as caught:
            first.result(timeout=5)
        assert caught.value is interruption
        if fails:
            assert caught.value.__cause__ is failure
            with pytest.raises(OSError) as shared:
                second.result(timeout=5)
            assert shared.value is failure
        else:
            assert second.result(timeout=5) == status
    assert calls == ["job-1"]
    assert run.state is (RunState.RUNNING if fails else RunState.CANCELLED)
    assert run.record.return_code == (None if fails else -15)
    assert run._cancel_future is None
