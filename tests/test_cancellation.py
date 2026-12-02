"""Cancellation races across the Run submission and observation boundaries."""

from kkrunner.support import client_loop
from threading import get_ident
from kkrunner.runs import run as run_module
from tests._helpers import execution_configuration, configured_run, ordinary_outputs

from tests._helpers import native_run, prepare_native_submission, drive_native, live_cancel
from kkrunner.support.client_loop import run_on_client_loop_sync

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from kkrunner import ExecutionSpec, FileSpec, RunFileState, RunState
from kkrunner.backends.contracts import SubmissionNotStarted
from kkrunner.execution import ExecutionStatus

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
        return ExecutionStatus(RunState.CANCELLED), {}

    def status(self, backend_id):
        return self.native_status

    @live_cancel
    async def cancel(self, record):
        self.cancel_calls += 1
        self.cancelled.set()

    def close(self):
        return None, None, None


def _controlled_job(*, fail_submit=False, already_running=False, prepare=True, detached=True, **options):
    execution = _ControlledExecution(fail_submit=fail_submit, already_running=already_running)
    job = native_run(execution, initial_status=execution.native_status,
                     backend_id="job-1" if already_running else None, detached=detached, **options)
    request = None
    if not already_running and prepare:
        request = prepare_native_submission(job, {"argv": ["program"]})
    return job, execution, request


@pytest.mark.parametrize("backend, detached, remote", [
    ("direct", False, False), ("kkrunner", True, False), ("kkrunner", True, True),
])
def test_prelaunch_cancellation_preserves_application_input(tmp_path, monkeypatch, backend, detached, remote):
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget
    path = tmp_path / "input"
    path.write_text("data")
    previous = tmp_path / "out"
    previous.write_text("previous output")
    run = configured_run(execution_configuration(backend, target=SshTarget("cluster") if remote else None),
        ExecutionSpec.from_declarations(("true",),
            directory=tmp_path, input_file=path, output_file=previous, output_files=("missing.out", "*.result"),
            mapping=FileMapping(tmp_path, "~", shared_filesystem=True) if remote else None,
        ),
        detached=detached,
        process_result=lambda outcome: pytest.fail("A cancelled Run cannot process results"),
    )
    def unexpected(*args, **kwargs):
        pytest.fail("A cancelled unsubmitted run must not contact the backend")

    monkeypatch.setattr(run, "_submit_native", unexpected)
    monkeypatch.setattr(run, "_cancel_native", unexpected)
    if remote:
        monkeypatch.setattr(SshTarget, "resolve_path", unexpected)
        monkeypatch.setattr(SshTarget, "call", unexpected)
        assert run.record.files.mapping is None
    assert run.cancel() is None
    assert run.backend_id is None
    assert run.record.return_code is None
    assert run.state is RunState.CANCELLED
    assert run.file_state is RunFileState.DONE
    assert not run.record.is_active
    cancelled = run.record
    assert cancelled.finished_at == cancelled.updated_at
    assert run.record.files.outputs.captured_at is None
    assert all(entry.availability_state == "skipped" for entry in ordinary_outputs(run.record.files.outputs))
    assert run.cancel() is None
    for start in ((run.run, run.submit) if detached else (run.run,)):
        with pytest.raises(asyncio.CancelledError):
            start()
    assert run.record == cancelled
    if remote:
        assert run.record is cancelled
        assert run.record.store is run.record.files.mapping is run.record.execution.directory.remote is None
        assert run.record.files.outputs.stdout.remote_path is None
    run.close()
    assert path.read_text() == "data" and previous.read_text() == "previous output"
    assert cancelled.files.outputs.stdout.availability_state == "skipped"


@pytest.mark.parametrize("mode", ["submit_only", "stop", "unknown", "finished", "rejected"])
def test_queued_cancellation_uses_confirmed_submission_facts(mode, monkeypatch):
    job, execution, request = _controlled_job(fail_submit="unknown" if mode == "unknown" else mode == "rejected")
    submit_only = mode != "stop"
    if mode == "finished":
        submit = execution.submit

        def finished(*args, **kwargs):
            identity, _, interrupted = submit(*args, **kwargs)
            return identity, ExecutionStatus(RunState.FINISHED, return_code=0), interrupted

        execution.submit = finished

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcome = pool.submit(drive_native, job, request=request, submit_only=submit_only)
        try:
            assert execution.entered.wait(5)
            assert job.state == RunState.SUBMITTING
            assert job.backend_id is None
            cancellation = _queued_cancel(pool, job, monkeypatch)
            assert not cancellation.done()
            if mode == "stop":
                job.stop_observation()
        finally:
            execution.release.set()
        if mode == "rejected":
            with pytest.raises(SubmissionNotStarted, match="submission rejected"):
                outcome.result(timeout=5)
            assert cancellation.result(timeout=5) is None
        elif mode == "unknown":
            with pytest.raises(OSError, match="submit reply lost"):
                outcome.result(timeout=5)
            with pytest.raises(RuntimeError, match="No execution reference"):
                cancellation.result(timeout=5)
        else:
            assert cancellation.result(timeout=5) is None
            outcome.result(timeout=5)
    assert execution.cancel_calls == int(mode not in ("unknown", "finished", "rejected"))
    assert execution.observation_calls == 0
    assert job.state == {
        "submit_only": RunState.QUEUED,
        "stop": RunState.UNKNOWN, "unknown": RunState.SUBMITTING, "finished": RunState.FINISHED,
        "rejected": RunState.FAILED,
    }[mode]
    assert job.record.return_code == (0 if mode == "finished" else None)
    if mode == "finished":
        assert job.cancel() is None
        assert execution.cancel_calls == 0


@pytest.mark.parametrize("observe, first_outcome, interrupted", [
    (False, "running", False), (True, "error", False),
    (False, "cancelled", True), (False, "error", True), (False, "finished", False),
    *((False, stage, False) for stage in ("publish_error", "publish_error_loop", "publish_interrupt")),
])
def test_concurrent_cancellation_shares_result_and_allows_retry(observe, first_outcome, interrupted, monkeypatch):
    job, execution, _ = _controlled_job(already_running=True)
    entered, release, observing = Event(), Event(), Event()
    publication = first_outcome.startswith("publish")
    failure = OSError("publication failed" if publication else "connection lost")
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
        if execution.cancel_calls == 1:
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
        original = job._publish_observation

        def publish(reply, before):
            assert get_ident() == requester
            attempts.append(reply)
            if len(attempts) == 1:
                raise interruption if first_outcome == "publish_interrupt" else failure
            return original(reply, before)

        monkeypatch.setattr(job, "_publish_observation", publish)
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
                elif first_outcome in ("error", "publish_error", "publish_error_loop"):
                    with pytest.raises(OSError) as caught:
                        caller.result(timeout=5)
                    assert caught.value is failure
                else:
                    assert caller.result(timeout=5) == (
                        ExecutionStatus(RunState.RUNNING) if first_outcome == "running" else status
                    )
            assert execution.cancel_calls == 1
            retry = first_outcome in ("running", "error", "publish_error", "publish_error_loop")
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


@pytest.mark.parametrize("idle, cancel_error, interrupt_cleanup", [
    (True, None, False),
    (False, None, True),
    (False, OSError, False),
    (False, SystemExit, False),
    ("undispatched", None, False),
])
def test_native_cleanup_drains_dispatched_cancellation(idle, cancel_error, interrupt_cleanup, monkeypatch):
    run, execution, _ = _controlled_job(already_running=True)
    undispatched = idle == "undispatched"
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
        if undispatched:
            return ExecutionStatus(RunState.UNKNOWN), {}
        assert await asyncio.to_thread(entered.wait, 5)
        return status if failure else ExecutionStatus(RunState.RUNNING), {}

    def close():
        if undispatched:
            draining.set()
            assert release.wait(5)
        else:
            closed.append(pending.done())
        return None, None, None

    def wait(futures):
        first = not draining.is_set()
        draining.set()
        if first and interrupt_cleanup:
            raise KeyboardInterrupt
        return original_wait(futures)

    if not undispatched:
        execution.cancel = cancel
    execution._observe = observe
    execution.close = close
    monkeypatch.setattr(run_module, "wait", wait)
    with ThreadPoolExecutor(max_workers=2) as pool:
        if idle is True:
            cancellation = pool.submit(run.cancel)
        observation = pool.submit(drive_native, run)
        try:
            assert observing.wait(5)
            if not idle:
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
            observation.result(timeout=5)
    assert closed == [True]
    assert (run.state, run.record.return_code) == (status.state, status.return_code)


@pytest.mark.parametrize("stage, error_type, queued", [
    ("before_commit", OSError, True), ("committed", OSError, True),
    ("before_commit", KeyboardInterrupt, True), ("committed", KeyboardInterrupt, False),
    ("accepted", KeyboardInterrupt, True),
])
def test_interrupted_submission_publication_drains_queued_cancellation(stage, error_type, queued, monkeypatch):
    job, execution, request = _controlled_job()
    execution.release.set()
    entered, release = Event(), Event()
    begin, publish = job._begin_native_submission, job._record_native
    failure = error_type("submission checkpoint failed")
    closed, accepted = [], []

    def interrupt():
        entered.set()
        assert release.wait(5)
        raise failure

    def fail(prelaunch=None):
        if stage == "committed":
            begin(prelaunch)
        interrupt()

    def commit(status, **kwargs):
        if kwargs.get("backend_id") is not None and not entered.is_set():
            interrupt()
        return publish(status, **kwargs)

    def close():
        assert pending is None or pending.done()
        closed.append(True)
        return None, None, None

    if stage == "accepted":
        monkeypatch.setattr(job, "_record_native", commit)
    else:
        monkeypatch.setattr(job, "_begin_native_submission", fail)
        monkeypatch.setattr(job._output_observers, "finish_bytes",
                            lambda: pytest.fail("No observer was started"))
    monkeypatch.setattr(execution, "close", close)
    with ThreadPoolExecutor(max_workers=2) as pool:
        submission = pool.submit(job._execute_native, request=request, submit_only=stage != "accepted",
                                 on_submitted=lambda: accepted.append(job.backend_id))
        try:
            assert entered.wait(5)
            cancellation = _queued_cancel(pool, job, monkeypatch) if queued else None
            pending = job._cancel_future
            assert (pending is not None and not pending.done()) == queued
        finally:
            release.set()
        with pytest.raises(error_type) as caught:
            submission.result(timeout=5)
        assert caught.value is failure
        if error_type is OSError:
            with pytest.raises(RuntimeError, match="No execution reference"):
                cancellation.result(timeout=5)
        elif cancellation is not None:
            cancellation.result(timeout=5)
    assert closed == [True] and job._native_scope is None
    if stage == "accepted":
        assert job.backend_id == "job-1" and accepted == ["job-1"]
        assert execution.cancel_calls == 1 and execution.observation_calls == 0
    else:
        assert not execution.entered.is_set() and not accepted
        assert job.state == (RunState.CANCELLED if error_type is KeyboardInterrupt else
                             RunState.SUBMITTING if stage == "committed" else RunState.NEW)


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
