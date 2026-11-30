"""Cancellation races across the Run submission and observation boundaries."""

from kkrunner import FilePlan
from tests._helpers import native_run, prepare_native_submission, drive_native, native_observation
from kkrunner.support.client_loop import run_on_client_loop_sync

import asyncio
from threading import Event, Thread

import pytest

from kkrunner import ExecutionSpec, FileSpec, RunState
from kkrunner.backends.contracts import SubmissionNotStarted
from kkrunner.execution import FailurePhase, ExecutionStatus
from kkrunner.client import ExecutionClient
from kkrunner.runs.run import Run


async def _wait_until(predicate):
    async def ready():
        while not predicate():
            await asyncio.sleep(0)

    await asyncio.wait_for(ready(), 5)


class _ControlledExecution:
    """Minimal backend binding with a controlled asynchronous submit boundary."""

    def __init__(self, *, fail_submit=False, already_running=False):
        self.native_status = ExecutionStatus(RunState.RUNNING if already_running else RunState.NEW)
        self.fail_submit = fail_submit
        self.entered = Event()
        self.release = Event()
        self.cancelled = Event()
        self.cancel_calls = 0
        self.observation_calls = 0

    async def submit(self, request, on_output, *, output_requested=None, submit_only=False, local_io=None, follow_options=None, detached=None):
        self.entered.set()
        if not await asyncio.to_thread(self.release.wait, 5):
            raise TimeoutError("test did not release submit")
        if self.fail_submit == "unknown":
            raise OSError("submit reply lost")
        if self.fail_submit:
            raise SubmissionNotStarted("submission rejected")
        return "job-1", ExecutionStatus(RunState.QUEUED)

    async def observe(self, backend_id, on_output, *, output_requested=None, follow_options=None, detached=None):
        self.observation_calls += 1
        if not await asyncio.to_thread(self.cancelled.wait, 5):
            raise TimeoutError("test did not cancel job")
        return ExecutionStatus(RunState.CANCELLED), None

    async def status(self, backend_id):
        return self.native_status

    async def cancel(self, backend_id, *, detached):
        self.cancel_calls += 1
        self.cancelled.set()

    async def stop_observation(self):
        pass

    async def close(self):
        pass


def _controlled_job(*, fail_submit=False, already_running=False, prepare=True, detached=True, **options):
    execution = _ControlledExecution(fail_submit=fail_submit, already_running=already_running)
    job = native_run(execution, initial_status=execution.native_status,
                     backend_id="job-1" if already_running else None, detached=detached, **options)
    request = None
    if not already_running and prepare:
        request = prepare_native_submission(job, {"argv": ["program"]})
    return job, execution, request


def test_public_run_latches_cancel_before_submit(tmp_path):
    job, execution, _ = _controlled_job(prepare=False)
    run = job
    run.cancel().result(timeout=3)
    assert run.state is RunState.CANCELLED
    assert not execution.entered.is_set()
    with pytest.raises(asyncio.CancelledError):
        run.run()
    assert not execution.entered.is_set()


def test_prelaunch_cancellation_preserves_application_input(tmp_path):
    path = tmp_path / "input"
    path.write_text("data")
    run = ExecutionClient().create_run(
        ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path, input_file=path)),
    )
    assert run.cancel().result(timeout=5) is None
    assert run.state is RunState.CANCELLED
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

    run = ExecutionClient().create_run(
        ExecutionSpec(
            ("true",),
            file_plan=FilePlan(directory=tmp_path, input_file=FileSpec(path, write=True)),
        ), preprocess=preprocess,
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        outcome = pool.submit(run.run)
        try:
            assert entered.wait(5)
            assert run.cancel().result(timeout=5) is None
            assert run.state is RunState.CANCELLED
            assert path.read_text() == "data"
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            outcome.result(timeout=5)
    assert path.read_text() == "data"
    assert run.backend_id is None


@pytest.mark.parametrize("submit_only", [False, True])
def test_cancel_during_submit_is_dispatched_after_submission(submit_only):
    job, execution, request = _controlled_job()
    errors = []

    def submit():
        try:
            drive_native(job, request=request, submit_only=submit_only)
        except BaseException as exc:
            errors.append(exc)

    thread = Thread(target=submit, daemon=True)
    thread.start()
    try:
        assert execution.entered.wait(5)
        assert job.state == RunState.SUBMITTING
        assert job.record.observed_status() == ExecutionStatus(RunState.SUBMITTING)
        future = job.cancel()
    finally:
        execution.release.set()
    thread.join(5)
    assert not thread.is_alive()
    assert not errors
    assert future.result(timeout=5) is None
    assert execution.cancel_calls == 1
    assert execution.observation_calls == (0 if submit_only else 1)
    if submit_only:
        assert job.state is RunState.QUEUED
    else:
        assert job.state is RunState.CANCELLED
        assert job.cancel().result(timeout=5) is None
        assert execution.cancel_calls == 1


def test_attached_job_observes_only_in_the_caller():
    job, execution, _ = _controlled_job(already_running=True)
    assert execution.observation_calls == 0
    execution.cancelled.set()
    run = job
    result = run.wait()
    assert result.state == RunState.CANCELLED
    assert run.result is result
    assert execution.observation_calls == 1


@pytest.mark.parametrize("observe", [False, True])
@pytest.mark.parametrize("first_fails", [False, True])
def test_cancel_can_be_retried_while_job_remains_active(observe, first_fails):
    job, execution, _ = _controlled_job(already_running=True)
    entered, release = Event(), Event()

    async def cancel(backend_id, *, detached):
        execution.cancel_calls += 1
        if execution.cancel_calls == 1:
            entered.set()
            if not await asyncio.to_thread(release.wait, 5):
                raise TimeoutError("test did not release cancellation")
            if first_fails:
                raise OSError("connection lost")
            return ExecutionStatus(RunState.RUNNING)
        execution.cancelled.set()
        return ExecutionStatus(RunState.CANCELLED)

    execution.cancel = cancel
    async def scenario():
        observation = asyncio.create_task(asyncio.to_thread(job._execute_native, follow_options=native_observation(job))) if observe else None
        try:
            if observation is not None:
                await _wait_until(lambda: job._observer is not None)
            first = job.cancel()
            assert await asyncio.to_thread(entered.wait, 5)
            assert job.cancel() is first
            release.set()
            if first_fails:
                with pytest.raises(OSError, match="connection lost"):
                    await asyncio.wrap_future(first)
            else:
                assert (await asyncio.wrap_future(first)).state == RunState.RUNNING
            second = job.cancel()
            assert second is not first
            assert (await asyncio.wrap_future(second)).state == RunState.CANCELLED
            assert execution.cancel_calls == 2
            if observation is not None:
                await observation
                assert job.state == RunState.CANCELLED
                await asyncio.wrap_future(job.cancel())
                assert execution.cancel_calls == 2
        finally:
            release.set()
            execution.cancelled.set()
            if observation is not None:
                await observation

    run_on_client_loop_sync(scenario)



@pytest.mark.parametrize("in_loop", [False, True])
def test_idle_cancel_publishes_before_resolving_request(in_loop, monkeypatch):
    job, execution, _ = _controlled_job(already_running=True)
    run = job
    original = run._record_native
    attempts = []

    async def cancel(backend_id, *, detached):
        assert backend_id == "job-1"
        return ExecutionStatus(RunState.CANCELLED, return_code=1)

    def publish(status, **kwargs):
        attempts.append(status)
        if len(attempts) == 1:
            raise OSError("record publication failed")
        return original(status, **kwargs)

    monkeypatch.setattr(execution, "cancel", cancel)
    monkeypatch.setattr(run, "_record_native", publish)

    async def request():
        return await asyncio.wrap_future(job.cancel())

    def invoke():
        return asyncio.run(request()) if in_loop else job.cancel().result(timeout=5)

    with pytest.raises(OSError, match="record publication failed"):
        invoke()
    assert run.state is RunState.RUNNING
    assert invoke().state is RunState.CANCELLED
    assert run.state is RunState.CANCELLED
    assert len(attempts) == 2
    assert run._cancel_task is None


@pytest.mark.parametrize("newer_observation", [False, True])
def test_cancel_reply_uses_native_observation_merge(newer_observation):
    job, execution, _ = _controlled_job(already_running=True)
    run = job
    run._record_native(ExecutionStatus(RunState.UNKNOWN))

    async def cancel(backend_id, *, detached):
        if newer_observation:
            run._record_native(ExecutionStatus(RunState.RUNNING))
        return ExecutionStatus(RunState.QUEUED)

    execution.cancel = cancel
    assert job.cancel().result(timeout=5).state == RunState.QUEUED
    assert run.state == (RunState.RUNNING if newer_observation else RunState.QUEUED)


def test_cancel_while_observation_closes_reports_undispatched_request():
    job, execution, _ = _controlled_job(already_running=True)
    closing, release_close = Event(), Event()

    async def observe(backend_id, on_output, *, output_requested=None, follow_options=None, detached=None):
        return ExecutionStatus(RunState.UNKNOWN), None

    async def close():
        closing.set()
        if not await asyncio.to_thread(release_close.wait, 5):
            raise TimeoutError("test did not release close")

    execution.observe = observe
    execution.close = close
    thread = Thread(target=drive_native, args=(job,), daemon=True)
    thread.start()
    try:
        assert closing.wait(5)
        future = job.cancel()
        release_close.set()
        with pytest.raises(RuntimeError, match="before cancellation was dispatched"):
            future.result(timeout=5)
        thread.join(5)
        assert not thread.is_alive()
        assert job.state == RunState.UNKNOWN
        assert execution.cancel_calls == 0
        job.cancel().result(timeout=5)
        assert execution.cancel_calls == 1
    finally:
        release_close.set()


def test_cancel_without_execution_reference_does_not_leave_unresolved_future():
    execution = _ControlledExecution()
    execution.native_status = ExecutionStatus(RunState.UNKNOWN)
    job = native_run(execution, initial_status=execution.native_status, detached=True)
    with pytest.raises(RuntimeError, match="No execution reference"):
        job.cancel().result(timeout=5)
    assert execution.cancel_calls == 0


def test_cancel_during_submission_survives_detaching_observation():
    job, execution, request = _controlled_job()
    thread = Thread(target=drive_native, args=(job,), kwargs={"request": request}, daemon=True)
    thread.start()
    try:
        assert execution.entered.wait(5)
        future = job.cancel()
        job.stop_observation()
        execution.release.set()
        future.result(timeout=5)
        thread.join(5)
        assert not thread.is_alive()
        assert job.state == RunState.UNKNOWN
        assert execution.cancel_calls == 1
        assert execution.observation_calls == 0
    finally:
        execution.release.set()
        execution.cancelled.set()
        thread.join(5)


def test_cancel_during_uncertain_submission_does_not_claim_success():
    job, execution, request = _controlled_job(fail_submit="unknown")
    errors = []

    def submit():
        try:
            drive_native(job, request=request, submit_only=True)
        except BaseException as exc:
            errors.append(exc)

    thread = Thread(target=submit, daemon=True)
    thread.start()
    try:
        assert execution.entered.wait(5)
        future = job.cancel()
    finally:
        execution.release.set()
    thread.join(5)
    assert not thread.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], OSError)
    assert job.state == RunState.SUBMITTING
    with pytest.raises(RuntimeError, match="before cancellation was dispatched"):
        future.result(timeout=5)
    assert execution.cancel_calls == 0


def test_observation_cleanup_waits_for_cancellation_dispatched_while_idle():
    job, execution, _ = _controlled_job(already_running=True)

    async def scenario():
        entered, release, observed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        closed = []

        async def cancel(backend_id, *, detached):
            entered.set()
            await release.wait()
            return ExecutionStatus(RunState.CANCELLED)

        async def observe(backend_id, on_output, *, output_requested=None, follow_options=None, detached=None):
            observed.set()
            return ExecutionStatus(RunState.CANCELLED), None

        async def close():
            closed.append(future.done())

        execution.cancel = cancel
        execution.observe = observe
        execution.close = close
        future = job.cancel()
        observation = None
        try:
            await asyncio.wait_for(entered.wait(), 5)
            observation = asyncio.create_task(asyncio.to_thread(job._execute_native, follow_options=native_observation(job)))
            await asyncio.wait_for(observed.wait(), 5)
            assert not closed
            assert not observation.done()
        finally:
            release.set()
            await asyncio.wait_for(asyncio.wrap_future(future), 5)
            if observation is not None:
                await asyncio.wait_for(observation, 5)
        assert closed == [True]
        assert job.state == RunState.CANCELLED

    run_on_client_loop_sync(scenario)


def test_cancel_before_native_caller_does_not_launch(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    execution = _ControlledExecution()
    client = ExecutionClient()
    spec = ExecutionSpec(("program",), file_plan=FilePlan(directory=tmp_path))
    run = native_run(execution, client.file_session(spec.file_plan), client=client, spec=spec)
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
            cancelled = run.cancel()
            assert cancelled.done()
        finally:
            release.set()
        cancelled.result(timeout=5)
        with pytest.raises(asyncio.CancelledError):
            outcome.result(timeout=5)
    assert run.record.state == RunState.CANCELLED
    assert execution.cancel_calls == 0
    assert not execution.entered.is_set()


def test_cancel_after_committed_boundary_before_native_submit(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    execution = _ControlledExecution()
    client = ExecutionClient()
    spec = ExecutionSpec(("program",), file_plan=FilePlan(directory=tmp_path))
    run = native_run(execution, client.file_session(spec.file_plan), client=client, spec=spec)
    entered, release = Event(), Event()
    original = run._monitor_native

    def monitor(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(run, "_monitor_native", monitor)
    execution.release.set()
    with ThreadPoolExecutor(max_workers=1) as pool:
        outcome = pool.submit(run.run)
        try:
            assert entered.wait(5)
            assert run.record.state == RunState.SUBMITTING
            assert run._native_scope == "open"
            with monkeypatch.context() as patch:
                patch.setattr("kkrunner.runs.run.schedule_on_client_loop",
                              lambda *args, **kwargs: pytest.fail("Acceptance owns cancellation dispatch"))
                cancelled = run.cancel()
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
        assert run._output_requested is not None
        raise RuntimeError("native operation failed before backend call")

    async def close():
        closed.append((run._observer, run._output_requested, run._native_scope))

    monkeypatch.setattr(run, "_monitor_native", monitor)
    monkeypatch.setattr(execution, "close", close)
    with pytest.raises(RuntimeError, match="native operation failed"):
        run._execute_native(request=request, follow_options=native_observation(run))
    assert closed == [(None, None, "closing")]
    assert run._native_scope is None
    assert not execution.entered.is_set()


def test_listener_registered_during_native_scope_initialization(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import kkrunner.runs.run as run_module
    from kkrunner.client.contracts import OutputSubscription

    execution = _ControlledExecution()
    run = native_run(execution, detached=True)
    request = prepare_native_submission(run, {"directory": str(tmp_path)})
    seen = []

    def subscription(enabled):
        assert not enabled
        # The snapshot has already been taken; the listener update must
        # reach the newly registered owner loop.
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(run.add_output_listener, lambda *_: None).result(timeout=5)
        return OutputSubscription(enabled)

    original = execution.submit

    async def submit(*args, **kwargs):
        seen.append(run._output_requested.enabled)
        return await original(*args, **kwargs)

    monkeypatch.setattr(run_module, "OutputSubscription", subscription)
    monkeypatch.setattr(execution, "submit", submit)
    execution.release.set()
    execution.cancelled.set()
    run._execute_native(request=request, follow_options=native_observation(run))
    assert seen == [True]


@pytest.mark.parametrize("idle", [False, True])
def test_native_cleanup_waits_for_dispatched_cancellation_even_when_cleanup_is_cancelled(idle):
    run, execution, _ = _controlled_job(already_running=True)

    async def scenario():
        entered, release, observed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        closed = []

        async def cancel(backend_id, *, detached):
            entered.set()
            await release.wait()
            return ExecutionStatus(RunState.CANCELLED)

        async def observe(backend_id, on_output, **options):
            await entered.wait()
            observed.set()
            return ExecutionStatus(RunState.RUNNING), None

        async def close():
            closed.append(future.done())

        execution.cancel = cancel
        execution.observe = observe
        execution.close = close
        original_cleanup = run._close_native
        cleanup_task = None
        closing = asyncio.Event()

        async def cleanup():
            nonlocal cleanup_task
            cleanup_task = asyncio.current_task()
            closing.set()
            await original_cleanup()

        run._close_native = cleanup
        if idle:
            future = run.cancel()
        observation = asyncio.create_task(asyncio.to_thread(run._execute_native, follow_options=native_observation(run)))
        if not idle:
            await _wait_until(lambda: run._observer is not None)
            future = run.cancel()
        try:
            await asyncio.wait_for(observed.wait(), 5)
            await asyncio.wait_for(closing.wait(), 5)
            assert run._observer is None
            cleanup_task.cancel()
            await asyncio.sleep(0)
            assert not observation.done()
            assert not future.done()
            assert not closed
        finally:
            release.set()
        assert (await asyncio.wait_for(asyncio.wrap_future(future), 5)).state is RunState.CANCELLED
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(observation, 5)
        assert closed == [True]
        assert run._cancel_task is None
        assert run._native_scope is None

    run_on_client_loop_sync(scenario)



def test_queued_cancel_does_not_contact_backend_after_native_completion():
    async def exercise():
        run, execution, _ = _controlled_job(already_running=True)
        future = run.cancel()
        assert not future.done()
        run._record_native(ExecutionStatus(RunState.FINISHED, return_code=0))
        assert await asyncio.wrap_future(future) is None
        assert execution.cancel_calls == 0
        assert run.state is RunState.FINISHED
        assert run.return_code == 0

    run_on_client_loop_sync(exercise)


def test_idle_cancel_uses_record_identity_and_detachment(monkeypatch):
    run, execution, _ = _controlled_job(already_running=True, detached=True)
    before = run.record

    def unexpected(_):
        pytest.fail("Cancellation must use the committed record")

    async def cancel(identity, *, detached):
        assert identity == before.execution.backend_id
        assert detached is before.detached
        return ExecutionStatus(RunState.CANCELLED)

    monkeypatch.setattr(type(run), "backend_id", property(unexpected))
    monkeypatch.setattr(type(run), "detached", property(unexpected))
    monkeypatch.setattr(execution, "cancel", cancel)
    assert run.cancel().result(timeout=5).state is RunState.CANCELLED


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

    async def close():
        closed.append(execution.cancel_calls)

    monkeypatch.setattr(job, "_record_native", publish)
    monkeypatch.setattr(execution, "close", close)

    def execute():
        caller.append(get_ident())
        job._execute_native(request=request, on_submitted=accepted,
                            follow_options=native_observation(job))

    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(execute)
        try:
            assert entered.wait(5)
            cancellation = job.cancel()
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

    async def scenario():
        task = asyncio.create_task(asyncio.to_thread(job._execute_native, 
            request=request, follow_options=native_observation(job),
        ))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert job.state == RunState.NEW
            with monkeypatch.context() as patch:
                patch.setattr("kkrunner.runs.run.schedule_on_client_loop",
                              lambda *args, **kwargs: pytest.fail("No native identity to dispatch"))
                cancellation = job.cancel()
                assert job.cancel() is cancellation
            assert not cancellation.done()
            assert not execution.entered.is_set()
        finally:
            release.set()
        await asyncio.wait_for(asyncio.wrap_future(cancellation), 5)
        await asyncio.wait_for(task, 5)
        assert execution.cancel_calls == 1
        assert job.state == RunState.CANCELLED

    run_on_client_loop_sync(scenario)


@pytest.mark.parametrize("error_type", [OSError, SystemExit])
def test_native_cleanup_drains_failed_cancellation_without_replacing_observation(error_type):
    run, execution, _ = _controlled_job(already_running=True)
    error = error_type("cancel failed")

    async def scenario():
        entered, release, observed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        closed = []

        async def cancel(backend_id, *, detached):
            entered.set()
            await release.wait()
            raise error

        async def observe(backend_id, on_output, **options):
            await entered.wait()
            observed.set()
            return ExecutionStatus(RunState.FINISHED, return_code=0), None

        async def close():
            closed.append(future.done())

        execution.cancel = cancel
        execution.observe = observe
        execution.close = close
        observation = asyncio.create_task(asyncio.to_thread(run._execute_native, follow_options=native_observation(run)))
        await _wait_until(lambda: run._observer is not None)
        future = run.cancel()
        try:
            await asyncio.wait_for(observed.wait(), 5)
            assert not closed
            assert not future.done()
        finally:
            release.set()
        with pytest.raises(error_type) as caught:
            await asyncio.wait_for(asyncio.wrap_future(future), 5)
        assert caught.value is error
        await asyncio.wait_for(observation, 5)
        assert closed == [True]
        assert run.state is RunState.FINISHED
        assert run.return_code == 0
        assert run._cancel_task is None

    run_on_client_loop_sync(scenario)


def test_prelaunch_cancel_publication_does_not_hold_native_control_lock(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    job, execution, request = _controlled_job()
    execution.release.set()
    entered, release = Event(), Event()
    publish = job._record_native

    def slow_publish(status, **kwargs):
        if status.state == RunState.CANCELLED:
            entered.set()
            assert release.wait(10)
        return publish(status, **kwargs)

    monkeypatch.setattr(job, "_record_native", slow_publish)

    async def scenario():
        task = asyncio.create_task(asyncio.to_thread(job._execute_native, 
            request=request, follow_options=native_observation(job),
        ))
        await _wait_until(lambda: job._native_scope == "open")
        assert not task.done()
        assert not execution.entered.is_set()
        # A second request observes the same pending completion without
        # acquiring the record lock or blocking the common event loop.
        assert not job.cancel().done()
        release.set()
        with pytest.raises(SubmissionNotStarted, match="cancelled before submission"):
            await asyncio.wait_for(task, 5)

    with ThreadPoolExecutor(max_workers=1) as pool:
        cancelled = pool.submit(job.cancel)
        try:
            assert entered.wait(5)
            run_on_client_loop_sync(scenario)
        finally:
            release.set()
        assert cancelled.result(timeout=5).result(timeout=5) is None
    assert job.state == RunState.CANCELLED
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

    async def native_submit(*args, **kwargs):
        assert get_ident() != caller
        assert job.state == RunState.SUBMITTING
        return await submit(*args, **kwargs)

    monkeypatch.setattr(job, "_begin_native_submission", commit)
    monkeypatch.setattr(execution, "submit", native_submit)
    drive_native(job, request=request, submit_only=True)
    assert job.state == RunState.QUEUED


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
        return ExecutionStatus(RunState.FINISHED, return_code=0), None

    async def close():
        assert get_ident() != caller
        events.append("close")

    def finish_bytes():
        assert get_ident() == caller
        events.append("finish")

    monkeypatch.setattr(job, "_record_native", commit)
    monkeypatch.setattr(execution, "observe", observe)
    monkeypatch.setattr(execution, "close", close)
    monkeypatch.setattr(job._output_observers, "finish_bytes", finish_bytes)
    job._execute_native(request=request, on_submitted=accepted,
                        follow_options=native_observation(job))
    assert events == ["identity", "accepted", "observe", "terminal", "close", "finish"]
    assert job.state == RunState.FINISHED


@pytest.mark.parametrize("submit_only", [False, True])
@pytest.mark.parametrize("queued", [False, True])
def test_submission_callback_can_wait_for_cancellation(monkeypatch, submit_only, queued):
    job, execution, request = _controlled_job()
    execution.release.set()
    events = []
    pending = []
    original_submit = execution.submit

    async def submit(*args, **kwargs):
        reply = await original_submit(*args, **kwargs)
        if queued:
            pending.append(job.cancel())
        return reply

    async def cancel(backend_id, *, detached):
        execution.cancel_calls += 1
        execution.cancelled.set()
        events.append("cancelled")
        return ExecutionStatus(RunState.CANCELLED)

    def accepted():
        assert job.backend_id == "job-1"
        future = pending[0] if queued else job.cancel()
        assert future.result(timeout=5).state == RunState.CANCELLED
        events.append("notified")

    async def close():
        events.append("closed")

    monkeypatch.setattr(execution, "submit", submit)
    monkeypatch.setattr(execution, "cancel", cancel)
    monkeypatch.setattr(execution, "close", close)
    job._execute_native(request=request, on_submitted=accepted,
                        submit_only=submit_only, follow_options=native_observation(job))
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


def test_cancellation_cannot_dispatch_against_closing_binding(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    job, execution, _ = _controlled_job(already_running=True)
    closing, release = Event(), Event()

    async def observe(*args, **kwargs):
        return ExecutionStatus(RunState.RUNNING), None

    async def close():
        closing.set()
        assert await asyncio.to_thread(release.wait, 5)

    monkeypatch.setattr(execution, "observe", observe)
    monkeypatch.setattr(execution, "close", close)
    with ThreadPoolExecutor(max_workers=1) as pool:
        outcome = pool.submit(drive_native, job)
        try:
            assert closing.wait(5)
            assert job._native_scope == "closing"
            cancellation = job.cancel()
            # A barrier on the existing loop executes after the dispatch callback.
            async def barrier():
                pass
            run_on_client_loop_sync(barrier)
            assert execution.cancel_calls == 0
            assert not cancellation.done()
        finally:
            release.set()
        outcome.result(timeout=5)
    with pytest.raises(RuntimeError, match="Observation ended before cancellation was dispatched"):
        cancellation.result(timeout=5)
    assert job._native_scope is None
