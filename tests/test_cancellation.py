"""Cancellation races across the Run submission and observation boundaries."""

from tests._helpers import native_run, prepare_native_submission, drive_native, native_observation

import asyncio
from threading import Event, Thread

import pytest

from kkrunner import ExecutionSpec, RunState
from kkrunner.backends.contracts import SubmissionNotStarted
from kkrunner.execution import FailurePhase, ExecutionStatus
from kkrunner.client import ExecutionClient
from kkrunner.runs.base import ExecutionResources
from kkrunner.runs.run import Run


class _Resource:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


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
    resource = _Resource()
    job, execution, _ = _controlled_job(prepare=False, owned_resources=ExecutionResources(resource))
    run = job
    run.cancel().result(timeout=3)
    assert run.state is RunState.CANCELLED
    assert not resource.closed
    assert not execution.entered.is_set()
    with pytest.raises(asyncio.CancelledError):
        run.run()
    assert resource.closed
    assert not execution.entered.is_set()


def test_prelaunch_cancellation_leaves_cleanup_to_close(tmp_path):
    resource = _Resource()
    run = ExecutionClient().create_run(
        ExecutionSpec(("true",), directory=tmp_path),
        owned_resources=ExecutionResources(resource),
    )
    assert run.cancel().result(timeout=5) is None
    assert run.state is RunState.CANCELLED
    assert not resource.closed
    run.close()
    assert resource.closed


def test_cancellation_during_preprocessing_leaves_cleanup_to_submission(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    entered, release = Event(), Event()
    resource = _Resource()

    def preprocess():
        entered.set()
        assert release.wait(5)
        assert not resource.closed

    run = ExecutionClient().create_run(
        ExecutionSpec(("true",), directory=tmp_path), preprocess=preprocess,
        owned_resources=ExecutionResources(resource),
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        outcome = pool.submit(run.run)
        try:
            assert entered.wait(5)
            assert run.cancel().result(timeout=5) is None
            assert run.state is RunState.CANCELLED
            assert not resource.closed
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            outcome.result(timeout=5)
    assert resource.closed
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


def test_cancel_started_run_does_not_close_owned_resources_before_monitor_finishes():
    resource = _Resource()
    resources = ExecutionResources(resource)
    job, execution, _ = _controlled_job(already_running=True, owned_resources=resources)
    run = job
    future = run.cancel()
    future.result(timeout=5)
    assert not resources.closed
    assert not resource.closed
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


def test_runs_share_caller_loop_with_independent_cancellation():
    async def scenario():
        first, first_backend, _ = _controlled_job(already_running=True)
        second, second_backend, _ = _controlled_job(already_running=True)
        entered = [asyncio.Event(), asyncio.Event()]
        for backend, ready in zip((first_backend, second_backend), entered):
            async def observe(*args, original=backend.observe, ready=ready, **kwargs):
                ready.set()
                return await original(*args, **kwargs)
            backend.observe = observe

        tasks = [asyncio.create_task(run.wait_async()) for run in (first, second)]
        try:
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered)), 5)
            assert first._loop is second._loop is asyncio.get_running_loop()
            future = await asyncio.to_thread(first.cancel)
            await asyncio.wait_for(asyncio.wrap_future(future), 5)
            assert (await asyncio.wait_for(tasks[0], 5)).state == RunState.CANCELLED
            assert not tasks[1].done()
            assert first._loop is None
            assert second._loop is asyncio.get_running_loop()
            assert first_backend.cancel_calls == 1
            assert second_backend.cancel_calls == 0
            await asyncio.wait_for(asyncio.wrap_future(second.cancel()), 5)
            assert (await asyncio.wait_for(tasks[1], 5)).state == RunState.CANCELLED
            assert second_backend.cancel_calls == 1
        finally:
            first_backend.cancelled.set()
            second_backend.cancelled.set()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(scenario())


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
        observation = asyncio.create_task(job._execute_native(follow_options=native_observation(job))) if observe else None
        try:
            if observation is not None:
                await asyncio.sleep(0)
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

    asyncio.run(scenario())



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
            observation = asyncio.create_task(job._execute_native(follow_options=native_observation(job)))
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

    asyncio.run(scenario())


def test_cancel_before_native_caller_does_not_launch(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    execution = _ControlledExecution()
    client = ExecutionClient()
    spec = ExecutionSpec(("program",), directory=tmp_path)
    run = native_run(execution, client.file_session(spec), client=client, spec=spec)
    entered, release = Event(), Event()
    original = run._execute_native

    async def run_async(**kwargs):
        entered.set()
        assert await asyncio.to_thread(release.wait, 5)
        return await original(**kwargs)

    monkeypatch.setattr(run, "_execute_native", run_async)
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
    spec = ExecutionSpec(("program",), directory=tmp_path)
    run = native_run(execution, client.file_session(spec), client=client, spec=spec)
    entered, release = Event(), Event()
    original = run._monitor_native

    async def monitor(*args, **kwargs):
        entered.set()
        assert await asyncio.to_thread(release.wait, 5)
        return await original(*args, **kwargs)

    monkeypatch.setattr(run, "_monitor_native", monitor)
    execution.release.set()
    with ThreadPoolExecutor(max_workers=1) as pool:
        outcome = pool.submit(run.run)
        try:
            assert entered.wait(5)
            assert run.record.state == RunState.SUBMITTING
            assert run._loop is not None
            cancelled = run.cancel()
            assert not cancelled.done()
        finally:
            release.set()
        cancelled.result(timeout=5)
        assert outcome.result(timeout=5).state == RunState.CANCELLED
    assert execution.cancel_calls == 1


def test_prelaunch_cancellation_does_not_repeat_failed_resource_cleanup(tmp_path):
    calls = []

    class Resource:
        def close(self):
            calls.append("close")
            raise OSError("resource cleanup failed")

    run = ExecutionClient().create_run(
        ExecutionSpec(("true",), directory=tmp_path),
        owned_resources=ExecutionResources(Resource()),
    )
    # Untracked cancellation preserves the cancellation exception rather
    # than replacing it with a secondary resource cleanup error.
    assert run.cancel().result(timeout=5) is None
    assert run.state is RunState.CANCELLED
    assert calls == []
    with pytest.raises(asyncio.CancelledError):
        run.run()
    assert run.cancel().result(timeout=5) is None
    run.close()
    assert calls == ["close"]


def test_native_scope_closes_binding_even_if_monitor_fails_before_backend(tmp_path, monkeypatch):
    execution = _ControlledExecution()
    run = native_run(execution, detached=True)
    request = prepare_native_submission(run, {"directory": str(tmp_path)})
    closed = []

    async def monitor(*args, **kwargs):
        assert run._loop is asyncio.get_running_loop()
        assert run._output_requested is not None
        raise RuntimeError("native operation failed before backend call")

    async def close():
        closed.append(True)
        assert run._observer is None
        assert run._output_requested is None
        assert run._loop is asyncio.get_running_loop()

    monkeypatch.setattr(run, "_monitor_native", monitor)
    monkeypatch.setattr(execution, "close", close)
    with pytest.raises(RuntimeError, match="native operation failed"):
        asyncio.run(run._execute_native(request=request, follow_options=native_observation(run)))
    assert closed == [True]
    assert run._loop is None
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

    async def monitor(*args, **kwargs):
        await asyncio.sleep(0)
        seen.append(run._output_requested.enabled)

    monkeypatch.setattr(run_module, "OutputSubscription", subscription)
    monkeypatch.setattr(run, "_monitor_native", monitor)
    asyncio.run(run._execute_native(request=request, follow_options=native_observation(run)))
    assert seen == [True]


@pytest.mark.parametrize("idle", [False, True])
def test_native_cleanup_waits_for_dispatched_cancellation_even_when_caller_is_cancelled(idle):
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
        if idle:
            future = run.cancel()
        observation = asyncio.create_task(run._execute_native(follow_options=native_observation(run)))
        if not idle:
            await asyncio.sleep(0)
            future = run.cancel()
        try:
            await asyncio.wait_for(observed.wait(), 5)
            # Let the observer retire and enter cancellation drain.
            for _ in range(10):
                if run._observer is None:
                    break
                await asyncio.sleep(0)
            assert run._observer is None
            observation.cancel()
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
        assert run._loop is None

    asyncio.run(scenario())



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

    asyncio.run(exercise())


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
