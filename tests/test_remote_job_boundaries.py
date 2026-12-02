"""Contract regressions for separated backend jobs and client file lifecycles.

Tests do not require SSH, PSI/J, Slurm, or a background server.
"""

from tests._helpers import execution_configuration

from ._helpers import file_fixture
from ._helpers import mapped_file_session
import asyncio
from kkrunner.targets import Target as TransportTarget
import sys

import pytest

from kkrunner.backends.config import BackendConfig
from kkrunner import RunFileState
from kkrunner import ExecutionSpec, RunState
from kkrunner.execution import ExecutionStatus
from tests._helpers import native_run, prepare_native_submission, drive_native, live_cancel
from kkrunner.runs.base import FailurePhase


def _fake_run(monkeypatch, execution, *args, **kwargs):
    """Inject status evidence explicitly through the client's native status API."""
    job = native_run(execution, *args, **kwargs)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions",
                        lambda *metadata: tuple(execution.status(item.backend_id) for item in metadata))
    return job


def _refresh(job):
    """Refresh through the owning Run and inspect committed native facts."""
    job.refresh()
    return job.record


class _BackendExecution:
    """One controllable backend binding; the Run owns its lifecycle."""

    def __init__(self, *, submit_error=None):
        self.submit_error = submit_error
        self.submit_calls = 0
        self.status_calls = 0
        self.native_status = ExecutionStatus(RunState.NEW)

    def submit(self, record, request, *, submit_only=False, follow_options=None):
        self.submit_calls += 1
        if self.submit_error is not None:
            # A lost reply is not a proof of non-submission.
            self.native_status = ExecutionStatus(RunState.UNKNOWN, message=str(self.submit_error))
            raise self.submit_error
        self.native_status = ExecutionStatus(RunState.QUEUED)
        return "opaque-job", self.native_status, None

    async def _observe(self, record, *, follow_options=None):
        self.native_status = ExecutionStatus(RunState.FINISHED, return_code=0)
        return {"state": "finished", "return_code": 0}

    def status(self, backend_id):
        self.status_calls += 1
        return self.native_status

    @live_cancel
    async def cancel(self, record):
        return None

    def close(self):
        return None, None


def _configure(job, tmp_path):
    return prepare_native_submission(job, {"directory": str(tmp_path)})


def test_unknown_submit_cannot_be_replayed_on_the_same_job(tmp_path, monkeypatch):
    execution = _BackendExecution(submit_error=ConnectionError("reply lost"))
    job = _fake_run(monkeypatch, execution, initial_status=execution.native_status, detached=True)
    request = _configure(job, tmp_path)
    with pytest.raises(ConnectionError, match="reply lost"):
        drive_native(job, request=request, submit_only=True)
    assert job.state == RunState.SUBMITTING
    assert job.backend_id is None
    with pytest.raises(RuntimeError, match="prepared"):
        drive_native(job, request=request, submit_only=True)
    with pytest.raises(RuntimeError, match="prepared"):
        drive_native(job, submit_only=True)
    assert execution.submit_calls == 1


def test_inflight_submission_reports_one_client_status(tmp_path, monkeypatch):
    from threading import Event

    async def exercise():
        entered, release = Event(), Event()

        class SlowSubmission(_BackendExecution):
            def submit(self, *args, **kwargs):
                entered.set()
                assert release.wait(5)
                return super().submit(*args, **kwargs)

        job = _fake_run(monkeypatch, SlowSubmission(), detached=True)
        request = _configure(job, tmp_path)
        task = asyncio.create_task(asyncio.to_thread(job._execute_native, request=request, submit_only=True))
        assert await asyncio.to_thread(entered.wait, 5)
        try:
            assert job.state == job.record.state == RunState.SUBMITTING
            assert job.record.return_code is None
            assert job.backend_id is None
        finally:
            release.set()
            await task
        assert job.state == job.record.state == RunState.QUEUED
        assert job.backend_id == "opaque-job"

    from kkrunner.support.client_loop import run_on_client_loop_sync

    run_on_client_loop_sync(exercise)


def test_active_caller_owns_job_until_output_decoder_closes(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    execution = _BackendExecution()
    job = _fake_run(monkeypatch, execution, initial_status=execution.native_status, detached=True)
    request = _configure(job, tmp_path)
    closing, release = Event(), Event()
    observations = []
    original_observe = execution._observe

    async def observe(*args, **kwargs):
        observations.append(True)
        return await original_observe(*args, **kwargs)

    def finish_bytes():
        closing.set()
        assert release.wait(5)

    monkeypatch.setattr(execution, "_observe", observe)
    monkeypatch.setattr(job._output_observers, "finish_bytes", finish_bytes)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(drive_native, job, request=request)
        try:
            assert closing.wait(5)
            with pytest.raises(RuntimeError, match="active caller"):
                drive_native(job)
        finally:
            release.set()
        result = first.result(timeout=5)
    assert job.record is result
    assert observations == [True]


def test_unprepared_run_does_not_publish_submission(tmp_path, monkeypatch):
    execution = _BackendExecution()
    job = _fake_run(monkeypatch, execution, detached=True)
    assert job.state == RunState.NEW
    with pytest.raises(RuntimeError, match="prepared"):
        drive_native(job, submit_only=True)
    assert execution.submit_calls == 0
    request = _configure(job, tmp_path)
    assert drive_native(job, request=request, submit_only=True).state == RunState.QUEUED


@pytest.mark.parametrize("finalized", [False, True])
def test_wait_selects_native_observation_once(tmp_path, monkeypatch, finalized):

    client = execution_configuration()
    execution = _BackendExecution()
    files = mapped_file_session(client, ExecutionSpec.from_declarations(("true",),directory=tmp_path))
    run = _fake_run(monkeypatch, execution, files, client=client, backend_id="existing",
                     initial_status=ExecutionStatus(RunState.RUNNING))
    if finalized:
        # File history can be explicitly failed while the native job remains running.
        run._record = run.record.update_files(file_state=RunFileState.FAILED,
                                              file_failure_phase=FailurePhase.FILES,
                                              file_message="files abandoned")
    from unittest.mock import AsyncMock

    observe = AsyncMock(wraps=execution._observe)
    monkeypatch.setattr(execution, "_observe", observe)
    if finalized:
        with pytest.raises(RuntimeError, match="files abandoned"):
            run.wait()
        assert run.state is RunState.RUNNING
        observe.assert_not_awaited()
    else:
        assert run.wait().return_code == 0
        observe.assert_awaited_once()


@pytest.mark.parametrize("download_fails", [False, True])
def test_remote_collection_precedes_processing_and_preserves_native_exit(tmp_path, monkeypatch, download_fails):
    from kkrunner import Run
    from kkrunner.files import FileMapping
    from kkrunner.files import transport
    from tests.test_backend_architecture import LoopbackSshTransport

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    seen = []

    def process(outcome):
        assert (local / "stdout").read_text() == "answer\n"
        assert outcome.return_code == 0
        seen.append(outcome)
        return outcome

    run = Run.create(ExecutionSpec.from_declarations(
        (sys.executable, "-c", "print('answer')"),directory=local, output_file="stdout",
                           mapping=FileMapping(local, remote)), target=LoopbackSshTransport(), process_result=process)

    def fail_transfer(*args, **kwargs):
        assert (remote / "stdout").read_text() == "answer\n"
        raise OSError("download unavailable")

    if download_fails:
        monkeypatch.setattr(transport, "get_files", fail_transfer)
        with pytest.raises(OSError, match="download unavailable"):
            run.run()
        assert run.file_state == RunFileState.FAILED
        assert run.record.file_failure_phase == FailurePhase.DOWNLOAD
        assert run.record.files.outputs.stdout.availability_state == "failed"
        assert run.record.files.outputs.stdout.availability_message == "download unavailable"
        assert not seen
    else:
        result = run.run()
        assert seen == [result]
        assert result.return_code == 0
    assert (remote / "stdout").read_text() == "answer\n"
    assert (run.state, run.record.return_code) == (RunState.FINISHED, 0)


@pytest.mark.parametrize("state, code", [(RunState.FINISHED, 0), (RunState.FAILED, 7), (RunState.CANCELLED, -15)])
def test_incomplete_live_output_does_not_replace_native_result_or_files(tmp_path, monkeypatch, caplog, state, code):
    from kkrunner.files import FileManifest
    from kkrunner.runs.model import WorkingDirectory
    from kkrunner.targets import LocalTarget

    names = ("stdout.txt", "stderr.txt", "other-result.dat")
    spec = ExecutionSpec.from_declarations(("true",),
        directory=tmp_path, output_file=names[0], error_file=names[1], output_files=(names[2],),
    )
    for name in names:
        (tmp_path / name).write_text("authoritative output")
    execution = _BackendExecution()
    phase = FailurePhase.EXECUTION if state is RunState.FAILED else None

    async def observe(*args, **kwargs):
        return ExecutionStatus(state, return_code=code, failure_phase=phase), OSError("FOLLOW stream truncated"), None

    execution._observe = observe
    seen = []

    def process(outcome):
        assert all((tmp_path / name).read_text() == "authoritative output" for name in names)
        seen.append(outcome)
        return outcome

    files = WorkingDirectory(str(tmp_path)), file_fixture(LocalTarget(), spec.files)
    run = _fake_run(monkeypatch, execution, files=files, backend_id="existing", detached=True,
                    initial_status=ExecutionStatus(RunState.RUNNING), process_result=process)
    run.wait()
    assert (run.state, run.record.return_code, run.record.failure_phase) == (state, code, phase)
    assert all(entry.availability_state == "available"
               for _, entries in run.record.files.outputs.result_groups() for entry in entries)
    if state is RunState.CANCELLED:
        assert not seen
    else:
        assert len(seen) == 1
        assert seen[0].state == state
        assert seen[0].return_code == code
    if state is RunState.FINISHED:
        assert run.exception is None
        assert "FOLLOW stream truncated" in caplog.text


@pytest.mark.parametrize("when", ["before_start", "observing"])
@pytest.mark.parametrize("detached", [False, True])
@pytest.mark.parametrize("terminal", [False, True])
def test_managed_stop_observation_does_not_cancel_native_job(tmp_path, when, detached, terminal, monkeypatch):
    from threading import Event

    from kkrunner.backends import SupervisedBackend
    from kkrunner.targets import LocalTarget

    started, stopped = Event(), Event()

    class FollowTransport(LocalTarget):
        async def follow(self, operation, identity, on_output, **options):
            started.set()
            try:
                await asyncio.sleep(10)
                pytest.fail("Observation was not interrupted")
            finally:
                stopped.set()

        async def call_async(self, operation, *args, **kwargs):
            pytest.fail("Stopping observation must not invoke a native operation")


    from kkrunner.files import FileManifest
    from kkrunner.runs.model import WorkingDirectory

    target = FollowTransport()
    # The original producer may have been attached; this historical observer
    # never owns that process lifetime.
    files = WorkingDirectory(str(tmp_path)), file_fixture(target, FileManifest())
    job = native_run(client=execution_configuration(SupervisedBackend, target=target),
                     files=files, backend_id="opaque", detached=detached,
                     initial_status=(ExecutionStatus(RunState.FINISHED, return_code=0)
                                     if terminal else ExecutionStatus(RunState.RUNNING)))
    if terminal:
        monkeypatch.setattr(job, "_observation_lost", lambda *args, **kwargs:
                            pytest.fail("Confirmed terminal state needs no loss publication"))
    if when == "before_start":
        job.stop_observation()
        monkeypatch.setattr("kkrunner.runs.run.wait_on_client_loop",
                            lambda *a, **k: pytest.fail("Stopped observation needs no loop"))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(drive_native, job)
        if when == "observing":
            assert started.wait(5)
            job.stop_observation()
            job.stop_observation()
        assert future.result(timeout=5).return_code == (0 if terminal else None)
    assert job.state == (RunState.FINISHED if terminal else RunState.UNKNOWN)
    assert job.backend_id == "opaque"
    assert job.record.detached is detached
    assert started.is_set() == stopped.is_set() == (when == "observing")


@pytest.mark.parametrize("terminal", [False, True])
def test_interrupted_observer_does_not_publish_loss_after_native_completion(terminal, monkeypatch):
    execution = _BackendExecution()
    job = _fake_run(monkeypatch, execution, backend_id="existing", detached=True,
                     initial_status=(ExecutionStatus(RunState.FINISHED, return_code=0)
                                     if terminal else ExecutionStatus(RunState.RUNNING, file_error="publisher disconnected")))
    lost = job._observation_lost
    publications = []

    async def follow(*args, **kwargs):
        raise asyncio.CancelledError("Observer interrupted")

    def record_loss(*args, **kwargs):
        publications.append(True)
        return lost(*args, **kwargs)

    monkeypatch.setattr(execution, "_observe", follow)
    monkeypatch.setattr(job, "_observation_lost", record_loss)
    with pytest.raises(asyncio.CancelledError, match="Observer interrupted"):
        drive_native(job)
    assert publications == ([] if terminal else [True])
    assert job.state == (RunState.FINISHED if terminal else RunState.UNKNOWN)
    if not terminal:
        assert job.record.file_failure_phase == FailurePhase.OUTPUT
        assert job.record.file_message == "publisher disconnected"


@pytest.mark.parametrize("error_type", [OSError, asyncio.CancelledError, SystemExit])
@pytest.mark.parametrize("terminal", [False, True])
def test_observation_failure_preserves_deferred_caller_interrupt(error_type, terminal, monkeypatch):
    from kkrunner.runs import run as run_module

    execution = _BackendExecution()
    execution.native_status = (ExecutionStatus(RunState.FINISHED, return_code=0)
                               if terminal else ExecutionStatus(RunState.RUNNING))
    job = _fake_run(monkeypatch, execution, backend_id="existing", detached=True,
                     initial_status=execution.native_status)
    error = error_type("native observation failed")
    interruption = KeyboardInterrupt("caller interrupted")
    original_wait = run_module.wait_on_client_loop

    async def follow(*args, **kwargs):
        raise error

    def wait_for_native(*args, **kwargs):
        value, error, interrupted = original_wait(*args, **kwargs)
        assert interrupted is None
        return value, error, interruption

    monkeypatch.setattr(execution, "_observe", follow)
    monkeypatch.setattr(run_module, "wait_on_client_loop", wait_for_native)
    with pytest.raises(KeyboardInterrupt) as caught:
        drive_native(job)
    assert caught.value is interruption
    assert caught.value.__cause__ is error
    assert execution.status_calls == int(error_type is OSError and not terminal)
    assert job.state == (RunState.FINISHED if terminal else RunState.UNKNOWN)
    assert job.record.return_code == (0 if terminal else None)
    if not terminal:
        assert job.record.message == str(error)
    assert job._native_scope is None


def test_observer_task_retires_before_synchronous_recovery(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    execution = _BackendExecution()
    job = _fake_run(monkeypatch, execution, backend_id="existing", detached=True,
                     initial_status=ExecutionStatus(RunState.RUNNING))
    recovering, release = Event(), Event()
    tasks = []

    async def follow(*args, **kwargs):
        task = asyncio.current_task()
        assert job._observer is task
        tasks.append(task)
        raise OSError("follow connection lost")

    def status(backend_id):
        assert backend_id == "existing"
        recovering.set()
        assert release.wait(5)
        return ExecutionStatus(RunState.FINISHED, return_code=0)

    monkeypatch.setattr(execution, "_observe", follow)
    monkeypatch.setattr(execution, "status", status)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(drive_native, job)
        try:
            assert recovering.wait(5)
            assert job._observer is None
            assert len(tasks) == 1 and tasks[0].done()
            assert job._native_scope == "open"
            job.stop_observation()
            assert not result.done()
        finally:
            release.set()
        assert result.result(timeout=5).return_code == 0
    assert job.state == RunState.FINISHED
    assert job._native_scope is None


@pytest.mark.parametrize("delivered", [0, 2, 6])
@pytest.mark.parametrize("initially_enabled", [False, True])
def test_subscription_replays_only_missing_terminal_output(tmp_path, delivered, initially_enabled):
    import asyncio
    from kkrunner.backends import PsijBackend
    from tests._helpers import native_call_run
    from kkrunner.targets import LocalTarget

    path = tmp_path / "out"
    path.write_bytes(b"saved\n")
    calls = []
    seen = []

    def listener(text, kind):
        seen.append((kind, text))

    class Target(LocalTarget):
        async def follow(self, operation, identity, on_output, *, subscription=None, **options):
            if operation.backend is not None:
                calls.append("native wait")
                assert subscription.enabled is initially_enabled
                if not subscription.enabled:
                    subscription.add(listener)
                assert options["stdout_offset"] == 0
                if delivered:
                    on_output(b"saved\n"[:delivered], "out")
                return {"state": "finished", "return_code": 0, "output_drained": delivered == 6}
            calls.append("file replay")
            assert identity == {}
            assert options["stdout_offset"] == delivered
            return await super().follow(
                operation, identity, on_output, subscription=subscription, **options,
            )

    async def exercise():
        binding = native_call_run(BackendConfig("psij"), Target(), backend_id="test", detached=True)
        for _ in range(2):
            options = dict(stdout_offset=0, stderr_offset=None,
                           stdout_path=str(path), stderr_path=None)
            seen.clear()
            if initially_enabled:
                binding.add_output_listener(listener)
            await asyncio.to_thread(binding._monitor_native, follow_options=options)
            binding.remove_output_listener(listener)
            assert binding.record.return_code == 0
            assert "".join(data for kind, data in seen if kind == "out") == "saved\n"
            assert options["stdout_offset"] == 6
            assert options["stderr_offset"] is None
            assert not hasattr(binding, "_follow_options")
        assert calls == (["native wait"] if delivered == 6 else ["native wait", "file replay"]) * 2

    asyncio.run(exercise())


@pytest.mark.parametrize("reply", [None, {"state": "unknown"}, {"state": "finished", "return_code": None}])
def test_reattached_terminal_result_survives_output_observation_failure(tmp_path, reply, monkeypatch, caplog):
    from kkrunner.backends import DirectBackend

    from kkrunner.targets import LocalTarget

    class Transport(LocalTarget):
        async def follow(self, *args, **kwargs):
            if reply is None:
                raise OSError("output connection lost")
            return reply

        async def call_async(self, *args, **kwargs):
            pytest.fail("A known terminal outcome requires no new status query")

    job = native_run(client=execution_configuration("direct", target=Transport()), backend_id="existing", initial_status=ExecutionStatus(RunState.FINISHED, return_code=0), detached=True)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", lambda *args: pytest.fail("A known terminal outcome requires no new status query"))
    monkeypatch.setattr(job, "_observation_lost", lambda *args, **kwargs:
                        pytest.fail("Confirmed terminal state needs no loss publication"))
    result = drive_native(job)
    assert result.state == RunState.FINISHED
    assert result.return_code == 0
    if reply is None:
        assert "Output observation interrupted: output connection lost" in caplog.messages


@pytest.mark.parametrize("initial", [
    ExecutionStatus(RunState.RUNNING),
    ExecutionStatus(RunState.FINISHED, return_code=0, output_pending=True),
])
def test_failed_follow_observes_native_publication_once(initial, monkeypatch, caplog):
    execution = _BackendExecution()
    job = _fake_run(monkeypatch, execution, backend_id="existing", initial_status=initial, detached=True)
    from threading import get_ident
    caller = get_ident()
    queried = []

    async def follow(record, **options):
        assert record.execution.backend_id == "existing"
        # After entering FOLLOW, the fallback must obtain identity from its
        # own observation baseline rather than rereading the Run property.
        monkeypatch.setattr(type(job), "backend_id", property(
            lambda _: pytest.fail("Fallback must use the queried record's identity"),
        ))
        raise OSError("follow connection lost")

    def status(backend_id):
        from threading import get_ident
        assert get_ident() == caller
        queried.append(backend_id)
        return ExecutionStatus(RunState.FINISHED, return_code=0)

    monkeypatch.setattr(execution, "_observe", follow)
    monkeypatch.setattr(execution, "status", status)
    monkeypatch.setattr(job, "_observation_lost", lambda *args, **kwargs:
                        pytest.fail("Recovered terminal state needs no loss publication"))
    result = drive_native(job)
    assert queried == ["existing"]
    assert result.state is RunState.FINISHED
    assert result.return_code == 0
    assert result.file_state == RunFileState.DISCOVERING
    assert "Output observation interrupted: follow connection lost" in caplog.messages


@pytest.mark.parametrize("detached", [False, True])
def test_live_direct_cancellation_uses_process_owning_call(detached):
    from kkrunner.backends import DirectBackend
    from tests._helpers import native_call_run

    async def scenario():
        calls = []

        class Call:
            observe_only = False

            async def cancel(self):
                calls.append("control")

            async def wait(self):
                calls.append("outcome")
                return {"state": "cancelled", "return_code": -15}

        class Transport(TransportTarget):
            def call(self, *args):
                pytest.fail("A live Direct call owns its native process")

        execution = native_call_run(BackendConfig("direct"), Transport(), backend_id="opaque-job", detached=detached)
        # macOS/opaque identities must work while their owning call lives.
        execution._call = Call()
        result, error, interrupted = await asyncio.to_thread(execution._cancel_native, execution.record)
        assert error is interrupted is None
        if detached:
            assert calls == ["control", "outcome"]
            assert result.state == RunState.CANCELLED
            assert result.return_code == -15
        else:
            assert calls == ["control"]
            assert result is None

    asyncio.run(scenario())


def test_direct_cancel_after_observation_close_uses_native_identity():
    from kkrunner.backends import DirectBackend
    from tests._helpers import native_call_run

    async def scenario():
        calls = []

        class Call:
            async def close(self):
                calls.append("close")

            async def cancel(self):
                pytest.fail("Closed control channel must not be used")

        class Transport(TransportTarget):
            def call(self, operation, token):
                calls.append(token)
                return {"state": "cancelled"}

        execution = native_call_run(BackendConfig("direct"), Transport(), backend_id="native-job", detached=True)
        execution._call = Call()
        assert await asyncio.to_thread(execution._close_call) == (None, None)
        assert execution._close_call() == (None, None)
        status, error, interrupted = execution._cancel_native(execution.record)
        assert error is interrupted is None
        assert status.state == RunState.CANCELLED
        assert calls == ["close", "native-job"]

    asyncio.run(scenario())


@pytest.mark.parametrize("backend_name", ["direct", "kkrunner", "psij"])
def test_attached_cancellation_uses_native_identity(backend_name):
    from kkrunner.backends import configured_backend
    from kkrunner.backends.contracts import UnsupportedCapability
    from tests._helpers import native_call_run

    async def scenario():
        calls = []

        class Transport(TransportTarget):
            def call(self, operation, token):
                calls.append((operation.method, token))
                return {"state": "cancelled", "return_code": -15}

        execution = native_call_run(configured_backend(backend_name), Transport(), backend_id="native", detached=True)
        status, error, interrupted = execution._cancel_native(execution.record)
        assert error is interrupted is None
        assert status.state == RunState.CANCELLED
        assert status.return_code == -15
        assert calls == [("cancel", "native")]

        execution = native_call_run(configured_backend(backend_name), Transport())
        with pytest.raises(UnsupportedCapability, match="No independent cancellation"):
            execution._cancel_native(execution.record)
        assert calls == [("cancel", "native")]

    asyncio.run(scenario())


@pytest.mark.parametrize("final", [
    ExecutionStatus(RunState.FAILED, return_code=7),
    ExecutionStatus(RunState.FINISHED),
    ExecutionStatus(RunState.UNKNOWN, file_error="publisher lost"),
])
def test_output_publication_cannot_replace_known_exit(tmp_path, final, monkeypatch):
    execution = _BackendExecution()
    execution.native_status = ExecutionStatus(RunState.FINISHED, return_code=0, output_pending=True)

    def status(backend_id):
        return final

    execution.status = status
    job = _fake_run(monkeypatch, execution, backend_id="existing", initial_status=execution.native_status, detached=True)
    before = job.record
    observed = _refresh(job)
    assert observed.state == RunState.FINISHED
    assert observed.return_code == 0
    assert observed.file_state == RunFileState.DISCOVERING
    assert observed.file_message == final.file_error
    assert observed.file_failure_phase == (FailurePhase.OUTPUT if final.file_error else None)
    assert before.file_state == RunFileState.WAITING
    assert before.file_message is None
    assert job.record == observed
    assert job.state == observed.state


def test_cancellation_reply_can_report_already_completed_execution(tmp_path, monkeypatch):
    execution = _BackendExecution()
    execution.native_status = ExecutionStatus(RunState.RUNNING)

    @live_cancel
    async def cancel(record):
        return ExecutionStatus(RunState.FINISHED, return_code=0)

    execution.cancel = cancel
    job = _fake_run(monkeypatch, execution, backend_id="existing", initial_status=execution.native_status, detached=True)
    assert job.cancel().return_code == 0
    assert (job.record.state, job.record.return_code) == (RunState.FINISHED, 0)
    assert job.record.failure_phase is None


@pytest.mark.parametrize("tracked, race", [
    (False, "late_query_after_exit"), (True, "late_query_after_exit"),
    (False, "late_query_after_progress"), (True, "late_follow_after_exit"),
    (False, "late_follow_after_exit"), (False, "late_cancel_after_exit"),
    (True, "late_query_after_cancelled_exit"),
])
def test_delayed_native_observation_cannot_replace_newer_evidence(tmp_path, monkeypatch, tracked, race):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from dataclasses import replace
    from kkrunner import RunStore, RunManager
    from kkrunner.runs.records import RunRecord

    execution = _BackendExecution()
    entered, release = Event(), Event()
    old = ExecutionStatus(RunState.QUEUED)
    exit_status = ExecutionStatus(RunState.FAILED, return_code=7)
    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else None
    record = RunRecord.new(directory=tmp_path, detached=True)
    record = replace(record, file_state=RunFileState.WAITING)
    if tracked:
        record = manager.store.save(record)
    record = record.update_native(old, backend_id="existing")

    def status(backend_id):
        assert backend_id == "existing"
        if race == "late_follow_after_exit":
            return exit_status
        entered.set()
        assert release.wait(5)
        return old

    async def observe(*args, **kwargs):
        if race == "late_follow_after_exit":
            entered.set()
            assert await asyncio.to_thread(release.wait, 5)
            return ExecutionStatus(RunState.UNKNOWN), None, None
        return exit_status, None, None

    @live_cancel
    async def cancel(record):
        assert record.execution.backend_id == "existing"
        entered.set()
        assert await asyncio.to_thread(release.wait, 5)
        return old

    execution.status = status
    execution._observe = observe
    execution.cancel = cancel
    run = _fake_run(monkeypatch, execution, record=record, manager=manager)
    with ThreadPoolExecutor(max_workers=1) as pool:
        if race == "late_follow_after_exit":
            future = pool.submit(run.wait)
        elif race == "late_cancel_after_exit":
            future = pool.submit(run.cancel)
        else:
            future = pool.submit(run.refresh)
        try:
            assert entered.wait(5)
            if race == "late_follow_after_exit":
                run.refresh()
            elif race == "late_query_after_exit":
                assert run.wait().return_code == 7
            elif race == "late_query_after_progress":
                run._record_native(ExecutionStatus(RunState.RUNNING))
            elif race == "late_query_after_cancelled_exit":
                run._record_native(ExecutionStatus(RunState.CANCELLED))
                run._record_native(exit_status)
            else:
                run._record_native(exit_status)
        finally:
            release.set()
        future.result(timeout=5)
    expected = ((RunState.RUNNING, None) if race == "late_query_after_progress" else
                (RunState.CANCELLED, 7) if race == "late_query_after_cancelled_exit" else
                (RunState.FAILED, 7))
    assert (run.state, run.record.return_code) == expected
    assert run.backend_id == "existing"
    if tracked:
        assert manager.store.get(run.id) == run.record


@pytest.mark.parametrize("backend_name", ["direct", "kkrunner", "psij"])
def test_observation_cannot_replace_accepted_native_identity(backend_name):
    from kkrunner.backends import configured_backend
    from tests._helpers import native_call_run

    async def scenario():
        calls = []

        class Transport(TransportTarget):
            async def follow(self, operation, token, *args, **kwargs):
                assert token == "accepted"
                # A completion reply may echo an identity (Direct does).
                # Observation is not a new submission.
                return {"state": "finished", "return_code": 0, "remote_id": "other"}

            async def call_async(self, operation, tokens):
                calls.append((operation.method, tokens))
                return [{"state": "finished", "return_code": 0} for _ in tokens]

        execution = native_call_run(configured_backend(backend_name), Transport(), backend_id="accepted", detached=True)
        options = dict(stdout_offset=None, stderr_offset=None, stdout_path=None, stderr_path=None)
        from kkrunner.client.backend_execution import follow_native
        status, delivery = await follow_native(
            execution.record.execution, execution._output_observers.emit_bytes,
            subscription=execution._output_observers, follow_options=options,
        )
        assert delivery == {}
        assert not hasattr(execution, "output_error")
        assert status.state == RunState.FINISHED
        assert execution.backend_id == "accepted"
        assert not hasattr(execution, "status")
        assert calls == []

    asyncio.run(scenario())


def test_invalid_submission_status_preserves_accepted_identity(tmp_path):
    from kkrunner.backends.contracts import ObservationUnavailable

    from kkrunner.targets import LocalTarget

    class Transport(LocalTarget):
        def call(self, operation, request):
            return {"remote_id": "accepted", "state": "not-a-native-state"}

    job = native_run(client=execution_configuration("kkrunner", target=Transport()), detached=True)
    request = _configure(job, tmp_path)
    with pytest.raises(ObservationUnavailable):
        drive_native(job, request=request, submit_only=True)
    assert job.backend_id == job.record.execution.backend_id == "accepted"
    assert job.state == RunState.UNKNOWN

@pytest.mark.parametrize("detached", [False, True])
def test_direct_independent_follow_uses_subscription_and_saved_offset(detached):
    from tests._helpers import native_call_run

    async def scenario():
        received = []

        class Transport(TransportTarget):
            async def follow(self, operation, identity, on_output, **options):
                assert identity == "saved"
                assert options["subscription"] is subscription
                assert options["stdout_offset"] == 2
                on_output(b"ved", "out")
                return {"state": "finished", "return_code": 0, "output_drained": True}

        binding = native_call_run(BackendConfig("direct"), Transport(), backend_id="saved", detached=detached)
        binding.add_output_listener(lambda text, kind: received.append((text, kind)))
        subscription = binding._output_observers
        options = dict(stdout_offset=2, stderr_offset=None,
                       stdout_path="out", stderr_path=None)
        from kkrunner.client.backend_execution import follow_native
        status, delivery = await follow_native(
            binding.record.execution, subscription.emit_bytes,
            subscription=subscription, follow_options=options,
        )
        assert status.return_code == 0
        assert delivery == {"output_drained": True}
        assert received == [("ved", "out")]
        assert options["stdout_offset"] == 5

    asyncio.run(scenario())


@pytest.mark.parametrize("drained", [None, False, True])
@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("observe_only", [False, True])
def test_completed_live_call_replays_only_unconfirmed_requested_named_output(tmp_path, drained, requested, observe_only):
    import asyncio
    from kkrunner.backends import configured_backend
    from tests._helpers import native_call_run
    from kkrunner.targets import LocalTarget

    path = tmp_path / "out"
    path.write_bytes(b"saved")
    calls = []

    class Call:
        async def wait(self, subscription):
            facts = {"state": "finished", "return_code": 0}
            if drained is not None:
                facts["output_drained"] = drained
            return facts

    class Target(LocalTarget):
        async def follow(self, operation, identity, on_output, **options):
            calls.append(operation)
            return await super().follow(operation, identity, on_output, **options)

    async def exercise():
        binding = native_call_run(configured_backend("kkrunner"), Target(), backend_id="saved", detached=False)
        binding._call = Call()
        binding._call.observe_only = observe_only
        seen = []
        if requested:
            binding.add_output_listener(lambda text, kind: seen.append(text))
        await asyncio.to_thread(
            binding._monitor_native, follow_options=dict(stdout_path=str(path), stderr_path=None,
                                                               stdout_offset=0, stderr_offset=None),
        )
        assert binding.record.return_code == 0
        replay = requested and drained is not True
        assert len(calls) == int(replay)
        assert "".join(seen) == ("saved" if replay else "")

    asyncio.run(exercise())


@pytest.mark.parametrize("failure", ["io", "stop", "interrupt", "pending", "late_listener"])
def test_native_receipt_is_committed_before_optional_replay(failure, caplog, monkeypatch):
    """Output delivery can neither erase a confirmed result nor require a status query."""
    from tests._helpers import native_call_run

    calls = []

    class Target(TransportTarget):
        async def follow(self, operation, identity, on_output, **options):
            if operation.backend is not None:
                calls.append("native")
                return {"state": "finished", "return_code": 0,
                        "output_pending": failure == "pending", "output_drained": False}
            calls.append("replay")
            assert identity == {}
            assert run.record.state is RunState.FINISHED
            assert run.record.return_code == 0
            assert run._observer is asyncio.current_task()
            if failure == "stop":
                run.stop_observation()
                await asyncio.sleep(0)
                raise asyncio.CancelledError()
            if failure == "interrupt":
                raise KeyboardInterrupt("replay interrupted")
            if failure == "late_listener":
                on_output(b"saved", "out")
                return {"output_drained": True}
            raise OSError("replay failed")

        def call(self, *args, **kwargs):
            pytest.fail("Confirmed native receipt requires no further status query")

    run = native_call_run(BackendConfig("psij"), Target(), backend_id="accepted", detached=True)
    seen = []
    listener = lambda text, kind: seen.append((text, kind))
    if failure == "late_listener":
        publish = run._record_received

        def publish_and_subscribe(*args, **kwargs):
            interrupted = publish(*args, **kwargs)
            run.add_output_listener(listener)
            return interrupted

        monkeypatch.setattr(run, "_record_received", publish_and_subscribe)
    else:
        run.add_output_listener(listener)
    options = dict(stdout_path="out", stderr_path=None, stdout_offset=0, stderr_offset=None)
    if failure == "interrupt":
        with pytest.raises(KeyboardInterrupt, match="replay interrupted"):
            run._monitor_native(follow_options=options)
    else:
        run._monitor_native(follow_options=options)
    assert run.record.state is RunState.FINISHED
    assert run.record.return_code == 0
    assert run._observer is None
    assert calls == (["native"] if failure == "pending" else ["native", "replay"])
    if failure == "io":
        assert "Output delivery failed: replay failed" in caplog.text
    if failure == "pending":
        assert run.record.file_state is RunFileState.WAITING
    if failure == "late_listener":
        assert seen == [("saved", "out")]


def test_read_only_follow_uses_saved_execution_and_raw_bytes():
    from kkrunner.runs.observation import follow_record
    from tests._helpers import native_call_run

    class Target(TransportTarget):
        async def follow(self, operation, identity, on_output, **options):
            assert identity == "saved"
            assert operation.method == "follow"
            assert options["subscription"] is None
            on_output(b"output", "out")
            return {"state": "finished", "return_code": 0}

    run = native_call_run(BackendConfig("direct"), Target(), backend_id="saved")
    seen = []
    before = run.record
    facts = follow_record(before, lambda data, kind: seen.append((data, kind)))
    assert facts["state"] == "finished"
    assert seen == [(b"output", "out")]
    assert run.record is before


@pytest.mark.parametrize("observation_failure", [False, True])
@pytest.mark.parametrize("confirmed", [False, True])
def test_run_publishes_exit_received_during_owned_call_retirement(observation_failure, confirmed, monkeypatch):
    from kkrunner.targets.calls import Call
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from kkrunner.backends.config import BackendConfig
    from kkrunner.execution import RunState
    from kkrunner.targets import Target as TransportTarget
    from tests._helpers import native_call_run, drive_native, prepare_native_submission

    entered = Event()
    retired = []

    class Target(TransportTarget):
        async def open_call(self, operation, request, on_output, **options):
            async def invoke(emit):
                await emit("started", {"state": "running", "remote_id": "job"})
                entered.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    retired.append(run.state)
                    if confirmed:
                        await emit("terminal", {"state": "failed", "return_code": 7, "output_drained": True})
                    else:
                        raise

            async def send(command):
                assert command == b"follow"
                raise RuntimeError("observation control disconnected")

            return Call(invoke, send, output=options["output"])

    run = native_call_run(BackendConfig("direct"), Target(), detached=True)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions",
                        lambda *_: pytest.fail("Use the existing invocation's reply"))
    request = prepare_native_submission(run, {"directory": "."})
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(drive_native, run, request=request)
        try:
            assert entered.wait(5)
            if observation_failure:
                run.add_output_listener(lambda *_: None)
            else:
                run.stop_observation()
        finally:
            if not observation_failure:
                run.stop_observation()
        result = future.result(timeout=5)
    assert retired == [RunState.RUNNING]
    assert result.state == (RunState.FAILED if confirmed else RunState.UNKNOWN)
    assert result.return_code == (7 if confirmed else None)
