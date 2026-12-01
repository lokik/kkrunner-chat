"""Contract regressions for separated backend jobs and client file lifecycles.

Tests do not require SSH, PSI/J, Slurm, or a background server.
"""

from tests._helpers import execution_configuration, configured_run

from ._helpers import file_fixture
from ._helpers import mapped_file_session
import kkrunner.client.file_session as file_session_module
from kkrunner import FilePlan
from kkrunner.files import OutputFiles
import asyncio
from kkrunner.targets import Target as TransportTarget
import sys
from types import SimpleNamespace

import pytest

from kkrunner.backends.config import BackendConfig
from kkrunner import RunFileState
from kkrunner import ExecutionOutcome, ExecutionSpec, RunState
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
        return self.native_status, None, None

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


def test_backend_job_status_excludes_download_and_processing(tmp_path, monkeypatch):
    execution = _BackendExecution()
    job = _fake_run(monkeypatch, execution, initial_status=execution.native_status, detached=True)
    request = _configure(job, tmp_path)
    drive_native(job, request=request, submit_only=True)
    result = drive_native(job)
    assert result is job.record
    assert result.return_code == 0
    assert job.backend_id == "opaque-job"
    # The committed record is passive; Run.refresh() invokes the backend.
    status = job.record
    assert status.state is RunState.FINISHED
    assert status.return_code == 0
    assert execution.status_calls == 0
    assert _refresh(job) == status
    assert execution.status_calls == 0
    assert not hasattr(job, "_output_targets")
    assert not hasattr(job, "_cache_targets")
    assert not hasattr(job, "_sync_output_files")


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


class _FinishedExecution:

    def __init__(self, events):
        self.events = events
        self.state = RunState.NEW
        self.delivery_error = None
        self.return_code = 0
        self.failure_phase = None
        self.failure_message = None
        self.submitted = False

    def submit(self, record, request, **options):
        self.events.append("submit")
        self.state = RunState.FINISHED
        self.submitted = True
        return "opaque-job", self.status("opaque-job"), None

    async def _observe(self, record, **options):
        self.events.append("observe" if self.submitted else "wait")
        return self.status(record.execution.backend_id), self.delivery_error, None

    def status(self, backend_id):
        return ExecutionStatus(
            self.state, return_code=self.return_code,
            failure_phase=self.failure_phase, message=self.failure_message,
        )

    def close(self):
        return None, None


class _Files:
    def __init__(self, tmp_path, events, *, error=None):
        self.events = events
        self.error = error
        from kkrunner.runs.model import WorkingDirectory
        self.working_directory = WorkingDirectory(str(tmp_path), "/remote/work")
        from kkrunner.files import FileEntry, FileManifest
        from kkrunner.files.manifest import FileMapping
        self.files = FileManifest(
            outputs=OutputFiles(stdout=FileEntry(str(tmp_path / "stdout"), "/remote/work/stdout", availability_state="pending")),
            mapping=FileMapping(str(tmp_path), "/remote/work"),
        )
        self.is_local = self.files_are_local = False  # Failed transfer is a DOWNLOAD failure.

    def prepare_submission(self, *, spec, sync=True, **kwargs):
        self.events.append("stage")
        return {"directory": "."}

    def discover(self, status):
        return self.files

    def finalize(self, status, *, sync=True, digest_regular_files=True):
        self.events.append("sync")
        assert status.state == RunState.FINISHED
        if self.error is not None:
            self.files = self.files.with_outputs(self.files.outputs.settle_pending_files(str(self.error)))
            raise self.error
        from kkrunner.files.availability import snapshot_result_files
        self.files = snapshot_result_files(self.files.with_outputs(self.files.outputs.settle_pending_files()), sync=sync,
                                           digest_regular_files=digest_regular_files)

    def close(self):
        self.events.append("close")


def _run_with_job(monkeypatch, job, files=None, *, initial_status=None, **options):

    client = execution_configuration(target="cluster" if isinstance(files, _Files) else None)
    if isinstance(files, _Files):
        directory = files.working_directory
    else:
        directory, files = files or mapped_file_session(client, ExecutionSpec(("true",)).file_plan)
    backend_id = None
    if job.state != RunState.NEW:
        backend_id = "existing"
        if initial_status is None:
            initial_status = ExecutionStatus(job.state, return_code=job.return_code,
                                             failure_phase=job.failure_phase, message=job.failure_message)
    spec = ExecutionSpec(("true",), file_plan=FilePlan(directory=directory.local)) if backend_id is None else None
    if isinstance(files, _Files):
        from dataclasses import replace
        from types import SimpleNamespace

        handle = SimpleNamespace(name=files.files.outputs.stdout.local_path, flush=lambda: None, close=files.close)
        spec = replace(spec, file_plan=replace(spec.file_plan, output_file=handle))

        def prepare(endpoint, manifest, directory, **kwargs):
            return files.prepare_submission(**kwargs), files.files

        monkeypatch.setattr(file_session_module, "prepare_submission", prepare)
    return _fake_run(monkeypatch, job, (directory, files), client=client, initial_status=initial_status,
               backend_id=backend_id, spec=spec, **options)


@pytest.mark.parametrize("finalized", [False, True])
def test_wait_selects_native_observation_once(tmp_path, monkeypatch, finalized):

    client = execution_configuration()
    execution = _BackendExecution()
    files = mapped_file_session(client, ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path)).file_plan)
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


def _restore_fake_files(monkeypatch, run, staging, tmp_path):
    def validate(target, manifest):
        assert not hasattr(run, "_file_session")
        assert target is run.record.execution.target
        assert run.record.execution.directory == staging.working_directory
        assert manifest == run.record.files == staging.files
        staging.events.append("restore")
        return manifest

    def discover(target, manifest, status):
        return manifest.with_outputs(manifest.outputs.freeze()), None

    def collect(target, manifest, status, **kwargs):
        collected = _Files(tmp_path, staging.events, error=staging.error)
        collected.files = manifest
        try:
            collected.finalize(status, **kwargs)
        except Exception as exc:
            return collected.files, exc
        return collected.files, None

    monkeypatch.setattr(file_session_module, "validate_collection", validate)
    monkeypatch.setattr(file_session_module, "discover_results", discover)
    monkeypatch.setattr(file_session_module, "collect_results", collect)


def test_run_synchronizes_before_postprocessing(tmp_path, monkeypatch):
    events = []
    files = _Files(tmp_path, events)
    def process(outcome):
        assert not hasattr(run, "_file_session")
        events.append("process")
        return outcome.return_code

    run = _run_with_job(monkeypatch, _FinishedExecution(events), files, process_result=process)
    _restore_fake_files(monkeypatch, run, files, tmp_path)
    assert run.run() == 0
    assert run.state == RunState.FINISHED
    # Owned streams must be flushed/closed before postprocessing sees files.
    assert events.index("stage") < events.index("close") < events.index("submit")
    assert events.index("observe") < events.index("restore") < events.index("sync") < events.index("process")
    assert events.count("observe") == 1
    assert events.count("close") == 1  # Only submission owns output handles.
    assert "wait" not in events


def test_download_failure_does_not_change_successful_job_state(tmp_path, monkeypatch):
    events = []
    job = _FinishedExecution(events)
    files = _Files(tmp_path, events, error=OSError("download unavailable"))
    run = _run_with_job(monkeypatch, job, files)
    _restore_fake_files(monkeypatch, run, files, tmp_path)
    with pytest.raises(OSError, match="download unavailable"):
        run.run()
    assert run.state == RunState.FINISHED
    assert run.file_state == RunFileState.FAILED
    assert run.record.file_failure_phase == FailurePhase.DOWNLOAD
    assert run.record.files.outputs.stdout.availability_state == "failed"
    assert run.record.files.outputs.stdout.availability_message == "download unavailable"
    assert events[-1] == "sync"
    assert events.count("close") == 1

@pytest.mark.parametrize(
    "backend_state, expected_state, expected_phase",
    [
        (RunState.FINISHED, RunState.FINISHED, None),
        (RunState.FAILED, RunState.FAILED, FailurePhase.EXECUTION),
        (RunState.CANCELLED, RunState.CANCELLED, None),
    ],
)
def test_local_run_keeps_backend_outcome_despite_observation_failure(
    backend_state, expected_state, expected_phase, caplog, monkeypatch):
    """The authoritative backend result is independent of lost live output."""
    observed = []
    job = _FinishedExecution(observed)
    job.state = backend_state
    job.failure_phase = FailurePhase.EXECUTION if backend_state is RunState.FAILED else None
    delivery_error = OSError("local FOLLOW stream interrupted")
    job.delivery_error = delivery_error
    run = _run_with_job(monkeypatch, job, initial_status=ExecutionStatus(RunState.RUNNING))
    run.wait()
    assert observed == ["wait"]
    assert run.state is expected_state
    assert run.record.failure_phase is expected_phase
    if backend_state is RunState.FINISHED:
        assert run.exception is None
        assert any("local FOLLOW stream interrupted" in message for message in caplog.messages)
        assert run.result.return_code == 0


def test_untracked_run_postprocesses_confirmed_success_after_failed_local_follow(monkeypatch):
    observed = []
    job = _FinishedExecution(observed)
    job.state = RunState.FINISHED
    job.delivery_error = RuntimeError("FOLLOW decoder failed")
    run = _run_with_job(monkeypatch, job, initial_status=ExecutionStatus(RunState.RUNNING),
                        process_result=lambda outcome: observed.append("processed"))
    run.wait()
    assert run.state is RunState.FINISHED
    assert run.record.failure_phase is None
    assert observed == ["wait", "processed"]


def test_incomplete_local_follow_still_collects_backend_files(tmp_path, caplog, monkeypatch):
    from kkrunner.backends import DirectBackend

    spec = ExecutionSpec(
        argv=("true",),
        file_plan=FilePlan(
        directory=str(tmp_path),
        output_file="stdout.txt",
        error_file="stderr.txt",
        output_files=("other-result.dat",),
    ),
    )
    for name in ("stdout.txt", "stderr.txt", "other-result.dat"):
        (tmp_path / name).write_text("authoritative output")
    job = _FinishedExecution([])
    job.state = RunState.FINISHED
    job.delivery_error = OSError("FOLLOW stream truncated")
    files = mapped_file_session(execution_configuration(DirectBackend), spec.file_plan)
    run = _run_with_job(monkeypatch, job, files, initial_status=ExecutionStatus(RunState.RUNNING))
    run.wait()
    assert run.state is RunState.FINISHED
    assert any("FOLLOW stream truncated" in message for message in caplog.messages)
    assert all(entry.availability_state == "available" for _, entries in run.record.files.outputs.result_groups() for entry in entries)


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


def test_late_status_query_does_not_replace_stream_completion(tmp_path, monkeypatch):
    from threading import Event, Thread

    execution = _BackendExecution()
    job = _fake_run(monkeypatch, execution, initial_status=execution.native_status, detached=True)
    entered = Event()
    release_query = Event()
    finish = Event()
    refreshed = []

    def status(backend_id):
        entered.set()
        assert release_query.wait(5)
        return ExecutionStatus(RunState.RUNNING)

    async def observe(record, *, follow_options=None):
        assert await asyncio.to_thread(finish.wait, 5)
        return ExecutionStatus(RunState.FAILED, return_code=7), None, None

    execution.status = status
    execution._observe = observe
    request = _configure(job, tmp_path)
    drive_native(job, request=request, submit_only=True)
    query = Thread(target=lambda: refreshed.append(_refresh(job)), daemon=True)
    query.start()
    try:
        assert entered.wait(5)
        finish.set()
        assert drive_native(job).return_code == 7
    finally:
        finish.set()
        release_query.set()
        query.join(5)
    assert not query.is_alive()
    assert [(record.state, record.return_code) for record in refreshed] == [(RunState.FAILED, 7)]
    assert job.state == RunState.FAILED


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
            await asyncio.to_thread(binding._monitor_native, None, follow_options=options)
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


def test_late_cancel_reply_does_not_replace_observed_outcome():
    from kkrunner.backends import SupervisedBackend

    async def scenario():
        from threading import Event
        entered, release = Event(), Event()

        from kkrunner.targets import LocalTarget

        class Transport(LocalTarget):
            def call(self, operation, token):
                entered.set()
                assert release.wait(5)
                return {"state": "running"}

            async def follow(self, *args, **kwargs):
                return {"state": "finished", "return_code": 0}

        backend = BackendConfig("kkrunner")
        job = native_run(client=execution_configuration(backend, target=Transport()), backend_id="existing",
                         initial_status=ExecutionStatus(RunState.RUNNING), detached=True)
        cancellation = asyncio.create_task(asyncio.to_thread(job._cancel_native, job.record))
        assert await asyncio.to_thread(entered.wait, 5)
        assert await asyncio.to_thread(job._execute_native) is None
        release.set()
        status, error, interrupted = await cancellation
        assert error is interrupted is None
        assert status.state == RunState.RUNNING
        assert _refresh(job) == job.record
        assert job.record.return_code == 0

    from kkrunner.support.client_loop import run_on_client_loop_sync

    run_on_client_loop_sync(scenario)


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


def test_confirmed_terminal_status_survives_weaker_observer_reply(tmp_path, monkeypatch):
    from threading import Event

    execution = _BackendExecution()
    execution.native_status = ExecutionStatus(RunState.RUNNING)
    entered, release = Event(), Event()

    async def observe(record, *, follow_options=None):
        entered.set()
        assert await asyncio.to_thread(release.wait, 5)
        return ExecutionStatus(RunState.UNKNOWN), None, None

    def status(backend_id):
        return ExecutionStatus(RunState.FINISHED, return_code=0)

    execution._observe = observe
    execution.status = status
    job = _fake_run(monkeypatch, execution, backend_id="existing", initial_status=execution.native_status, detached=True)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(drive_native, job)
        try:
            assert entered.wait(5)
            refreshed = _refresh(job)
            assert (refreshed.state, refreshed.return_code) == (RunState.FINISHED, 0)
        finally:
            release.set()
        record = future.result(timeout=5)
        assert record.state == RunState.FINISHED
        assert record.return_code == 0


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


def test_liveness_only_exit_is_refined_by_later_native_code(tmp_path, monkeypatch):
    execution = _BackendExecution()
    execution.native_status = ExecutionStatus(RunState.FINISHED)

    def status(backend_id):
        return ExecutionStatus(RunState.FAILED, return_code=7, failure_phase="execution")

    execution.status = status
    job = _fake_run(monkeypatch, execution, backend_id="existing", initial_status=execution.native_status, detached=True)
    assert _refresh(job).return_code == 7
    assert job.state == RunState.FAILED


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


def test_cancelled_job_keeps_outcome_when_observer_supplies_code(tmp_path, monkeypatch):
    execution = _BackendExecution()
    execution.native_status = ExecutionStatus(RunState.CANCELLED)

    async def observe(*args, **kwargs):
        return ExecutionStatus(RunState.FAILED, return_code=-15, failure_phase="execution"), None, None

    execution._observe = observe
    job = _fake_run(monkeypatch, execution, backend_id="existing", initial_status=execution.native_status, detached=True)
    record = drive_native(job)
    assert record.state == RunState.CANCELLED
    assert record.return_code == -15


def test_late_nonterminal_refresh_does_not_replace_newer_observation(tmp_path, monkeypatch):
    from threading import Event, Thread

    execution = _BackendExecution()
    execution.native_status = ExecutionStatus(RunState.QUEUED)
    entered, release = Event(), Event()

    def status(backend_id):
        entered.set()
        assert release.wait(5)
        return ExecutionStatus(RunState.QUEUED)

    execution.status = status
    job = _fake_run(monkeypatch, execution, backend_id="existing", initial_status=execution.native_status, detached=True)
    query = Thread(target=job.refresh)
    query.start()
    try:
        assert entered.wait(5)
        job._record_native(ExecutionStatus(RunState.RUNNING))
    finally:
        release.set()
        query.join(5)
    assert not query.is_alive()
    assert job.state == RunState.RUNNING


def test_unavailable_status_does_not_restore_stale_running_state(monkeypatch):

    from kkrunner.targets import LocalTarget

    client = execution_configuration("direct")

    def unavailable(self, operation, identities):
        assert operation.method == "status"
        assert identities == ["existing"]
        raise OSError("status connection lost")

    monkeypatch.setattr(LocalTarget, "call", unavailable)
    job = native_run(client=client, backend_id="existing",
                     initial_status=ExecutionStatus(RunState.RUNNING), detached=True)
    job.stop_observation()
    drive_native(job)
    assert job.state == RunState.UNKNOWN
    assert _refresh(job).state == RunState.UNKNOWN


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
        status, error, replay = await execution._observe_native(execution.record, follow_options=options)
        assert error is replay is None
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
        status, error, replay = await binding._observe_native(binding.record, follow_options=options)
        assert status.return_code == 0
        assert error is replay is None
        assert received == [("ved", "out")]
        assert options["stdout_offset"] == 5

    asyncio.run(scenario())


@pytest.mark.parametrize("process", [False, True])
def test_local_successful_collection_releases_staging_before_launch(tmp_path, monkeypatch, process):
    from kkrunner.backends import DirectBackend

    operations = []
    stage = file_session_module.prepare_submission
    collect = file_session_module.collect_results

    def prepare(*args, **kwargs):
        operations.append("stage")
        return stage(*args, **kwargs)

    def finalize(*args, **kwargs):
        operations.append("collect")
        return collect(*args, **kwargs)

    monkeypatch.setattr(file_session_module, "prepare_submission", prepare)
    monkeypatch.setattr(file_session_module, "collect_results", finalize)

    def postprocess(outcome):
        assert not hasattr(run, "_file_session")
        return outcome

    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec(
            (sys.executable, "-c", "print('output')"),
            file_plan=FilePlan(directory=tmp_path, output_file="out"),
        ),
        process_result=postprocess if process else None,
    )
    observed = []
    assert run.run(on_submitted=lambda run: observed.append(tuple(operations))).return_code == 0
    assert observed == [("stage",)]
    assert not hasattr(run, "_file_session")
    assert not hasattr(run, "_output_handles")
    assert operations == ["stage", "collect"]
    assert (tmp_path / "out").read_text() == "output\n"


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
            binding._monitor_native, None, follow_options=dict(stdout_path=str(path), stderr_path=None,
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
                return {"state": "finished", "return_code": 0, "output_drained": True}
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
            run._monitor_native(None, follow_options=options)
    else:
        run._monitor_native(None, follow_options=options)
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
