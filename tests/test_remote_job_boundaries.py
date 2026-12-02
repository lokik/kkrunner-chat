"""Contract regressions for separated backend jobs and client file lifecycles.

Tests do not require SSH, PSI/J, Slurm, or a background server.
"""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock
from kkrunner import Run
from kkrunner.files import FileManifest
from kkrunner.runs.model import WorkingDirectory
from kkrunner.targets import LocalTarget
from dataclasses import replace
from kkrunner.targets.calls import Call
from tests._helpers import native_call_run
from kkrunner.backends.contracts import decode_reply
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
                        lambda *metadata: ((i, execution.status(item.backend_id)) for i, item in enumerate(metadata)))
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
        return self.native_status, {}

    def status(self, backend_id):
        self.status_calls += 1
        return self.native_status

    @live_cancel
    async def cancel(self, record):
        return None

    def close(self):
        return None, None, None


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


def test_wait_does_not_observe_abandoned_files(tmp_path, monkeypatch):
    client = execution_configuration()
    execution = _BackendExecution()
    files = mapped_file_session(client, ExecutionSpec.from_declarations(("true",), directory=tmp_path))
    run = _fake_run(monkeypatch, execution, files, client=client, backend_id="existing",
                    initial_status=ExecutionStatus(RunState.RUNNING))
    run._record = run.record.update_files(file_state=RunFileState.FAILED,
                                          file_failure_phase=FailurePhase.FILES,
                                          file_message="files abandoned")

    async def unexpected(*args, **kwargs):
        pytest.fail("Abandoned file history cannot be observed")

    monkeypatch.setattr(execution, "_observe", unexpected)
    with pytest.raises(RuntimeError, match="files abandoned"):
        run.wait()
    assert run.state is RunState.RUNNING


@pytest.mark.parametrize("remote, code, download_fails", [
    (False, 0, False), (False, 7, False), (True, 0, False), (True, 17, True),
])
def test_collection_precedes_processing_and_preserves_native_exit(tmp_path, monkeypatch, remote, code, download_fails):
    from kkrunner import RunManager, MemoryRunStore
    from kkrunner.files import FileMapping, transport
    from tests.transfer_helpers import LoopbackSshTransport

    local = tmp_path / "local"
    local.mkdir()
    target_dir = tmp_path / "remote" if remote else local
    manager = RunManager(MemoryRunStore()) if code == 7 else False
    expected = RunState.FAILED if code else RunState.FINISHED
    seen = []

    def process(outcome):
        assert (local / "stdout").read_text() == "answer\n"
        assert (outcome.state, outcome.return_code) == (expected, code)
        assert run.state == expected and run.file_state == RunFileState.POSTPROCESSING
        assert run.result is None
        if manager:
            assert manager.store.get(run.id).file_state == RunFileState.POSTPROCESSING
        seen.append(outcome)
        return outcome

    options = dict(mapping=FileMapping(local, target_dir)) if remote else {}
    run = Run.create(ExecutionSpec.from_declarations(
        (sys.executable, "-c", f"print('answer'); raise SystemExit({code})"),
        directory=local, output_file="stdout", **options),
        target=LoopbackSshTransport() if remote else LocalTarget(),
        tracked=manager, process_result=process)

    if download_fails:
        def fail_transfer(*args, **kwargs):
            assert (target_dir / "stdout").read_text() == "answer\n"
            raise OSError("download unavailable")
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
        assert seen == [result] and result.return_code == code
        assert run.file_state == RunFileState.POSTPROCESSED
        assert run.record.finished_at is not None
        if manager:
            assert manager.store.get(run.id) == run.record
    assert (target_dir / "stdout").read_text() == "answer\n"
    assert (run.state, run.record.return_code) == (expected, code)
    assert run.record.failure_phase == (FailurePhase.EXECUTION if code else None)


@pytest.mark.parametrize("state, code, producer_error", [
    (RunState.FINISHED, 0, None), (RunState.CANCELLED, -15, None),
    (RunState.FINISHED, 0, "publisher lost"),
])
def test_incomplete_live_output_does_not_replace_native_result_or_files(tmp_path, monkeypatch, caplog, state, code, producer_error):
    names = ("stdout.txt", "stderr.txt", "other-result.dat")
    spec = ExecutionSpec.from_declarations(("true",),
        directory=tmp_path, output_file=names[0], error_file=names[1], output_files=(names[2],),
    )
    for name in names:
        (tmp_path / name).write_text("authoritative output")
    execution = _BackendExecution()
    phase = FailurePhase.EXECUTION if state is RunState.FAILED else None

    async def observe(*args, **kwargs):
        return ExecutionStatus(state, return_code=code, failure_phase=phase, file_error=producer_error), {"output_error": "FOLLOW stream truncated"}

    execution._observe = observe
    seen = []

    def process(outcome):
        assert all((tmp_path / name).read_text() == "authoritative output" for name in names)
        seen.append(outcome)
        return outcome

    files = WorkingDirectory(str(tmp_path)), file_fixture(LocalTarget(), spec.files)
    run = _fake_run(monkeypatch, execution, files=files, backend_id="existing", detached=True,
                    initial_status=ExecutionStatus(RunState.RUNNING), process_result=process)
    if producer_error is not None:
        from kkrunner.client import file_session
        monkeypatch.setattr(file_session, "discover_results", lambda *a, **k: pytest.fail("A failed publisher must not collect files"))
        monkeypatch.setattr(file_session, "collect_results", lambda *a, **k: pytest.fail("A failed publisher must not collect files"))
        with pytest.raises(OSError, match=producer_error):
            run.wait()
        assert (run.state, run.record.return_code, run.record.failure_phase) == (state, code, phase)
        assert run.file_state == RunFileState.FAILED
        assert run.record.file_failure_phase == FailurePhase.OUTPUT
        assert run.record.files.outputs.stdout.availability_message == producer_error
        assert run.record.files.outputs.captured_at is None and not seen
        assert all((tmp_path / name).read_text() == "authoritative output" for name in names)
        return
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


@pytest.mark.parametrize("error_type, terminal, deferred", [
    (OSError, False, True), (OSError, True, True), (asyncio.CancelledError, False, True), (SystemExit, True, True),
    (asyncio.CancelledError, False, False), (asyncio.CancelledError, True, False),
])
def test_observation_failure_preserves_deferred_caller_interrupt(error_type, terminal, deferred, monkeypatch):
    from kkrunner.runs import run as run_module

    execution = _BackendExecution()
    execution.native_status = (ExecutionStatus(RunState.FINISHED, return_code=0)
                               if terminal else ExecutionStatus(RunState.RUNNING, file_error="publisher disconnected"))
    initial = (ExecutionStatus(RunState.FINISHED, return_code=0, output_pending=True) if terminal else
               ExecutionStatus(RunState.RUNNING, file_error="publisher disconnected")) if not deferred else ExecutionStatus(RunState.RUNNING)
    job = _fake_run(monkeypatch, execution, backend_id="existing", detached=True, initial_status=initial)
    error = error_type("native observation failed")
    interruption = KeyboardInterrupt("caller interrupted")
    original_wait = run_module.wait_on_client_loop

    async def follow(*args, **kwargs):
        if terminal and deferred:
            job._record_native(execution.native_status)
        raise error

    def wait_for_native(*args, **kwargs):
        value, error, interrupted = original_wait(*args, **kwargs)
        assert interrupted is None
        return value, error, interruption

    monkeypatch.setattr(execution, "_observe", follow)
    if deferred:
        monkeypatch.setattr(run_module, "wait_on_client_loop", wait_for_native)
        with pytest.raises(KeyboardInterrupt) as caught:
            drive_native(job)
        assert caught.value is interruption and caught.value.__cause__ is error
    else:
        with pytest.raises(asyncio.CancelledError, match="native observation failed"):
            drive_native(job)
        if not terminal:
            assert job.record.file_failure_phase == FailurePhase.OUTPUT
            assert job.record.file_message == "publisher disconnected"
    assert execution.status_calls == int(error_type is OSError and not terminal)
    assert job.state == (RunState.FINISHED if terminal else RunState.UNKNOWN)
    assert job.record.return_code == (0 if terminal else None)
    if not terminal and deferred:
        assert job.record.message == str(error)
        if error_type is OSError:
            assert job.record.file_message == "publisher disconnected"
    assert job._native_scope is None


@pytest.mark.parametrize("delivered, drained", [(0, None), (3, False), (6, True)])
def test_named_output_replay_after_native_completion(tmp_path, delivered, drained):
    path = tmp_path / "out"
    data = b"saved\n"
    path.write_bytes(data)
    seen = []

    class Target(LocalTarget):
        async def open_call(self, operation, argument, on_output, **options):
            if operation.backend is None:
                return await super().open_call(operation, argument, on_output, **options)

            async def invoke(emit):
                if delivered:
                    await emit("out", data[:delivered], offset=0)
                facts = {"state": "finished", "return_code": 0}
                if drained is not None:
                    facts["output_drained"] = drained
                await emit("terminal", facts)

            async def send(command):
                pytest.fail("The listener was registered before observation")

            return Call(invoke, send, on_output=on_output, **{
                key: value for key, value in options.items()
                if key in ("output", "submitting", "decode")})

    spec = ExecutionSpec.from_declarations(("unused",), directory=tmp_path, output_file=path)
    record = Run.create(spec, target=Target(), backend=BackendConfig("direct")).record
    run = Run(record=replace(record, state=RunState.RUNNING,
        file_state=RunFileState.WAITING, execution=record.execution.submitted("saved")),
        output_listener=lambda text, kind: seen.append(text))
    assert run.wait().return_code == 0
    assert "".join(seen) == data.decode()
    assert run.backend_id == "saved"
    assert run.file_state == RunFileState.DONE


@pytest.mark.parametrize("tracked, race", [
    (True, "late_query_after_exit"),
    (False, "late_query_after_progress"), (True, "late_follow_after_exit"),
    (False, "late_cancel_after_exit"), (False, "late_cancel_after_progress"),
    (True, "late_query_after_cancelled_exit"),
])
def test_delayed_native_observation_cannot_replace_newer_evidence(tmp_path, monkeypatch, tracked, race):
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
            return ExecutionStatus(RunState.UNKNOWN), {}
        return exit_status, {}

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
        elif race.startswith("late_cancel"):
            future = pool.submit(run.cancel)
        else:
            future = pool.submit(run.refresh)
        try:
            assert entered.wait(5)
            if race == "late_follow_after_exit":
                run.refresh()
            elif race == "late_query_after_exit":
                assert run.wait().return_code == 7
            elif race.endswith("after_progress"):
                run._record_native(ExecutionStatus(RunState.RUNNING))
            elif race == "late_query_after_cancelled_exit":
                run._record_native(ExecutionStatus(RunState.CANCELLED))
                run._record_native(exit_status)
            else:
                run._record_native(exit_status)
        finally:
            release.set()
        reply = future.result(timeout=5)
        if race == "late_cancel_after_progress":
            assert reply.state == RunState.QUEUED
    expected = ((RunState.RUNNING, None) if race.endswith("after_progress") else
                (RunState.CANCELLED, 7) if race == "late_query_after_cancelled_exit" else
                (RunState.FAILED, 7))
    assert (run.state, run.record.return_code) == expected
    assert run.backend_id == "existing"
    if tracked:
        assert manager.store.get(run.id) == run.record


@pytest.mark.parametrize("failure", ["io", "interrupt", "pending", "unobserved"])
def test_native_receipt_is_committed_before_optional_replay(failure, caplog, monkeypatch):
    calls = []
    class Target(TransportTarget):
        async def follow(self, operation, identity, on_output, **options):
            if operation.backend is not None:
                calls.append("native")
                return decode_reply({"state": "finished", "return_code": 0,
                    "output_pending": {"pending": True, "unobserved": None}.get(failure, False),
                    "output_drained": False})
            calls.append("replay")
            assert run.record.state is RunState.FINISHED and run.record.return_code == 0
            if failure == "interrupt":
                raise KeyboardInterrupt("replay interrupted")
            raise OSError("replay failed")

        def call(self, *args, **kwargs):
            pytest.fail("Confirmed native receipt requires no further status query")

    run = native_call_run(BackendConfig("psij"), Target(), backend_id="accepted", detached=True)
    run.add_output_listener(lambda *_: None)
    options = dict(stdout_path="out", stderr_path=None, stdout_offset=0, stderr_offset=None)
    monkeypatch.setattr(run, "_configure_observation", lambda **_: options)
    if failure == "interrupt":
        with pytest.raises(KeyboardInterrupt, match="replay interrupted"):
            run._execute_native()
    else:
        run._execute_native()
    assert run.record.state is RunState.FINISHED and run.record.return_code == 0
    if failure in ("pending", "unobserved"):
        assert calls == ["native"] and run.record.file_state is RunFileState.WAITING
    else:
        assert calls == ["native", "replay"]
        if failure == "io":
            assert "Output delivery failed: replay failed" in caplog.text


@pytest.mark.parametrize("observation_failure, confirmed", [
    (False, False), (False, True), (True, False), (True, True), ("lost", False),
])
def test_run_publishes_exit_received_during_owned_call_retirement(observation_failure, confirmed, monkeypatch, caplog):
    from kkrunner.backends.contracts import ObservationUnavailable

    entered = Event()
    retired = []

    class Target(TransportTarget):
        async def open_call(self, operation, request, on_output, **options):
            async def invoke(emit):
                await emit("started", {"state": "running", "remote_id": "job"})
                entered.set()
                if observation_failure == "lost":
                    await emit("out", b"output", offset=0)
                    raise ObservationUnavailable("disconnected")
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    retired.append(run.state)
                    if confirmed:
                        await emit("terminal", {"state": "failed", "return_code": 7, "output_error": "delivery failed"})
                    else:
                        raise

            async def send(command):
                if command == b"follow":
                    raise RuntimeError("observation control disconnected")
                assert command == b"unfollow"

            def receive(*_):
                raise OSError("delivery failed")

            return Call(invoke, send, output=options["output"], on_output=receive)

    lost = observation_failure == "lost"
    run = native_call_run(BackendConfig("kkrunner" if lost else "direct"), Target(), detached=True)
    if lost:
        run.add_output_listener(lambda *_: None)

    def status(*_):
        assert lost and run._call is None
        return [(0, ExecutionStatus(RunState.FAILED, 7))]
    query = Mock(side_effect=status)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", query)
    publish = Mock(wraps=run._record_native)
    monkeypatch.setattr(run, "_record_native", publish)
    request = prepare_native_submission(run, {"directory": "."})
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(drive_native, run, request=request)
        try:
            assert entered.wait(5)
            if observation_failure is True:
                run.add_output_listener(lambda *_: None)
            elif not observation_failure:
                run.stop_observation()
        finally:
            if not observation_failure:
                run.stop_observation()
        result = future.result(timeout=5)
    assert retired == ([] if lost else [RunState.RUNNING])
    assert (result.state, result.return_code) == ((RunState.FAILED, 7) if confirmed or lost else (RunState.UNKNOWN, None))
    assert query.call_count == int(lost)
    assert sum(c.args[0].state.is_terminal for c in publish.call_args_list) == int(confirmed or lost)
    assert caplog.messages.count("Output delivery failed: delivery failed") == int(confirmed or lost)
