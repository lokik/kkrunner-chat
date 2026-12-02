"""Contract regressions for separated backend jobs and client file lifecycles.

Tests do not require SSH, PSI/J, Slurm, or a background server.
"""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock
from types import SimpleNamespace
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


@pytest.mark.parametrize("error_type, terminal, deferred", [
    (OSError, False, True), (OSError, True, True), (asyncio.CancelledError, False, True), (SystemExit, True, True),
    (asyncio.CancelledError, False, False), (asyncio.CancelledError, True, False),
])
def test_observation_failure_preserves_deferred_caller_interrupt(error_type, terminal, deferred, monkeypatch):
    from kkrunner.runs import run as run_module

    native_status = (ExecutionStatus(RunState.FINISHED, return_code=0)
                               if terminal else ExecutionStatus(RunState.RUNNING, file_error="publisher disconnected"))
    initial = (ExecutionStatus(RunState.FINISHED, return_code=0, output_pending=True) if terminal else
               ExecutionStatus(RunState.RUNNING, file_error="publisher disconnected")) if not deferred else ExecutionStatus(RunState.RUNNING)
    error = error_type("native observation failed")
    interruption = KeyboardInterrupt("caller interrupted")
    original_wait = run_module.wait_on_client_loop

    async def follow(*args, **kwargs):
        if terminal and deferred:
            job._record_native(native_status)
        raise error

    def wait_for_native(*args, **kwargs):
        value, error, interrupted = original_wait(*args, **kwargs)
        assert interrupted is None
        return value, error, interruption

    execution = SimpleNamespace(_observe=follow, status=Mock(return_value=native_status))
    job = _fake_run(monkeypatch, execution, backend_id="existing", detached=True, initial_status=initial)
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
    assert execution.status.call_count == int(error_type is OSError and not terminal)
    assert job.state == (RunState.FINISHED if terminal else RunState.UNKNOWN)
    assert job.record.return_code == (0 if terminal else None)
    if not terminal and deferred:
        assert job.record.message == str(error)
        if error_type is OSError:
            assert job.record.file_message == "publisher disconnected"
    assert job._native_scope is None


@pytest.mark.parametrize("delivered, drained, state, delivery_error", [
    (0, None, RunState.FINISHED, False), (3, False, RunState.FINISHED, False),
    (6, True, RunState.FINISHED, False),
    (0, None, RunState.FINISHED, True), (0, None, RunState.CANCELLED, True),
])
def test_named_output_replay_after_native_completion(tmp_path, caplog, delivered, drained, state, delivery_error):
    path = tmp_path / "out"
    data = b"saved\n"
    path.write_bytes(data)
    code = -15 if state is RunState.CANCELLED else 0
    extras = (tmp_path / "err", tmp_path / "other-result.dat")
    for extra in extras:
        extra.write_bytes(data)
    seen, processed = [], []
    def process(outcome):
        assert all(file.read_bytes() == data for file in (path, *extras))
        assert (outcome.state, outcome.return_code) == (state, code)
        processed.append(outcome)
        return outcome

    class Target(LocalTarget):
        async def open_call(self, operation, argument, on_output, **options):
            if operation.backend is None:
                return await super().open_call(operation, argument, on_output, **options)

            async def invoke(emit):
                if delivered:
                    await emit("out", data[:delivered], offset=0)
                facts = {"state": state.value, "return_code": code}
                if delivery_error:
                    facts["output_error"] = "FOLLOW stream truncated"
                if drained is not None:
                    facts["output_drained"] = drained
                await emit("terminal", facts)

            async def send(command):
                pytest.fail("The listener was registered before observation")

            return Call(invoke, send, on_output=on_output, **{
                key: value for key, value in options.items()
                if key in ("output", "submitting", "decode")})

    spec = ExecutionSpec.from_declarations(("unused",), directory=tmp_path, output_file=path,
        **(dict(error_file=extras[0], output_files=(extras[1],)) if delivery_error else {}))
    processor = process if delivery_error else None
    record = Run.create(spec, target=Target(), backend=BackendConfig("direct"), process_result=processor).record
    run = Run(record=replace(record, state=RunState.RUNNING,
        file_state=RunFileState.WAITING, execution=record.execution.submitted("saved")),
        process_result=processor,
        output_listener=None if delivery_error else lambda text, kind: seen.append(text))
    outcome = run.wait()
    assert (outcome.state, outcome.return_code, run.backend_id) == (state, code, "saved")
    assert run.record.failure_phase is None and run.exception is None
    assert all(entry.availability_state == "available" for entry in run.record.files.outputs.entries)
    if delivery_error:
        assert processed == ([outcome] if state is RunState.FINISHED else [])
        assert run.file_state == (RunFileState.POSTPROCESSED if processed else RunFileState.DONE)
        assert "FOLLOW stream truncated" in caplog.text
    else:
        assert "".join(seen) == data.decode() and run.file_state == RunFileState.DONE


@pytest.mark.parametrize("tracked, race", [
    (True, "late_query_after_exit"),
    (False, "late_query_after_progress"), (True, "late_follow_after_exit"),
    (False, "late_cancel_after_exit"), (False, "late_cancel_after_progress"),
    (True, "late_query_after_cancelled_exit"),
])
def test_delayed_native_observation_cannot_replace_newer_evidence(tmp_path, monkeypatch, tracked, race):
    from kkrunner import RunStore, RunManager
    from kkrunner.runs.records import RunRecord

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

    run = _fake_run(monkeypatch, SimpleNamespace(status=status, _observe=observe, cancel=cancel),
                    record=record, manager=manager)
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
