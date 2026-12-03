"""Contract regressions for separated backend jobs and client file lifecycles.

Tests do not require SSH, PSI/J, Slurm, or a background server.
"""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock
from types import SimpleNamespace
from kkrunner import Run
from kkrunner.targets import LocalTarget
from dataclasses import replace
from kkrunner.targets.calls import Call
from tests._helpers import native_call_run
from kkrunner.backends.contracts import decode_reply
from kkrunner.remote.stream import StreamProtocolError
from tests._helpers import execution_configuration

import asyncio
from kkrunner.targets import Target as TransportTarget
import sys

import pytest

from kkrunner.backends.config import BackendConfig
from kkrunner import RunFileState
from kkrunner import ExecutionSpec, RunState
from kkrunner.execution import ExecutionStatus
from tests._helpers import native_run, prepare_native_submission, drive_native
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
    (StreamProtocolError, False, False),
])
def test_observation_failure_preserves_deferred_caller_interrupt(error_type, terminal, deferred, monkeypatch):
    from kkrunner.runs import run as run_module

    native_status = (ExecutionStatus(RunState.FINISHED, return_code=0)
                               if terminal else ExecutionStatus(RunState.RUNNING, file_error="publisher disconnected"))
    initial = (ExecutionStatus(RunState.FINISHED, return_code=0, output_pending=True) if terminal else
               ExecutionStatus(RunState.RUNNING, file_error="publisher disconnected")) if not deferred else ExecutionStatus(RunState.RUNNING)
    protocol = error_type is StreamProtocolError
    if protocol:
        initial = ExecutionStatus(RunState.RUNNING)
    error = error_type("Unknown stream protocol" if protocol else "native observation failed")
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
    if protocol:
        execution.status.side_effect = ValueError("status parsing failed")
    job = _fake_run(monkeypatch, execution, backend_id="existing", detached=True, initial_status=initial,
                    client=execution_configuration("psij") if protocol else None)
    if protocol:
        drive_native(job)
        assert job.record.message == str(error) and job.record.failure_phase is None
        execution.status.assert_called_once_with("existing")
    elif deferred:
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
    assert execution.status.call_count == int(protocol or error_type is OSError and not terminal)
    assert job.state == (RunState.FINISHED if terminal else RunState.UNKNOWN)
    assert job.record.return_code == (0 if terminal else None)
    if not terminal and deferred:
        assert job.record.message == str(error)
        if error_type is OSError:
            assert job.record.file_message == "publisher disconnected"
    assert job._native_scope is None


@pytest.mark.parametrize("failure", [None, "delivery", "cancelled", "io", "interrupt", "pending", "unobserved"])
def test_named_output_replay_after_native_completion(tmp_path, caplog, failure):
    state = RunState.CANCELLED if failure == "cancelled" else RunState.FINISHED
    delivery_error = failure in ("delivery", "cancelled")
    path = tmp_path / "out"
    data = b"saved\n"
    path.write_bytes(data)
    code = -15 if state is RunState.CANCELLED else 0
    extras = (tmp_path / "err", tmp_path / "other-result.dat")
    for extra in extras:
        extra.write_bytes(data)
    seen, processed, calls = [], [], []

    def process(outcome):
        assert all(file.read_bytes() == data for file in (path, *extras))
        assert (outcome.state, outcome.return_code) == (state, code)
        processed.append(outcome)
        return outcome

    class Target(LocalTarget):
        async def follow(self, operation, identity, on_output, **options):
            if operation.backend is None:
                calls.append("replay")
                assert run.state is state and run.record.return_code == code
                if failure == "interrupt":
                    raise KeyboardInterrupt("replay interrupted")
                if failure == "io":
                    raise OSError("replay failed")
                return await super().follow(operation, identity, on_output, **options)
            calls.append("native")
            if failure is None:
                on_output(data[:3], "out", offset=0)
            facts = {"state": state.value, "return_code": code}
            if delivery_error:
                facts["output_error"] = "FOLLOW stream truncated"
            if failure in ("pending", "unobserved"):
                facts["output_pending"] = True if failure == "pending" else None
            if not delivery_error:
                facts["output_drained"] = False
            return decode_reply(facts)

        def call(self, operation, *args, **kwargs):
            assert operation.method != "status", "Confirmed native receipt requires no further status query"
            return super().call(operation, *args, **kwargs)

    spec = ExecutionSpec.from_declarations(("unused",), directory=tmp_path, output_file=path,
        **(dict(error_file=extras[0], output_files=(extras[1],)) if delivery_error else {}))
    processor = process if delivery_error else None
    record = Run.create(spec, target=Target(), backend=BackendConfig("psij" if failure and not delivery_error else "direct"),
                        process_result=processor).record
    run = Run(record=replace(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
        execution=record.execution.submitted("saved")), process_result=processor,
        output_listener=None if delivery_error else lambda text, kind: seen.append(text))
    if failure in ("io", "interrupt", "pending", "unobserved"):
        if failure == "interrupt":
            with pytest.raises(KeyboardInterrupt, match="replay interrupted"):
                drive_native(run)
        else:
            drive_native(run)
        assert run.state is RunState.FINISHED and run.record.return_code == 0
        if failure in ("pending", "unobserved"):
            assert calls == ["native"] and run.file_state == RunFileState.WAITING
        else:
            assert calls == ["native", "replay"]
            if failure == "io":
                assert "Output delivery failed: replay failed" in caplog.text
        return

    outcome = run.wait()
    assert (outcome.state, outcome.return_code, run.backend_id) == (state, code, "saved")
    assert run.record.failure_phase is None and run.exception is None
    assert all(entry.availability_state == "available" for entry in run.record.files.outputs.entries)
    if delivery_error:
        assert calls == ["native"]
        assert processed == ([outcome] if state is RunState.FINISHED else [])
        assert run.file_state == (RunFileState.POSTPROCESSED if processed else RunFileState.DONE)
        assert "FOLLOW stream truncated" in caplog.text
    else:
        assert calls == ["native", "replay"]
        assert "".join(seen) == data.decode() and run.file_state == RunFileState.DONE


@pytest.mark.parametrize("late_follow", [False, True])
def test_delayed_native_observation_cannot_replace_newer_evidence(tmp_path, monkeypatch, late_follow):
    from kkrunner import RunStore, RunManager
    from kkrunner.runs.records import RunRecord

    entered, release = Event(), Event()
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(directory=tmp_path, detached=True))
    record = record.update_native(ExecutionStatus(RunState.QUEUED), backend_id="existing")
    record = record.update_files(file_state=RunFileState.WAITING)
    terminal = ExecutionStatus(RunState.FAILED, return_code=7)

    def status(backend_id):
        assert backend_id == "existing"
        if late_follow:
            return terminal
        entered.set()
        assert release.wait(5)
        return ExecutionStatus(RunState.QUEUED)

    async def observe(*args, **kwargs):
        if late_follow:
            entered.set()
            assert await asyncio.to_thread(release.wait, 5)
            return ExecutionStatus(RunState.UNKNOWN), {}
        return terminal, {}

    run = _fake_run(monkeypatch, SimpleNamespace(status=status, _observe=observe),
                    record=record, manager=manager)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run.wait if late_follow else run.refresh)
        try:
            assert entered.wait(5)
            if late_follow:
                run.refresh()
            else:
                assert run.wait().return_code == 7
        finally:
            release.set()
        future.result(timeout=5)
    assert (run.state, run.record.return_code, run.backend_id) == (RunState.FAILED, 7, "existing")
    assert manager.store.get(run.id) == run.record


@pytest.mark.parametrize("observation_failure, confirmed", [
    (False, False), (False, True), (True, False), (True, True), ("lost", False), ("attached", True),
])
def test_run_publishes_exit_received_during_owned_call_retirement(observation_failure, confirmed, monkeypatch, caplog):
    from kkrunner.backends.contracts import ObservationUnavailable

    entered, observing = Event(), Event()
    retired = []
    attached = observation_failure == "attached"

    class Target(TransportTarget):
        async def open_call(self, operation, request, on_output, **options):
            async def invoke(emit):
                await emit("started", {"state": "running", "remote_id": "job"})
                entered.set()
                if observation_failure == "lost":
                    await emit("out", b"output", offset=0)
                    raise ObservationUnavailable("disconnected")
                try:
                    if attached:
                        assert await asyncio.to_thread(observing.wait, 5)
                        await emit("terminal", {"state": "failed", "return_code": 7, "output_error": "delivery failed"})
                        return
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

            call = Call(invoke, send, output=options["output"], on_output=receive)
            if attached:
                original = call.wait

                async def wait(*args, **kwargs):
                    if not kwargs.get("acceptance"):
                        observing.set()
                    return await original(*args, **kwargs)

                call.wait = wait
            return call

    lost = observation_failure == "lost"
    run = native_call_run(BackendConfig("kkrunner" if lost else "direct"), Target(), detached=not attached)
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
        future = pool.submit(drive_native, run, request=request,
                             on_submitted=(lambda run: run.stop_observation()) if attached else None)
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
    assert retired == ([] if lost or attached else [RunState.RUNNING])
    assert (result.state, result.return_code) == ((RunState.FAILED, 7) if confirmed or lost else (RunState.UNKNOWN, None))
    assert query.call_count == int(lost)
    assert sum(c.args[0].state.is_terminal for c in publish.call_args_list) == int(confirmed or lost)
    assert caplog.messages.count("Output delivery failed: delivery failed") == int(confirmed or lost)
