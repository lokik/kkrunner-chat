"""Execution status projection and observable client postprocessing."""

from kkrunner.files import FileManifest, FileMapping

from kkrunner.runs.records import RunRecord
from tests._helpers import execution_configuration, configured_run

from kkrunner import FilePlan
from kkrunner.files import OutputFiles

import sys
from threading import Event

import pytest

from ._helpers import save_snapshot

from kkrunner.files.availability import capture_result_files
from kkrunner import RunFileState
from kkrunner import ExecutionSpec, RunState, RunStore
from kkrunner.backends import DirectBackend, SupervisedBackend
from kkrunner.targets import SshTarget
from kkrunner.runs import FailurePhase
from kkrunner.execution import ExecutionStatus
from kkrunner.runs.run import Run
from kkrunner.runs.manager import RunManager


def _record(tmp_path, monkeypatch, state, *, remote=False, phase=None, initial=RunState.RUNNING):
    from kkrunner.backends.support.messages import status_reply

    client = execution_configuration(SupervisedBackend, target=SshTarget("cluster") if remote else None)
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, target=client.target, backend=client.backend,
        remote_directory="/remote/job" if remote else None,
        files=FileManifest(mapping=FileMapping(tmp_path, "/remote/job") if remote else None),
        processing_required=True,
    ))
    record = save_snapshot(record, state=initial, file_state=RunFileState.WAITING,
                           execution=record.execution.submitted("job-1"))
    code = 0 if state == RunState.FINISHED else 1 if state.is_terminal else None

    def call(target, operation, identity):
        if operation.method == "status":
            assert identity == ["job-1"]
            return [status_reply(state, code, failure_phase=phase)]
        assert operation.method == "acknowledge" and identity == "job-1"
        return True

    monkeypatch.setattr(type(client.target), "call", call)
    return manager, record


@pytest.mark.parametrize("remote, state, phase, file_state", [
    (False, RunState.FINISHED, None, RunFileState.READY),
    (False, RunState.FAILED, FailurePhase.EXECUTION, RunFileState.READY),
    (True, RunState.FINISHED, None, RunFileState.DISCOVERING),
    (True, RunState.CANCELLED, None, RunFileState.DISCOVERING),
    (True, RunState.FAILED, FailurePhase.EXECUTION, RunFileState.DISCOVERING),
    (True, RunState.FAILED, FailurePhase.SUBMISSION, RunFileState.DONE),
    (True, RunState.FAILED, FailurePhase.LAUNCH, RunFileState.DONE),
])
def test_refresh_preserves_native_outcome_and_selects_file_progress(
    tmp_path, monkeypatch, remote, state, phase, file_state,
):
    manager, record = _record(tmp_path, monkeypatch, state, remote=remote, phase=phase)
    (refreshed,) = manager.refresh((record,))
    assert refreshed.state == state
    assert refreshed.failure_phase == phase
    if state == RunState.FINISHED or not remote:
        assert refreshed.return_code == (0 if state == RunState.FINISHED else 1)
    assert refreshed.file_state == file_state
    assert refreshed in manager.store.runs(active=not file_state.is_terminal)


def test_failed_wait_keeps_original_error_when_backend_status_is_unavailable(tmp_path, monkeypatch):
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=str(tmp_path))), tracked=False,
    )

    def fail_run(*, on_submitted=None, **kwargs):
        from kkrunner.execution import ExecutionStatus
        run._record_native(ExecutionStatus(RunState.RUNNING))
        on_submitted()
        run._observation_lost("original execution failure")
        raise ValueError("original execution failure")
    monkeypatch.setattr(run, "_execute_native", fail_run)
    with pytest.raises(ValueError, match="original execution failure"):
        run.run()
    assert run.state == RunState.UNKNOWN
    assert run.record.failure_phase is None
    assert run.record.message == "original execution failure"
    assert str(run.exception) == "original execution failure"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Direct status requires a verifiable process identity")
@pytest.mark.parametrize("backend", (DirectBackend, SupervisedBackend))
@pytest.mark.parametrize("tracked", (False, True))
def test_refresh_observes_native_exit_while_listener_is_stalled(tmp_path, monkeypatch, backend, tracked):
    import time

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    gate = tmp_path / "start"
    entered = Event()
    release = Event()

    def listener(text, kind):
        if "ready" in text:
            entered.set()
            assert release.wait(10), "Output listener was not released"

    client = execution_configuration(backend)
    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else None
    run = configured_run(client, 
        ExecutionSpec(
            (sys.executable, "-c",
                       "from pathlib import Path; import time, sys\n"
                       "while not Path('start').exists(): time.sleep(.01)\n"
                       "print('ready', flush=True); sys.exit(7)"),
            file_plan=FilePlan(directory=tmp_path, output_file="stdout"),
        ),
        tracked=manager if tracked else False, detached=False, output_listener=listener,
    )
    from concurrent.futures import ThreadPoolExecutor
    accepted = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run.run, on_submitted=lambda _: accepted.set())
        try:
            assert accepted.wait(5)
            assert run.refresh() == RunState.RUNNING
            gate.touch()
            assert entered.wait(5)
            deadline = time.monotonic() + 5
            while not run.refresh().is_terminal:
                assert time.monotonic() < deadline, "Native process exit was not observable"
                time.sleep(.01)
            assert run.state.is_terminal
            assert run.file_state in (RunFileState.WAITING, RunFileState.DISCOVERING)
            assert run.record.is_active
            if tracked:
                assert run.record.state.is_terminal
        finally:
            gate.touch()
            release.set()
        outcome = future.result(timeout=5)
    assert outcome.return_code == 7
    assert run.state == RunState.FAILED
    assert run.refresh() == RunState.FAILED


def test_live_job_facts_are_not_masked_by_previous_run_refresh(tmp_path, monkeypatch):
    from kkrunner.execution import ExecutionStatus

    from kkrunner.backends import DirectBackend

    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=tmp_path)), tracked=False,
    )
    job = run
    run._record_native(ExecutionStatus(RunState.UNKNOWN, message="old connection error"),
                      backend_id="native")

    def unknown(execution):
        return (ExecutionStatus(RunState.UNKNOWN, message="old connection error"),)

    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", unknown)
    assert run.refresh() == RunState.UNKNOWN
    assert run.record.message == "old connection error"
    run._record_native(ExecutionStatus(RunState.FAILED, return_code=7, failure_phase="execution",
                                message="process exited with 7"))
    assert run.state == RunState.FAILED
    assert run.record.return_code == 7
    assert run.record.failure_phase == FailurePhase.EXECUTION
    assert run.record.message == "process exited with 7"
    run.close()
