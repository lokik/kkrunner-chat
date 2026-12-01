"""Execution status projection and observable client postprocessing."""

from kkrunner import FilePlan
from kkrunner.files import OutputDeclarations
from ._helpers import use_test_native

import sys
from threading import Event

import pytest

from ._helpers import save_snapshot

from kkrunner.files.availability import capture_result_files
from kkrunner import RunFileState
from kkrunner import ExecutionSpec, RunState, RunStore
from kkrunner.backends import DirectBackend, SupervisedBackend
from kkrunner.client import ExecutionClient, SshTarget
from kkrunner.runs import FailurePhase
from kkrunner.execution import ExecutionStatus
from kkrunner.runs.run import Run
from kkrunner.runs.manager import RunManager


class _Executor(ExecutionClient):
    def __init__(self, status, *, remote=False, backend=SupervisedBackend, failure_phase=FailurePhase.EXECUTION):
        super().__init__(
            backend,
            target=SshTarget("cluster") if remote else None,
        )
        self.status_value = status
        self.failure_phase = failure_phase

    def acknowledge(self, record):
        # This suite verifies state projection, not remote receipt transport.
        return None

    def acknowledge_submission(self, execution):
        return None

    def status(self, *runs):
        return tuple(
            ExecutionStatus(
                state=self.status_value,
                return_code=(0 if self.status_value == RunState.FINISHED else
                             1 if self.status_value in (RunState.FAILED, RunState.CANCELLED) else None),
                failure_phase=self.failure_phase if self.status_value == RunState.FAILED else None,
            )
            for run in runs
        )


def _record(tmp_path, monkeypatch, executor, state=RunState.RUNNING):
    manager = RunManager(RunStore(tmp_path / "runs"))
    use_test_native(monkeypatch, executor)
    record = manager.store.save(manager.new_record(
        directory=str(tmp_path),
        target=executor.target,
        backend=executor.backend,
        remote_directory="/remote/job" if not executor.target.is_local else None,
        metadata={"test": {"task": "DOS"}},
        processing_required=True,
    ))
    record = save_snapshot(
        record, state=state, execution=record.execution.submitted("job-1"),
    )
    return manager, record


def test_refresh_maps_raw_success_to_postprocessing(tmp_path, monkeypatch):
    executor = _Executor(RunState.FINISHED)
    manager, record = _record(tmp_path, monkeypatch, executor)
    (refreshed,) = manager.refresh((record,))
    assert refreshed.state == RunState.FINISHED
    assert refreshed.file_state == RunFileState.READY
    assert refreshed.return_code == 0
    assert refreshed in manager.store.runs(active=True)


def test_refresh_keeps_raw_execution_failure_terminal(tmp_path, monkeypatch):
    executor = _Executor(RunState.FAILED)
    manager, record = _record(tmp_path, monkeypatch, executor)
    (refreshed,) = manager.refresh((record,))
    assert refreshed.state == RunState.FAILED
    assert refreshed.failure_phase == FailurePhase.EXECUTION
    assert refreshed.return_code == 1
    assert refreshed.file_state == RunFileState.READY
    assert refreshed in manager.store.runs(active=True)


def test_postprocessing_is_observable_until_processor_finishes(tmp_path):
    entered = Event()
    release = Event()

    def process(outcome):
        entered.set()
        assert release.wait(5), "Postprocessing was never released"
        return outcome

    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec(
            (sys.executable, "-c", "print('complete')"),
            file_plan=FilePlan(directory=str(tmp_path)),
        ), tracked=False,
        process_result=process,
    )
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run.run)
        try:
            assert entered.wait(5), "Postprocessing did not begin"
            assert run.state == RunState.FINISHED
            assert run.file_state == RunFileState.POSTPROCESSING
        finally:
            release.set()
        assert future.result(timeout=5).return_code == 0
    assert run.state == RunState.FINISHED


def test_failed_wait_keeps_original_error_when_backend_status_is_unavailable(tmp_path, monkeypatch):
    run = ExecutionClient(DirectBackend).create_run(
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
    assert run.failure_phase is None
    assert run.failure_message == "original execution failure"
    assert str(run.exception) == "original execution failure"


def test_manager_refresh_owns_remote_transfer_boundary(tmp_path, monkeypatch):
    executor = _Executor(RunState.FINISHED, remote=True)
    manager, record = _record(tmp_path, monkeypatch, executor)
    (refreshed,) = manager.refresh((record,))
    assert refreshed.state == RunState.FINISHED
    assert refreshed.file_state == RunFileState.DISCOVERING
    assert refreshed.return_code == 0
    assert refreshed in manager.store.runs(active=True)


@pytest.mark.parametrize("phase,expected_state", (
    (FailurePhase.EXECUTION, RunFileState.DISCOVERING),
    (FailurePhase.PREPROCESSING, RunFileState.DONE),
    (FailurePhase.SUBMISSION, RunFileState.DONE),
    (FailurePhase.LAUNCH, RunFileState.DONE),
))
def test_remote_failure_only_downloads_after_execution_started(tmp_path, phase, expected_state, monkeypatch):
    executor = _Executor(RunState.FAILED, remote=True, failure_phase=phase)
    manager, record = _record(tmp_path, monkeypatch, executor)
    (refreshed,) = manager.refresh((record,))
    assert refreshed.state == RunState.FAILED
    assert refreshed.file_state == expected_state
    assert refreshed in manager.store.runs(active=not expected_state.is_terminal)


def test_cancelled_remote_job_keeps_transfer_reservation(tmp_path, monkeypatch):
    executor = _Executor(RunState.CANCELLED, remote=True)
    manager, record = _record(tmp_path, monkeypatch, executor)
    (refreshed,) = manager.refresh((record,))
    assert refreshed.state == RunState.CANCELLED
    assert refreshed.file_state == RunFileState.DISCOVERING
    assert refreshed in manager.store.runs(active=True)


@pytest.mark.parametrize("transfer_error", [None, OSError("remote stream unavailable")])
def test_direct_remote_cancellation_preserves_confirmed_outcome(tmp_path, monkeypatch, transfer_error):
    from kkrunner.client import backend_execution, file_session

    executor = _Executor(RunState.FINISHED, remote=True, backend=DirectBackend)
    manager, record = _record(tmp_path, monkeypatch, executor)
    calls = []

    def cancel(backend, target, backend_id):
        assert (backend, target, backend_id) == (
            record.execution.backend, record.execution.target, record.execution.backend_id,
        )
        return ExecutionStatus(RunState.CANCELLED)
    monkeypatch.setattr(backend_execution, "cancel_native", cancel)

    def collect(target, files, status, **kwargs):
        assert target == record.execution.target
        assert status.state == RunState.CANCELLED
        current = manager.store.get(record.id)
        assert current.state == RunState.CANCELLED
        assert current.file_state == RunFileState.COLLECTING
        calls.append(current.id)
        assert current.files == files
        if transfer_error is not None:
            return files, transfer_error
        from kkrunner.files.availability import snapshot_result_files
        return snapshot_result_files(files.settle_pending_files()), None

    monkeypatch.setattr(file_session, "collect_results", collect)
    cancelled = manager.cancel(record.id)
    assert calls == []
    assert cancelled.state == RunState.CANCELLED
    assert cancelled.file_state == RunFileState.DISCOVERING
    collected = manager.collect_files(cancelled)
    assert collected.state == RunState.CANCELLED
    if transfer_error is not None:
        assert str(transfer_error) in collected.file_message
        assert collected.file_state == RunFileState.FAILED
    else:
        assert collected.file_state == RunFileState.DONE
        assert not collected.is_active
    (refreshed,) = manager.refresh((collected,))
    assert refreshed.state == RunState.CANCELLED
    assert calls == [record.id]


@pytest.mark.parametrize("observe", ["update", "refresh"])
def test_stale_backend_status_does_not_replace_postprocessing(tmp_path, observe, monkeypatch):
    executor = _Executor(RunState.FAILED)
    manager, stale = _record(tmp_path, monkeypatch, executor)
    current = save_snapshot(
        stale,
        state=RunState.FINISHED,
        file_state=RunFileState.POSTPROCESSING,
        return_code=0,
        files=capture_result_files(stale.files),
    )
    if observe == "update":
        result = stale.update_native(ExecutionStatus(RunState.FAILED, return_code=1))
    else:
        (result,) = manager.refresh((stale,))
    assert result == current
    assert manager.store.get(stale.id) == current


@pytest.mark.parametrize("state", [RunState.FAILED, RunState.CANCELLED])
def test_update_reserves_local_diagnostics_until_refresh(tmp_path, state, monkeypatch):
    from kkrunner.files import FileEntry, FileManifest

    executor = _Executor(state)
    manager, record = _record(tmp_path, monkeypatch, executor)
    output = tmp_path / "run.out"
    output.write_text("diagnostic output")
    record = save_snapshot(
        record, files=FileManifest(outputs=OutputDeclarations(stdout=FileEntry(local_path=str(output)))),
    )
    status, = executor.status(record.execution)

    updated = record.update_native(status)
    assert updated.state == state
    assert updated.file_state == RunFileState.DISCOVERING
    assert updated.files.captured_at is None
    assert updated in manager.store.runs(active=True)

    refreshed, = manager.refresh((updated,))
    assert refreshed.state == state
    assert refreshed.files.captured_at is not None
    assert len(refreshed.files.outputs.versions_by_path()) == 1
    expected = RunFileState.DONE if state == RunState.CANCELLED else RunFileState.READY
    assert refreshed.file_state == expected
    assert refreshed in manager.store.runs(active=not expected.is_terminal)


def test_lost_supervisor_cannot_retract_confirmed_native_exit(tmp_path, monkeypatch):
    executor = _Executor(RunState.UNKNOWN)
    manager, record = _record(tmp_path, monkeypatch, executor, state=RunState.FINISHED)
    record = save_snapshot(record, file_state=RunFileState.DISCOVERING)
    (refreshed,) = manager.refresh((record,))
    assert refreshed.state == RunState.FINISHED
    assert refreshed.file_state == RunFileState.READY
    assert refreshed in manager.store.runs(active=True)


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

    client = ExecutionClient(backend)
    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else None
    run = client.create_run(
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
    from kkrunner.client import ExecutionClient
    from kkrunner.backends import DirectBackend

    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=tmp_path)), tracked=False,
    )
    job = run
    run._record_native(ExecutionStatus(RunState.UNKNOWN, message="old connection error"),
                      backend_id="native")

    def unknown(execution):
        return (ExecutionStatus(RunState.UNKNOWN, message="old connection error"),)

    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", unknown)
    assert run.refresh() == RunState.UNKNOWN
    assert run.failure_message == "old connection error"
    run._record_native(ExecutionStatus(RunState.FAILED, return_code=7, failure_phase="execution",
                                message="process exited with 7"))
    assert run.state == RunState.FAILED
    assert run.return_code == 7
    assert run.failure_phase == FailurePhase.EXECUTION
    assert run.failure_message == "process exited with 7"
    run.close()


@pytest.mark.parametrize("tracked", [False, True])
def test_prelaunch_failure_is_not_replaced_by_refresh(tmp_path, tracked):
    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else False

    def preprocess():
        raise ValueError("invalid input")

    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=tmp_path)),
        tracked=manager, preprocess=preprocess,
    )
    with pytest.raises(ValueError, match="invalid input"):
        run.run()
    assert run.refresh() == RunState.NEW
    assert run.file_state == RunFileState.FAILED
    assert run.file_failure_phase == FailurePhase.PREPROCESSING
    assert run.file_message == "invalid input"
    assert run.failure_message is None
