"""Independent self-review probes; assertions express the intended contract."""

from tests._helpers import execution_configuration, configured_run


import pytest


from kkrunner import ExecutionSpec, RunState, RunStore
from kkrunner.backends import DirectBackend, SupervisedBackend
from kkrunner.files import FileMapping
from kkrunner import Run
from kkrunner.runs.manager import RunManager


def manager_at(tmp_path):
    return RunManager(RunStore(tmp_path / "runs"))


def test_fast_execution_does_not_postprocess_until_explicit_wait(tmp_path):
    import sys

    manager = manager_at(tmp_path)
    processed = []
    run = configured_run(execution_configuration(SupervisedBackend), 
        ExecutionSpec.from_declarations([sys.executable, "-c", "pass"],directory=tmp_path),
        tracked=manager, process_result=lambda outcome: processed.append(outcome) or 42,
    )
    run.submit()
    assert run.backend_id is not None
    assert processed == []
    from kkrunner import RunFileState
    assert manager.store.get(run.id).file_state not in (RunFileState.POSTPROCESSING, RunFileState.POSTPROCESSED)
    assert run.wait() == 42
    # The handle owns the application result; wait is a single-consumer operation.
    assert run.result == 42
    assert len(processed) == 1
    completed = manager.store.get(run.id)
    assert completed.state == RunState.FINISHED
    assert completed.file_state is RunFileState.POSTPROCESSED


def test_cancel_and_failed_submit_do_not_deadlock(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from .test_cancellation import _controlled_job, _queued_cancel
    from tests._helpers import drive_native
    from kkrunner.backends.contracts import SubmissionNotStarted

    job, execution, request = _controlled_job(fail_submit=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        submission = pool.submit(drive_native, job, request=request, submit_only=True)
        try:
            assert execution.entered.wait(5)
            cancellation = _queued_cancel(pool, job, monkeypatch)
        finally:
            execution.release.set()
        with pytest.raises(SubmissionNotStarted, match="submission rejected"):
            submission.result(timeout=5)
        # The backend proved that there is no native job to cancel.
        assert cancellation.result(timeout=5) is None
    assert job.state == RunState.FAILED
    assert execution.cancel_calls == 0


def test_remote_preflight_streams_close_on_submit_failure(tmp_path, monkeypatch):
    from .test_transport import _LoopbackSshTransport

    local = tmp_path / "local"
    local.mkdir()
    output = (local / "stdout").open("wb")
    spec = ExecutionSpec.from_declarations(
        ["unused"],
        directory=local,
        output_file=output,
        mapping=FileMapping(local_root=local, remote_root=tmp_path / "remote"),
    )
    run = configured_run(execution_configuration(DirectBackend, target=_LoopbackSshTransport()), spec, tracked=False)

    def rejected(self, record, request, **options):
        raise RuntimeError("lost submit response")

    monkeypatch.setattr(Run, "_submit_native", rejected)
    with pytest.raises(RuntimeError, match="lost submit response"):
        run.run()
    assert output.closed


