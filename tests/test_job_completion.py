"""Completion behavior on caller-owned execution handles."""

from tests._helpers import execution_configuration, configured_run

import kkrunner.client.file_session as file_session_module
from kkrunner import FilePlan
from concurrent.futures import ThreadPoolExecutor
import sys
from threading import Event

import pytest

from kkrunner import ExecutionSpec, RunState
from kkrunner.backends.contracts import SubmissionNotStarted

def test_run_retains_submission_failure(tmp_path, monkeypatch):
    run = configured_run(execution_configuration(), 
        ExecutionSpec(["program"], file_plan=FilePlan(directory=tmp_path)),
    )
    failure = SubmissionNotStarted("submission rejected")

    def reject(*args, **kwargs):
        raise failure

    monkeypatch.setattr(run, "_submit_native", reject)
    try:
        with pytest.raises(SubmissionNotStarted) as original:
            run.run()
        assert run.exception is original.value
        assert run.state == RunState.FAILED
    finally:
        run.close()


def test_main_operation_waits_for_completion_callback(tmp_path, caplog):
    entered, release = Event(), Event()
    failure = ValueError("callback failed")

    def callback(result):
        entered.set()
        assert release.wait(5)
        raise failure

    spec = ExecutionSpec([sys.executable, "-c", "pass"], file_plan=FilePlan(directory=tmp_path))
    run = configured_run(execution_configuration(), spec, callback=callback)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(run.run)
            try:
                assert entered.wait(5)
                assert not first.done()
            finally:
                release.set()
            outcome = first.result(timeout=5)
        assert outcome.return_code == 0
        assert run.result is outcome
        assert run.exception is None
        assert "Completion observer failed" in caplog.text
    finally:
        run.close()


def test_close_after_settlement_does_not_repeat_cleanup(tmp_path, monkeypatch):
    run = configured_run(execution_configuration(), 
        ExecutionSpec([sys.executable, "-c", "pass"], file_plan=FilePlan(directory=tmp_path)),
    )
    from kkrunner.runs import run as run_module

    outcome = run.run()
    assert not hasattr(run, "_file_session")

    def unexpected(*args):
        pytest.fail("Closing an inactive Run must not invoke stream cleanup")

    monkeypatch.setattr(run_module, "_close_distinct", unexpected)
    run.close()
    run.close()
    assert run.result is outcome


@pytest.mark.parametrize("operation", ["close", "cancel", "run"])
def test_direct_client_accesses_files_only_for_execution(tmp_path, operation, monkeypatch):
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
    spec = ExecutionSpec(
        (sys.executable, "-c", "pass"),
        file_plan=FilePlan(directory=tmp_path, output_file="out"),
    )
    run = configured_run(execution_configuration(DirectBackend), spec)
    assert operations == []
    assert not hasattr(run, "_file_session")
    assert run.files.outputs.stdout.local_path == str(tmp_path / "out")
    result = getattr(run, operation)()
    if operation == "cancel":
        assert result is None  # No native execution existed to cancel.
        assert run.state is RunState.CANCELLED
        assert run._submission_mapping is not None
        run.close()
    assert not hasattr(run, "_file_session")
    assert run._submission_mapping is None
    assert operations == (["stage", "collect"] if operation == "run" else [])
    assert run.spec is spec
