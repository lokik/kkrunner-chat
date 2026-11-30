"""Completion behavior on caller-owned execution handles."""

from kkrunner import FilePlan
from concurrent.futures import ThreadPoolExecutor
import sys
from threading import Event

import pytest

from kkrunner import ExecutionSpec, RunState
from kkrunner.backends.contracts import SubmissionNotStarted
from kkrunner.client import ExecutionClient


def test_run_retains_submission_failure(tmp_path, monkeypatch):
    run = ExecutionClient().create_run(
        ExecutionSpec(["program"], file_plan=FilePlan(directory=tmp_path)),
    )
    failure = SubmissionNotStarted("submission rejected")

    async def reject(*args, **kwargs):
        raise failure

    monkeypatch.setattr(run._binding, "submit", reject)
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
    run = ExecutionClient().create_run(spec, callback=callback)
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
    run = ExecutionClient().create_run(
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
def test_direct_client_opens_file_session_only_for_execution(tmp_path, operation, monkeypatch):
    import weakref
    from kkrunner.backends import DirectBackend
    from kkrunner.client.file_session import FileSession

    sessions = []
    initialize = FileSession.__init__

    def capture(session, *args, **kwargs):
        initialize(session, *args, **kwargs)
        sessions.append(weakref.ref(session))

    monkeypatch.setattr(FileSession, "__init__", capture)
    spec = ExecutionSpec(
        (sys.executable, "-c", "pass"),
        file_plan=FilePlan(directory=tmp_path, output_file="out"),
    )
    run = ExecutionClient(DirectBackend).create_run(spec)
    assert sessions == []
    assert not hasattr(run, "_file_session")
    assert run.files.stdout.local_path == str(tmp_path / "out")
    result = getattr(run, operation)()
    if operation == "cancel":
        result.result(timeout=5)
        assert run.state is RunState.CANCELLED
        assert run._submission_mapping is not None
        run.close()
    assert not hasattr(run, "_file_session")
    assert run._submission_mapping is None
    assert len(sessions) == 2 * int(operation == "run")
    assert all(session() is None for session in sessions)
    assert run.spec is spec
