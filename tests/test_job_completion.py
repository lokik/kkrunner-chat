"""Completion behavior on caller-owned execution handles."""

from concurrent.futures import ThreadPoolExecutor
import sys
from threading import Event

import pytest

from kkrunner import ExecutionSpec, RunState
from kkrunner.backends.contracts import SubmissionNotStarted
from kkrunner.client import ExecutionClient


def test_run_wait_repeats_submission_failure(tmp_path, monkeypatch):
    run = ExecutionClient().create_run(
        ExecutionSpec(["program"], directory=tmp_path),
    )
    failure = SubmissionNotStarted("submission rejected")

    async def reject(*args, **kwargs):
        raise failure

    monkeypatch.setattr(run._binding, "submit", reject)
    try:
        with pytest.raises(SubmissionNotStarted) as original:
            run.run()
        with pytest.raises(SubmissionNotStarted) as repeated:
            run.wait()
        assert repeated.value is original.value
        assert run.exception is original.value
        assert run.state == RunState.FAILED
    finally:
        run.close()


def test_result_is_not_published_before_completion_callback_finishes(tmp_path, caplog):
    entered, release = Event(), Event()
    failure = ValueError("callback failed")

    def callback(result):
        entered.set()
        assert release.wait(5)
        raise failure

    spec = ExecutionSpec([sys.executable, "-c", "pass"], directory=tmp_path)
    run = ExecutionClient().create_run(spec, callback=callback)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(run.run)
            try:
                assert entered.wait(5)
                with pytest.raises(RuntimeError, match="active caller"):
                    run.wait()
            finally:
                release.set()
            outcome = first.result(timeout=5)
        assert outcome.return_code == 0
        assert run.wait() is outcome
        assert run.exception is None
        assert "Completion observer failed" in caplog.text
    finally:
        run.close()


def test_close_after_settlement_does_not_repeat_cleanup(tmp_path, monkeypatch):
    run = ExecutionClient().create_run(
        ExecutionSpec([sys.executable, "-c", "pass"], directory=tmp_path),
    )
    from kkrunner.client.file_session import FileSession

    outcome = run.run()
    assert run._file_session is None

    def unexpected(*args):
        pytest.fail("A settled Run has already released its file session")

    monkeypatch.setattr(FileSession, "close", unexpected)
    run.close()
    run.close()
    assert run.wait() is outcome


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
    spec = ExecutionSpec((sys.executable, "-c", "pass"), directory=tmp_path, output_file="out")
    run = ExecutionClient(DirectBackend).create_run(spec)
    assert sessions == []
    assert run._file_session is None
    assert run.files.stdout.local_path == str(tmp_path / "out")
    result = getattr(run, operation)()
    if operation == "cancel":
        result.result(timeout=5)
        assert run.state is RunState.CANCELLED
        assert run.files.stdout.availability_state == "skipped"
    assert run._file_session is None
    assert run._staging_context is None
    assert len(sessions) == 2 * int(operation == "run")
    assert all(session() is None for session in sessions)
    assert run.spec is spec
