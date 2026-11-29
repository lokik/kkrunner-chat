"""Completion callback behavior on a caller-owned Job."""

import sys

import pytest

from kkrunner import ExecutionSpec, RunState
from kkrunner.backends.contracts import SubmissionNotStarted
from kkrunner.client import ExecutionClient


@pytest.mark.parametrize("fails", [False, True])
def test_job_callback_receives_native_outcome_once(tmp_path, fails):
    outcomes = []

    def callback(result):
        outcomes.append(result)
        if fails:
            raise ValueError("callback failed")

    part_job, part_files = ExecutionClient().create_run_parts(
        ExecutionSpec([sys.executable, "-c", "pass"], directory=tmp_path),
        callback=callback,
    )
    try:
        part_files.prepare_submission()
        part_job.configure_submission(part_files.prepare_job(), **part_files.observation())
        if fails:
            with pytest.raises(ValueError, match="callback failed"):
                part_job.run()
            with pytest.raises(ValueError, match="callback failed"):
                part_job.wait()
        else:
            assert part_job.run() == part_job.wait()
        assert part_job.state == RunState.FINISHED
        assert outcomes == [part_job.status()]
    finally:
        part_files.close()


def test_job_execution_error_has_priority_over_callback_error(tmp_path):
    outcomes = []

    def callback(result):
        outcomes.append(result)
        raise ValueError("callback failed")

    part_job, part_files = ExecutionClient().create_run_parts(
        ExecutionSpec([str(tmp_path / "missing-executable")], directory=tmp_path),
        callback=callback,
    )
    try:
        part_files.prepare_submission()
        part_job.configure_submission(part_files.prepare_job(), **part_files.observation())
        with pytest.raises(SubmissionNotStarted) as original:
            part_job.run()
        with pytest.raises(SubmissionNotStarted) as repeated:
            part_job.wait()
        assert repeated.value is original.value
        assert len(outcomes) == 1
        assert outcomes[0].state == RunState.FAILED
    finally:
        part_files.close()


@pytest.mark.parametrize("level", ["job", "run"])
def test_result_is_not_published_before_completion_callback_finishes(tmp_path, level):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    entered, release = Event(), Event()
    failure = ValueError("callback failed")

    def callback(result):
        entered.set()
        assert release.wait(5)
        raise failure

    client = ExecutionClient()
    spec = ExecutionSpec([sys.executable, "-c", "pass"], directory=tmp_path)
    if level == "job":
        part_job, part_files = client.create_run_parts(spec, callback=callback)
        part_files.prepare_submission()
        part_job.configure_submission(part_files.prepare_job(), **part_files.observation())
        handle = part_job
        close = part_files.close
    else:
        handle = client.create_run(spec, callback=callback)
        close = handle.close
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(handle.run)
            try:
                assert entered.wait(5)
                with pytest.raises(RuntimeError, match="active caller"):
                    handle.wait()
            finally:
                release.set()
            with pytest.raises(ValueError) as caught:
                first.result(timeout=5)
        assert caught.value is failure
        with pytest.raises(ValueError) as repeated:
            handle.wait()
        assert repeated.value is failure
    finally:
        close()
