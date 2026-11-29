"""Completion behavior on caller-owned execution handles."""

from tests._helpers import create_job_parts, prepare_native_submission

import asyncio
from concurrent.futures import ThreadPoolExecutor
import sys
from threading import Event

import pytest

from kkrunner import ExecutionSpec, RunState
from kkrunner.backends.contracts import SubmissionNotStarted
from kkrunner.client import ExecutionClient


def test_job_wait_repeats_submission_failure(tmp_path):
    job, files = create_job_parts(ExecutionClient(), 
        ExecutionSpec([str(tmp_path / "missing-executable")], directory=tmp_path),
    )
    try:
        request = asyncio.run(files.prepare_submission_async())
        prepare_native_submission(job, request, **files.observation())
        with pytest.raises(SubmissionNotStarted) as original:
            job.run()
        with pytest.raises(SubmissionNotStarted) as repeated:
            job.wait()
        assert repeated.value is original.value
        assert job.state == RunState.FAILED
    finally:
        files.close()


def test_result_is_not_published_before_completion_callback_finishes(tmp_path):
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
            with pytest.raises(ValueError) as caught:
                first.result(timeout=5)
        assert caught.value is failure
        with pytest.raises(ValueError) as repeated:
            run.wait()
        assert repeated.value is failure
    finally:
        run.close()
