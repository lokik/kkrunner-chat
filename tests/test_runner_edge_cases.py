"""Early cancellation is a client lifecycle state, not a backend operation."""

from tests._helpers import create_job_parts, drive_native

import pytest

from kkrunner import ExecutionSpec, RunState
from kkrunner.backends import SupervisedBackend
from kkrunner.client import ExecutionClient
from kkrunner.runs.base import SubmissionNotStarted


def test_managed_cancel_before_submit_never_contacts_backend(tmp_path, monkeypatch):
    spec = ExecutionSpec(argv=(), directory=str(tmp_path))
    job = create_job_parts(ExecutionClient(SupervisedBackend), spec)[0]

    def unexpected_cancel(*args, **kwargs):
        pytest.fail("Cancellation of an unsubmitted Job must not reach the backend")

    monkeypatch.setattr(SupervisedBackend, "cancel", staticmethod(unexpected_cancel))
    assert job.cancel().result() is None
    assert job._run.state is RunState.CANCELLED
    assert job._run.record.observed_status().return_code is None
    with pytest.raises(SubmissionNotStarted, match="cancelled before submission"):
        drive_native(job, submit_only=True)
