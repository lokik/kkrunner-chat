"""Native submission confirmation must retain the backend-specific certainty rule."""

import asyncio

import pytest

from kkrunner.backends import configured_backend
from kkrunner.backends.contracts import ObservationUnavailable, SubmissionNotStarted, decode_job_status
from kkrunner.client.backend_execution import ExecutionBinding


@pytest.mark.parametrize("backend", ["direct", "kkrunner", "psij", "slurm"])
@pytest.mark.parametrize("facts", [
    {"state": "running", "remote_id": "accepted"},
    {"state": "failed", "remote_id": "accepted", "failure_phase": "execution"},
    {"state": "failed", "failure_phase": "submission", "error": "rejected"},
    {"state": "failed", "failure_phase": "submission"},
    {"state": "failed", "failure_phase": "launch"},
    {"state": "failed", "failure_phase": "execution"},
    {"state": "failed", "failure_phase": "output"},
    {"state": "failed"},
    {"state": "failed", "remote_id": "accepted", "failure_phase": "launch"},
    {"state": "failed", "remote_id": "accepted", "failure_phase": "submission"},
    {"state": "unknown"},
])
def test_submission_confirmation_preserves_identity_and_certainty(backend, facts):
    class Call:
        async def submission(self):
            return facts

    class Target:
        async def open_call(self, *args, **kwargs):
            return Call()

        async def call(self, *args, **kwargs):
            return facts

    async def exercise():
        binding = ExecutionBinding(configured_backend(backend), Target())
        options = dict(stdout_offset=None, stderr_offset=None, stdout_path=None, stderr_path=None)
        if "remote_id" in facts:
            identity, status = await binding.submit({}, lambda *_: None, submit_only=True, follow_options=options, detached=True)
            assert identity == "accepted"
            assert status == decode_job_status(facts)
            assert not hasattr(binding, "backend_id")
            return
        rejected = facts["state"] == "failed" and (
            facts.get("failure_phase") in ("launch", "submission")
        )
        if rejected:
            with pytest.raises(SubmissionNotStarted) as exc:
                await binding.submit({}, lambda *_: None, submit_only=True, follow_options=options, detached=True)
            assert exc.value.status == decode_job_status(facts)
            assert str(exc.value) == facts.get("error", "Backend rejected submission")
        else:
            with pytest.raises(ObservationUnavailable):
                await binding.submit({}, lambda *_: None, submit_only=True, follow_options=options, detached=True)
        assert not hasattr(binding, "backend_id")

    asyncio.run(exercise())
