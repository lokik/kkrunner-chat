"""Native submission confirmation follows the certainty of the reply."""

from kkrunner.targets import Target as TransportTarget

import pytest

from kkrunner.backends import configured_backend
from kkrunner.backends.contracts import ObservationUnavailable, SubmissionNotStarted, decode_job_status
from tests._helpers import native_call_run


@pytest.mark.parametrize("accepted", [False, True])
def test_warning_promoted_to_exception_preserves_submission_certainty(accepted):
    import warnings
    from kkrunner.backends.contracts import confirm_submission
    from kkrunner.execution import MpiNotFoundWarning

    facts = ({"state": "running", "remote_id": "accepted"} if accepted
             else {"state": "failed", "failure_phase": "launch", "error": "cannot launch"})
    facts["mpi_warning"] = "without MPI"
    with warnings.catch_warnings():
        warnings.simplefilter("error", MpiNotFoundWarning)
        with pytest.raises(ObservationUnavailable if accepted else SubmissionNotStarted) as error:
            confirm_submission(facts)
    if accepted:
        assert error.value.backend_id == "accepted"
        assert isinstance(error.value.__cause__, MpiNotFoundWarning)
    else:
        assert str(error.value) == "cannot launch"


@pytest.mark.parametrize("facts, certainty", [
    ({"state": "running", "remote_id": "accepted"}, "accepted"),
    *[({"state": "failed", "remote_id": "accepted", "failure_phase": phase}, "accepted")
      for phase in ("execution", "launch", "submission")],
    ({"state": "failed", "failure_phase": "submission", "error": "rejected"}, "rejected"),
    *[({"state": "failed", "failure_phase": phase}, "rejected") for phase in ("submission", "launch")],
    *[({"state": "failed", "failure_phase": phase}, "unknown") for phase in ("execution", "output")],
    ({"state": "failed"}, "unknown"), ({"state": "unknown"}, "unknown"),
    *[({"state": "failed", "failure_phase": "launch", "remote_id": invalid}, "unknown")
      for invalid in (True, 42, "", [])],
    ([], "unknown"), ("invalid", "unknown"),
    ({"remote_id": "accepted"}, "invalid_status"),
])
def test_submission_confirmation_preserves_identity_and_certainty(facts, certainty):
    from kkrunner.backends.contracts import confirm_submission

    if certainty == "accepted":
        identity, status = confirm_submission(facts)
        assert identity == "accepted" and status == decode_job_status(facts)
    elif certainty == "rejected":
        with pytest.raises(SubmissionNotStarted) as exc:
            confirm_submission(facts)
        assert exc.value.status == decode_job_status(facts)
        assert str(exc.value) == facts.get("error", "Backend rejected submission")
    else:
        with pytest.raises(ObservationUnavailable) as exc:
            confirm_submission(facts)
        assert exc.value.backend_id == ("accepted" if certainty == "invalid_status" else None)
        if certainty == "invalid_status":
            assert isinstance(exc.value.__cause__, ValueError)


