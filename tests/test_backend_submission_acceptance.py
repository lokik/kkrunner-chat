"""Native submission confirmation follows the certainty of the reply."""


import pytest

from kkrunner.backends.contracts import ObservationUnavailable, SubmissionNotStarted, decode_job_status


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
    ([], "unknown"), ("invalid", "unknown"), (None, "unknown"),
    *((reply | {"remote_id": "accepted"}, (ValueError, None)) for reply in (
        {},
        *({"state": state} for state in ("preprocessing", "collecting", "postprocessing", "submitting", "lost")),
        *({"state": "failed", "failure_phase": phase} for phase in ("preprocessing", "files", "download", "postprocessing")),
        {"state": "running", "output_pending": True},
    )),
    *(({"state": "finished", "remote_id": "accepted", name: value}, (TypeError, name)) for name, value in (
        ("return_code", True), ("return_code", "7"), ("error", {}), ("file_error", 0), ("output_pending", 1),
    )),
    ({"state": "running", "remote_id": "accepted", "mpi_warning": "without MPI"}, "warning"),
    ({"state": "failed", "failure_phase": "launch", "error": "cannot launch", "mpi_warning": "without MPI"}, "rejected"),
])
def test_submission_confirmation_preserves_identity_and_certainty(facts, certainty):
    import warnings
    from kkrunner.backends.contracts import confirm_submission
    from kkrunner.execution import MpiNotFoundWarning

    if facts is None:
        with pytest.raises(ValueError):
            decode_job_status(facts)
    if certainty == "accepted":
        identity, status = confirm_submission(facts)
        assert identity == "accepted" and status == decode_job_status(facts)
    elif certainty == "rejected":
        with warnings.catch_warnings(), pytest.raises(SubmissionNotStarted) as exc:
            warnings.simplefilter("error", MpiNotFoundWarning)
            confirm_submission(facts)
        assert exc.value.status == decode_job_status(facts)
        assert str(exc.value) == facts.get("error", "Backend rejected submission")
    else:
        with warnings.catch_warnings(), pytest.raises(ObservationUnavailable) as exc:
            warnings.simplefilter("error", MpiNotFoundWarning)
            confirm_submission(facts)
        malformed = isinstance(certainty, tuple)
        assert exc.value.backend_id == ("accepted" if malformed or certainty == "warning" else None)
        if malformed:
            error, message = certainty
            assert isinstance(exc.value.__cause__, error)
            if message:
                assert message in str(exc.value.__cause__)
        elif certainty == "warning":
            assert isinstance(exc.value.__cause__, MpiNotFoundWarning)
