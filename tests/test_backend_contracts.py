"""Backend contract invariants, independent of backend implementation."""

import pytest

from kkrunner.backends.contracts import (
    decode_job_status,
)


@pytest.mark.parametrize("kind", ["direct", "psij", "kkrunner", "slurm"])
def test_status_requires_a_batch_even_for_one_identity(kind):
    from kkrunner.backends import backend_class

    backend = backend_class(kind)
    assert backend.status([]) == []
    for invalid in ("one", [None], [""]):
        with pytest.raises(ValueError, match="list of nonempty native identities"):
            backend.status(invalid)


@pytest.mark.parametrize("reply, error, message", [
    *((reply, ValueError, None) for reply in (
        {}, None, {"remote_id": "job"},
        *({"state": state} for state in ("preprocessing", "collecting", "postprocessing", "submitting", "lost")),
        *({"state": "failed", "failure_phase": phase} for phase in ("preprocessing", "files", "download", "postprocessing")),
        {"state": "running", "output_pending": True},
    )),
    *(({"state": "finished", name: value}, TypeError, name) for name, value in (
        ("return_code", True), ("return_code", "7"), ("error", {}), ("file_error", 0), ("output_pending", 1),
    )),
])
def test_native_status_rejects_invalid_facts(reply, error, message):
    with pytest.raises(error, match=message):
        decode_job_status(reply)
