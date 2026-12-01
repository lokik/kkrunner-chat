from datetime import datetime
import pytest

from kkrunner.remote.handles import decode_handle
from kkrunner.backends.implementations.supervised import mailbox as remote_mailbox
from kkrunner.backends.implementations.slurm import backend as scheduler_operations


def test_slurm_accounting_delay_keeps_recovery_retryable(monkeypatch):
    slurm = scheduler_operations.scheduler
    accounting = []
    since = "2026-10-13T08:00:00+02:00"
    starttime = datetime.fromisoformat(since).astimezone().strftime("%Y-%m-%dT%H:%M:%S")
    marker = slurm.submission_marker("client-run")

    def output(argv):
        if argv[0] == "squeue":
            return ""
        assert argv[0] == "sacct"
        assert f"--starttime={starttime}" in argv
        return "\n".join(f"{native_id}|{slurm.submission_marker('client-run')}" for native_id in accounting)

    monkeypatch.setattr(slurm, "_scheduler_output", output)

    request = {}
    assert scheduler_operations.SlurmBackend.recover(
        "client-run", request, submitted_at=since,
    ) is None

    accounting.append("42")
    result = scheduler_operations.SlurmBackend.recover(
        "client-run", request, submitted_at=since,
    )
    assert set(result) == {"remote_id"}
    assert decode_handle(result["remote_id"]) == {
        "kind": "slurm", "cluster": None, "native_id": "42", "name": marker,
    }


def test_ticket_validation_is_independent_from_receipt_layout():
    with pytest.raises(ValueError, match="Invalid persistent run id"):
        remote_mailbox.publish_submission("../invalid", "job")


@pytest.mark.parametrize("identity", ["", None, True, {"remote_id": "job"}])
def test_submission_ticket_accepts_only_identity(tmp_path, monkeypatch, identity):
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="Invalid submission identity"):
        remote_mailbox.publish_submission("run-key", identity)
    assert remote_mailbox.recover_submission("run-key") is None


def test_recovery_rejects_unknown_backend_options_before_scheduler_query(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid configuration must not query the scheduler")

    monkeypatch.setattr(scheduler_operations.scheduler, "recover", unexpected)
    with pytest.raises(ValueError):
        scheduler_operations.SlurmBackend.recover("run-key", {"unknown": "option"})
