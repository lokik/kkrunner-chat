import hashlib
import pytest

from kkrunner.backends import SupervisedBackend
from kkrunner.remote.handles import decode_handle
from kkrunner.backends.implementations.supervised import mailbox as remote_mailbox
from kkrunner.backends.implementations.slurm import backend as scheduler_operations


def test_direct_remote_process_without_pending_identity_returns_none(tmp_path, monkeypatch):
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path))
    assert SupervisedBackend.recover("a" * 32, {}) is None


def test_slurm_recovery_uses_backend_native_identity(monkeypatch):
    calls = []

    def recover(run_id, *, submitted_at=None, cluster=None):
        calls.append((run_id, submitted_at))
        return ("42", scheduler_operations.scheduler.submission_marker(run_id)), None

    monkeypatch.setattr(scheduler_operations.scheduler, "recover", recover)
    recovered = scheduler_operations.SlurmBackend.recover(
        "client-run",
        {},
        submitted_at="2026-10-13T08:00:00+02:00",
    )
    assert calls == [("client-run", "2026-10-13T08:00:00+02:00")]
    assert set(recovered) == {"remote_id"}
    handle = decode_handle(recovered["remote_id"])
    assert handle == {"kind": "slurm", "cluster": None, "native_id": "42",
                      "name": scheduler_operations.scheduler.submission_marker("client-run")}


def test_slurm_recovery_returns_none_when_backend_has_no_match(monkeypatch):

    monkeypatch.setattr(scheduler_operations.scheduler, "recover", lambda *args, **kwargs: None)
    assert (
        scheduler_operations.SlurmBackend.recover(
            "client-run", {}
        )
        is None
    )


def test_slurm_accounting_delay_keeps_recovery_retryable(monkeypatch):
    slurm = scheduler_operations.scheduler
    accounting = []

    def output(argv):
        if argv[0] == "squeue":
            return ""
        assert argv[0] == "sacct"
        return "\n".join(f"{native_id}|{slurm.submission_marker('client-run')}" for native_id in accounting)

    monkeypatch.setattr(slurm, "_scheduler_output", output)

    request = {}
    since = "2026-10-13T08:00:00+02:00"
    assert scheduler_operations.SlurmBackend.recover(
        "client-run", request, submitted_at=since,
    ) is None

    accounting.append("42")
    result = scheduler_operations.SlurmBackend.recover(
        "client-run", request, submitted_at=since,
    )
    assert decode_handle(result["remote_id"])["native_id"] == "42"


def test_ticket_and_outcome_share_configured_state_root(tmp_path, monkeypatch):
    key = "f" * 32
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    ticket = tmp_path / "state" / "remote-submissions" / (hashlib.sha256(key.encode()).hexdigest() + ".json")
    receipt = remote_mailbox._path(key)
    assert not ticket.exists()
    assert receipt == tmp_path / "state" / "remote-outcomes" / f"{key}.json"
    remote_mailbox.publish_submission(key, "job-12")
    assert ticket.is_file()
    assert remote_mailbox.recover_submission(key) == {"remote_id": "job-12"}
    assert SupervisedBackend.acknowledge_submission(key) is True
    assert remote_mailbox.recover_submission(key) is None
    assert SupervisedBackend.acknowledge_submission(key) is False


def test_ticket_uses_xdg_state_home_without_override(tmp_path, monkeypatch):
    key = "e" * 32
    monkeypatch.delenv("KKRunner_REMOTE_STATE_DIR", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    remote_mailbox.publish_submission(key, "fake")
    assert (
        (tmp_path / "xdg" / "kkrunner" / "remote-submissions" / (hashlib.sha256(key.encode()).hexdigest() + ".json")).is_file()
    )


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
