from uuid import uuid4

import pytest

from kkrunner.runs import FailurePhase
from kkrunner import RunState
from kkrunner.backends.support.messages import status_reply
from kkrunner.backends.implementations.supervised import mailbox as remote_mailbox


@pytest.fixture(autouse=True)
def isolated_mailbox(tmp_path, monkeypatch):
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path))


def test_terminal_outcome_survives_reads_until_ack(tmp_path):
    key = uuid4().hex
    assert remote_mailbox.read_outcome(key) is None
    assert remote_mailbox.publish_outcome(key, status_reply(RunState.FAILED, 7, failure_phase=FailurePhase.EXECUTION))
    expected = {"state": "failed", "return_code": 7, "failure_phase": "execution", "error": None}
    assert remote_mailbox.read_outcome(key) == expected
    assert remote_mailbox.read_outcome(key) == expected
    assert remote_mailbox.acknowledge_outcome(key, active_path=tmp_path / "active")
    assert not remote_mailbox.acknowledge_outcome(key, active_path=tmp_path / "active")
    assert remote_mailbox.read_outcome(key) is None


def test_terminal_receipt_preserves_encoded_facts():
    key = uuid4().hex
    facts = status_reply(RunState.FAILED, 7, failure_phase=FailurePhase.EXECUTION,
                         error="process failed", file_error="output sync failed")
    assert remote_mailbox.publish_outcome(key, facts)
    assert remote_mailbox.read_outcome(key) == facts


@pytest.mark.parametrize("changes", [
    {"state": "running"},
    {"failure_phase": "invalid"},
    {"output_pending": True},
    {"output_drained": True},
    {"return_code": ...},
    {"return_code": True},
    {"error": 1},
    {"file_error": None},
])
def test_terminal_receipt_rejects_noncanonical_facts(changes):
    import json

    key = uuid4().hex
    facts = status_reply(RunState.FINISHED, 0)
    assert remote_mailbox.publish_outcome(key, facts)
    for name, value in changes.items():
        if value is ...:
            facts.pop(name)
        else:
            facts[name] = value
    with pytest.raises(ValueError):
        remote_mailbox.publish_outcome(uuid4().hex, facts)
    remote_mailbox._path(key).write_text(json.dumps(facts))
    with pytest.raises(ValueError, match="Invalid terminal receipt"):
        remote_mailbox.read_outcome(key)


def test_first_writer_wins_even_when_cancel_races_with_completion():
    key = uuid4().hex
    assert remote_mailbox.publish_outcome(key, status_reply(RunState.FINISHED, 0))
    assert not remote_mailbox.publish_outcome(key, status_reply(RunState.CANCELLED))
    assert remote_mailbox.read_outcome(key)["state"] == "finished"


def test_rejects_invalid_id_and_nonterminal_state(tmp_path):
    with pytest.raises(ValueError, match="receipt ID"):
        remote_mailbox.read_outcome("../outside")
    with pytest.raises(ValueError, match="terminal"):
        remote_mailbox.publish_outcome(uuid4().hex, status_reply(RunState.RUNNING))
    assert list(tmp_path.rglob("*.json")) == []


@pytest.mark.parametrize("override", (True, False), ids=("explicit", "xdg"))
def test_receipt_state_root_respects_override_and_xdg(tmp_path, monkeypatch, override):
    key = uuid4().hex
    if override:
        monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "explicit"))
        root = tmp_path / "explicit"
    else:
        monkeypatch.delenv("KKRunner_REMOTE_STATE_DIR", raising=False)
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
        root = tmp_path / "xdg" / "kkrunner"
    assert remote_mailbox._path(key) == root / "remote-outcomes" / f"{key}.json"

def test_acknowledgement_retires_transient_state_only_if_receipt_exists(tmp_path, monkeypatch):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.remote.handles import encode_handle

    key = uuid4().hex
    socket_path = tmp_path / "socket"
    active = tmp_path / "active"
    active.write_text("pending")
    handle = encode_handle({
        "kind": "kkrunner",
        "identity": {"pid": 123, "start_time": 456, "time_basis": "linux-ticks", "boot_id": "12345678-1234-4234-8234-123456789abc"},
        "receipt_id": key,
        "socket_path": str(socket_path),
    })
    assert not SupervisedBackend.acknowledge(handle)
    assert active.read_text() == "pending"
    assert remote_mailbox.publish_outcome(key, status_reply(RunState.FINISHED, 0))
    # The client is acknowledging a result it has already committed.
    # Acknowledgement must not depend on reading that result again.
    monkeypatch.setattr(remote_mailbox, "read_outcome",
                        lambda *_: pytest.fail("acknowledgement must not read the outcome"))
    unlink = remote_mailbox.durable_unlink

    def retire_receipt(path, **kwargs):
        assert not active.exists()
        return unlink(path, **kwargs)

    monkeypatch.setattr(remote_mailbox, "durable_unlink", retire_receipt)
    assert SupervisedBackend.acknowledge(handle)
    assert not remote_mailbox._path(key).exists()
    assert not SupervisedBackend.acknowledge(handle)
