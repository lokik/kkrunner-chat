import hashlib
from uuid import uuid4

import pytest

from kkrunner.runs import FailurePhase
from kkrunner import RunState
from kkrunner.backends import SupervisedBackend
from kkrunner.backends.support.messages import status_reply
from kkrunner.remote.handles import encode_handle
from kkrunner.support.process_identity import ProcessIdentity
from kkrunner.backends.implementations.supervised import mailbox as remote_mailbox


@pytest.fixture(autouse=True)
def isolated_mailbox(tmp_path, monkeypatch):
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path))


def _handle(tmp_path, key):
    return encode_handle("kkrunner", {
        "identity": ProcessIdentity(123, 456, "epoch").to_dict(),
        "receipt_id": key,
        "socket_path": str(tmp_path / "socket"),
    })


def test_state_becomes_terminal_receipt_in_the_same_file(tmp_path, monkeypatch):
    key = uuid4().hex
    handle = _handle(tmp_path, key)
    monkeypatch.setattr(ProcessIdentity, "is_running", lambda self: True)
    assert remote_mailbox.read_state(key) is None
    running = status_reply(RunState.RUNNING)
    remote_mailbox.publish_state(key, running)
    path = remote_mailbox._path(key)
    assert list(tmp_path.rglob("*.json")) == [path]
    assert remote_mailbox.read_state(key) == running
    assert not SupervisedBackend.acknowledge(handle)
    pending = status_reply(RunState.FAILED, 7, failure_phase=FailurePhase.EXECUTION, output_pending=True)
    remote_mailbox.publish_state(key, pending)
    assert remote_mailbox.read_state(key) == pending
    assert not SupervisedBackend.acknowledge(handle)
    expected = status_reply(RunState.FAILED, 7, failure_phase=FailurePhase.EXECUTION, file_error="sync failed")
    remote_mailbox.publish_state(key, expected)
    assert list(tmp_path.rglob("*.json")) == [path]
    assert remote_mailbox.read_state(key) == expected
    assert remote_mailbox.read_state(key) == expected
    assert SupervisedBackend.acknowledge(handle)
    assert not SupervisedBackend.acknowledge(handle)
    assert remote_mailbox.read_state(key) is None


@pytest.mark.parametrize("interrupted", [False, True])
def test_state_publication_syncs_only_required_directories(tmp_path, monkeypatch, interrupted):
    from kkrunner.support import durability

    key = uuid4().hex
    path = remote_mailbox._path(key)
    synced = []
    real_sync = durability.fsync_directory

    def sync(directory):
        synced.append(directory)
        if interrupted and len(synced) == 1:
            raise OSError("directory preparation failed")
        real_sync(directory)

    monkeypatch.setattr(durability, "fsync_directory", sync)
    if interrupted:
        with pytest.raises(OSError, match="directory preparation failed"):
            remote_mailbox.publish_state(key, status_reply(RunState.RUNNING))
        assert path.parent.is_dir()
        assert not path.exists()
        remote_mailbox.publish_state(key, status_reply(RunState.FINISHED, 0))
        assert synced == [path.parent.parent, path.parent.parent, path.parent]
    else:
        remote_mailbox.publish_state(key, status_reply(RunState.RUNNING))
        assert synced == [path.parent.parent, path.parent]
        synced.clear()
        remote_mailbox.publish_state(key, status_reply(RunState.FINISHED, 0, output_pending=True))
        remote_mailbox.publish_state(key, status_reply(RunState.FINISHED, 0))
        assert synced == [path.parent, path.parent]


@pytest.mark.parametrize("changes", [
    {"state": "unknown"},
    {"state": "running", "output_pending": True},
    {"failure_phase": "invalid"},
    {"failure_phase": "download"},
    {"output_pending": False},
    {"output_pending": 1},
    {"output_drained": True},
    {"return_code": ...},
    {"return_code": True},
    {"error": 1},
    {"file_error": None},
])
def test_state_rejects_noncanonical_facts(changes):
    import json

    key = uuid4().hex
    facts = status_reply(RunState.FINISHED, 0)
    remote_mailbox.publish_state(key, facts)
    for name, value in changes.items():
        if value is ...:
            facts.pop(name)
        else:
            facts[name] = value
    with pytest.raises(ValueError):
        remote_mailbox.publish_state(uuid4().hex, facts)
    remote_mailbox._path(key).write_text(json.dumps(facts))
    with pytest.raises(ValueError, match="Invalid supervisor state"):
        remote_mailbox.read_state(key)


def test_rejects_invalid_id_and_unpublishable_state(tmp_path):
    with pytest.raises(ValueError, match="receipt ID"):
        remote_mailbox.read_state("../outside")
    with pytest.raises(ValueError, match="supervisor state"):
        remote_mailbox.publish_state(uuid4().hex, status_reply(RunState.UNKNOWN))
    assert list(tmp_path.rglob("*.json")) == []


@pytest.mark.parametrize("override", (True, False), ids=("explicit", "xdg"))
def test_submission_ticket_and_receipt_share_state_root(tmp_path, monkeypatch, override):
    key, receipt_id = uuid4().hex, uuid4().hex
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    if override:
        root = tmp_path / "explicit"
        monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(root))
    else:
        monkeypatch.delenv("KKRunner_REMOTE_STATE_DIR", raising=False)
        root = tmp_path / "xdg" / "kkrunner"
    ticket = root / "remote-submissions" / (hashlib.sha256(key.encode()).hexdigest() + ".json")
    receipt = root / "remote-outcomes" / f"{receipt_id}.json"
    handle = _handle(tmp_path, receipt_id)
    assert not ticket.exists()
    assert SupervisedBackend.recover(key, {}) is None
    remote_mailbox.publish_submission(key, handle)
    assert ticket.is_file()
    assert SupervisedBackend.recover(key, {}) == {"remote_id": handle}
    facts = status_reply(RunState.FINISHED, 0)
    remote_mailbox.publish_state(receipt_id, facts)
    assert receipt.is_file()
    assert SupervisedBackend.acknowledge_submission(key) is True
    assert not ticket.exists()
    assert SupervisedBackend.recover(key, {}) is None
    assert SupervisedBackend.acknowledge_submission(key) is False
    assert remote_mailbox.read_state(receipt_id) == facts
    assert SupervisedBackend.acknowledge(handle) is True
    assert not receipt.exists()


def test_status_reads_once_after_liveness_probe(tmp_path, monkeypatch):
    key = uuid4().hex
    handle = _handle(tmp_path, key)
    pending = status_reply(RunState.FINISHED, 0, output_pending=True)
    final = status_reply(RunState.FINISHED, 0)
    remote_mailbox.publish_state(key, pending)
    calls = []
    read = remote_mailbox.read_state

    def exited(self):
        calls.append("probe")
        # Publication may complete during the identity probe.
        remote_mailbox.publish_state(key, final)
        return False

    def observe(receipt):
        calls.append("read")
        return read(receipt)

    monkeypatch.setattr(ProcessIdentity, "is_running", exited)
    monkeypatch.setattr(remote_mailbox, "read_state", observe)
    assert SupervisedBackend.status([handle]) == [final]
    assert calls == ["probe", "read"]


@pytest.mark.parametrize("running", [True, None])
def test_acknowledgement_cannot_delete_active_state(tmp_path, monkeypatch, running):
    key = uuid4().hex
    handle = _handle(tmp_path, key)
    monkeypatch.setattr(ProcessIdentity, "is_running", lambda self: running)
    for facts in (status_reply(RunState.RUNNING), status_reply(RunState.FINISHED, 0, output_pending=True)):
        remote_mailbox.publish_state(key, facts)
        assert not SupervisedBackend.acknowledge(handle)
        assert remote_mailbox.read_state(key) == facts
    remote_mailbox.publish_state(key, status_reply(RunState.FINISHED, 0))
    assert SupervisedBackend.acknowledge(handle)
    assert not SupervisedBackend.acknowledge(handle)


def test_acknowledge_confirmed_exit_after_worker_died_before_publication(tmp_path, monkeypatch):
    key = uuid4().hex
    handle = _handle(tmp_path, key)
    monkeypatch.setattr(ProcessIdentity, "is_running", lambda self: False)
    remote_mailbox.publish_state(key, status_reply(RunState.RUNNING))
    assert not SupervisedBackend.acknowledge(handle)
    assert remote_mailbox.read_state(key)["state"] == "running"

    pending = status_reply(RunState.FINISHED, 0, output_pending=True)
    remote_mailbox.publish_state(key, pending)
    facts, = SupervisedBackend.status([handle])
    assert facts["state"] == "finished"
    assert facts["return_code"] == 0
    assert facts["output_pending"] is False
    assert facts["file_error"]
    assert remote_mailbox.read_state(key) == pending
    assert SupervisedBackend.acknowledge(handle)
    assert remote_mailbox.read_state(key) is None
    assert not SupervisedBackend.acknowledge(handle)


def test_ticket_validation_is_independent_from_receipt_layout():
    with pytest.raises(ValueError, match="Invalid persistent run id"):
        remote_mailbox.publish_submission("../invalid", "job")


@pytest.mark.parametrize("identity", ["", None, True, {"remote_id": "job"}])
def test_submission_ticket_accepts_only_identity(tmp_path, monkeypatch, identity):
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="Invalid submission identity"):
        remote_mailbox.publish_submission("run-key", identity)
    assert remote_mailbox.recover_submission("run-key") is None
