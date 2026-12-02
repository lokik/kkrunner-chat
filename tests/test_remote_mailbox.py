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


@pytest.mark.parametrize("running", [True, None])
def test_state_becomes_terminal_receipt_in_the_same_file(tmp_path, monkeypatch, running):
    submission = uuid4().hex
    key = remote_mailbox.receipt_id_for_submission(submission)
    handle = _handle(tmp_path, key)
    monkeypatch.setattr(ProcessIdentity, "is_running", lambda self: running)
    assert remote_mailbox.read_receipt(key) is None
    running = status_reply(RunState.RUNNING)
    remote_mailbox.publish_state(key, running, handle)
    path = remote_mailbox._path(key)
    assert list(tmp_path.rglob("*.json")) == [path]
    assert remote_mailbox.read_receipt(key)["status"] == running
    assert SupervisedBackend.recover(submission, {}) == {"remote_id": handle}
    assert not SupervisedBackend.acknowledge(handle)
    pending = status_reply(RunState.FAILED, 7, failure_phase=FailurePhase.EXECUTION, output_pending=True)
    remote_mailbox.publish_state(key, pending, handle)
    assert remote_mailbox.read_receipt(key)["status"] == pending
    assert not SupervisedBackend.acknowledge(handle)
    expected = status_reply(RunState.FAILED, 7, failure_phase=FailurePhase.EXECUTION, file_error="sync failed")
    remote_mailbox.publish_state(key, expected, handle)
    assert list(tmp_path.rglob("*.json")) == [path]
    assert remote_mailbox.read_receipt(key)["status"] == expected
    assert SupervisedBackend.status([handle])[0] == expected
    assert SupervisedBackend.recover(submission, {}) == {"remote_id": handle}
    # The receipt is bound to the opaque identity, not merely its filename.
    wrong = _handle(tmp_path / "other", key)
    assert SupervisedBackend.status([wrong])[0]["state"] == "unknown"
    assert not SupervisedBackend.acknowledge(wrong)
    assert SupervisedBackend.acknowledge(handle)
    assert not SupervisedBackend.acknowledge(handle)
    assert remote_mailbox.read_receipt(key) is None
    assert SupervisedBackend.recover(submission, {}) is None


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
            remote_mailbox.publish_state(key, status_reply(RunState.RUNNING), "job")
        assert path.parent.is_dir()
        assert not path.exists()
        remote_mailbox.publish_state(key, status_reply(RunState.FINISHED, 0), "job")
        assert synced == [path.parent.parent, path.parent.parent, path.parent]
    else:
        remote_mailbox.publish_state(key, status_reply(RunState.RUNNING), "job")
        assert synced == [path.parent.parent, path.parent]
        synced.clear()
        remote_mailbox.publish_state(key, status_reply(RunState.FINISHED, 0, output_pending=True), "job")
        remote_mailbox.publish_state(key, status_reply(RunState.FINISHED, 0), "job")
        assert synced == [path.parent, path.parent]


@pytest.mark.parametrize("facts", [None, {"state": "unknown"}, {"state": "new"},
                                   {"state": "finished", "output_pending": None},
                                   {"state": "finished", "return_code": True}])
def test_bad_state_does_not_prevent_identity_recovery(tmp_path, facts):
    import json

    submission = uuid4().hex
    key = remote_mailbox.receipt_id_for_submission(submission)
    handle = _handle(tmp_path, key)
    path = remote_mailbox._path(key)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"remote_id": handle, **({"status": facts} if facts is not None else {})}))
    assert SupervisedBackend.recover(submission, {}) == {"remote_id": handle}
    with pytest.raises(ValueError, match="Invalid supervisor state"):
        SupervisedBackend.status([handle])
    with pytest.raises(ValueError, match="Invalid supervisor state"):
        SupervisedBackend.acknowledge(handle)
    assert path.exists()


def test_rejects_invalid_receipt_id(tmp_path):
    with pytest.raises(ValueError, match="receipt ID"):
        remote_mailbox.read_receipt("../outside")


@pytest.mark.parametrize("override", (True, False), ids=("explicit", "xdg"))
def test_submission_and_outcome_share_one_receipt(tmp_path, monkeypatch, override):
    key = uuid4().hex
    receipt_id = remote_mailbox.receipt_id_for_submission(key)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    if override:
        root = tmp_path / "explicit"
        monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(root))
    else:
        monkeypatch.delenv("KKRunner_REMOTE_STATE_DIR", raising=False)
        root = tmp_path / "xdg" / "kkrunner"
    receipt = root / "remote-outcomes" / f"{receipt_id}.json"
    handle = _handle(tmp_path, receipt_id)
    assert SupervisedBackend.recover(key, {}) is None
    remote_mailbox.publish_state(receipt_id, status_reply(RunState.QUEUED), handle)
    assert list(root.rglob("*.json")) == [receipt]
    assert SupervisedBackend.recover(key, {}) == {"remote_id": handle}
    facts = {"state": "finished", "return_code": 0, "output_pending": False, "file_error": None}
    remote_mailbox.publish_state(receipt_id, facts, handle)
    assert SupervisedBackend.status([handle]) == [facts]
    assert remote_mailbox.read_receipt(receipt_id) == {"remote_id": handle, "status": facts}
    assert SupervisedBackend.recover(key, {}) == {"remote_id": handle}
    assert SupervisedBackend.acknowledge(handle) is True
    assert not receipt.exists()
    assert SupervisedBackend.recover(key, {}) is None


def test_status_reads_once_after_liveness_probe(tmp_path, monkeypatch):
    key = uuid4().hex
    handle = _handle(tmp_path, key)
    pending = status_reply(RunState.FINISHED, 0, output_pending=True)
    final = status_reply(RunState.FINISHED, 0)
    remote_mailbox.publish_state(key, pending, handle)
    calls = []
    read = remote_mailbox.read_receipt

    def exited(self):
        calls.append("probe")
        # Publication may complete during the identity probe.
        remote_mailbox.publish_state(key, final, handle)
        return False

    def observe(receipt):
        calls.append("read")
        return read(receipt)

    monkeypatch.setattr(ProcessIdentity, "is_running", exited)
    monkeypatch.setattr(remote_mailbox, "read_receipt", observe)
    assert SupervisedBackend.status([handle]) == [final]
    assert calls == ["probe", "read"]


def test_acknowledge_confirmed_exit_after_worker_died_before_publication(tmp_path, monkeypatch):
    key = uuid4().hex
    handle = _handle(tmp_path, key)
    monkeypatch.setattr(ProcessIdentity, "is_running", lambda self: False)
    remote_mailbox.publish_state(key, status_reply(RunState.RUNNING), handle)
    assert not SupervisedBackend.acknowledge(handle)
    assert remote_mailbox.read_receipt(key)["status"]["state"] == "running"

    pending = status_reply(RunState.FINISHED, 0, output_pending=True)
    remote_mailbox.publish_state(key, pending, handle)
    facts, = SupervisedBackend.status([handle])
    assert facts["state"] == "finished"
    assert facts["return_code"] == 0
    assert facts["output_pending"] is False
    assert facts["file_error"]
    assert remote_mailbox.read_receipt(key)["status"] == pending
    assert SupervisedBackend.acknowledge(handle)
    assert remote_mailbox.read_receipt(key) is None
    assert not SupervisedBackend.acknowledge(handle)


@pytest.mark.parametrize("identity", ["", None, True, {"remote_id": "job"}])
def test_receipt_requires_identity(tmp_path, identity):
    import json

    key = uuid4().hex
    path = remote_mailbox._path(key)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"remote_id": identity, "status": status_reply(RunState.QUEUED)}))
    with pytest.raises(ValueError, match="Invalid supervisor state"):
        remote_mailbox.read_receipt(key)


@pytest.mark.parametrize("key", ["../run", r"run\key", "run\x00key"])
def test_submission_key_is_not_a_path(tmp_path, key):
    receipt_id = remote_mailbox.receipt_id_for_submission(key)
    handle = _handle(tmp_path, receipt_id)
    remote_mailbox.publish_state(receipt_id, status_reply(RunState.QUEUED), handle)
    assert SupervisedBackend.recover(key, {}) == {"remote_id": handle}


@pytest.mark.skipif(__import__("os").name != "posix", reason="POSIX supervisor")
@pytest.mark.parametrize("key", ["", 42, "run\x00key"])
def test_invalid_launch_key_does_not_clear_outputs(tmp_path, key):
    from kkrunner.backends.contracts import SubmissionNotStarted

    output = tmp_path / "existing.out"
    output.touch()
    with pytest.raises(SubmissionNotStarted, match="Invalid submission key"):
        SupervisedBackend.submit(dict(directory=str(tmp_path), argv=["true"], detached=True,
                                      submission_key=key, output_declarations=[[str(output), "file"]]))
    assert output.exists()
