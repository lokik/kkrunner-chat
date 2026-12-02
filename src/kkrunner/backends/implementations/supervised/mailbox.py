"""One durable supervisor receipt, from acceptance through final outcome."""

import hashlib
import json
import os
import re
from pathlib import Path

from kkrunner.backends.contracts import decode_job_status
from kkrunner.execution import RunState
from kkrunner.support.durability import durable_unlink, durable_write_json

_RECEIPT = re.compile(r"[0-9a-f]{32}\Z")


def _state_root():
    """Directory containing supervisor receipts."""
    root = os.environ.get("KKRunner_REMOTE_STATE_DIR")
    if root:
        return Path(root).expanduser()
    return Path(os.environ.get("XDG_STATE_HOME", "~/.local/state")).expanduser() / "kkrunner"


def valid_receipt_id(receipt_id):
    return isinstance(receipt_id, str) and _RECEIPT.fullmatch(receipt_id) is not None


def _path(receipt_id):
    if not valid_receipt_id(receipt_id):
        raise ValueError("Invalid remote receipt ID")
    return _state_root() / "remote-outcomes" / (receipt_id + ".json")


def receipt_id_for_submission(key):
    """Use a stable receipt ID for a unique submission key."""
    if not isinstance(key, str) or not key or "\x00" in key:
        raise ValueError("Invalid submission key")
    return hashlib.sha256(key.encode("utf8")).hexdigest()[:32]


def _validate_state(result):
    required = {"state", "return_code", "failure_phase", "error"}
    if not isinstance(result, dict) or not required <= result.keys() <= required | {"output_pending", "file_error"}:
        raise ValueError("Invalid supervisor state fields")
    try:
        status = decode_job_status(result)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid supervisor state") from exc
    if status.state not in (RunState.QUEUED, RunState.RUNNING) and not status.state.is_terminal:
        raise ValueError("Invalid supervisor state")
    if (("output_pending" in result and not status.output_pending)
            or ("file_error" in result and status.file_error is None)):
        raise ValueError("Invalid supervisor state fields")


def publish_state(receipt_id, facts, remote_id):
    """Persist the worker's own native facts without decoding them again."""
    durable_write_json(_path(receipt_id), {"remote_id": remote_id, "status": facts},
                       separators=(",", ":"))


def read_receipt(receipt_id):
    try:
        receipt = json.loads(_path(receipt_id).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if (not isinstance(receipt, dict) or receipt.keys() != {"remote_id", "status"}
            or not isinstance(receipt["remote_id"], str) or not receipt["remote_id"]):
        raise ValueError("Invalid supervisor state receipt")
    _validate_state(receipt["status"])
    return receipt


def remove_state(receipt_id):
    """Remove a snapshot once the backend has confirmed it can no longer change."""
    return durable_unlink(_path(receipt_id), missing_ok=True)
