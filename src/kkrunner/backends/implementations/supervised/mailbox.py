"""Durable submission and outcome receipts."""

import hashlib
import json
import os
import re
from pathlib import Path

from kkrunner.execution import FailurePhase, RunState
from kkrunner.support.durability import durable_mkdir, durable_unlink, durable_write_json

_RECEIPT = re.compile(r"[0-9a-f]{32}\Z")


def _state_root():
    """Common state directory for short-lived submissions and outcomes."""
    root = os.environ.get("KKRunner_REMOTE_STATE_DIR")
    if root:
        return Path(root).expanduser()
    return Path(os.environ.get("XDG_STATE_HOME", "~/.local/state")).expanduser() / "kkrunner"


def _path(receipt_id):
    if not isinstance(receipt_id, str) or not _RECEIPT.fullmatch(receipt_id):
        raise ValueError("Invalid remote receipt ID")
    return _state_root() / "remote-outcomes" / (receipt_id + ".json")


def _submission_ticket(run_id):
    """A stable, filename-safe ticket for any valid client Run identity.

    RunRecord permits more than UUID-hex IDs. Hashing the whole identity keeps
    the receipt namespace independent of path separators and user-facing IDs.
    """
    if (
        not isinstance(run_id, str) or not run_id or run_id in (".", "..")
        or any(char in run_id for char in ("/", "\\", "\x00"))
    ):
        raise ValueError("Invalid persistent run id")
    name = hashlib.sha256(run_id.encode("utf8")).hexdigest()
    return _state_root() / "remote-submissions" / (name + ".json")


def publish_submission(run_id, remote_id):
    """Temporary identity handoff, never a target-side run lifecycle record."""
    path = _submission_ticket(run_id)
    if not isinstance(remote_id, str) or not remote_id:
        raise ValueError("Invalid submission identity")
    durable_mkdir(path.parent, parents=True, exist_ok=True, mode=0o700)
    durable_write_json(path, {"remote_id": remote_id}, mode=0o600)


def recover_submission(run_id):
    try:
        return json.loads(_submission_ticket(run_id).read_text())
    except FileNotFoundError:
        return None


def acknowledge_submission(run_id):
    return durable_unlink(_submission_ticket(run_id), missing_ok=True)


def _validate_outcome(result):
    required = {"state", "return_code", "failure_phase", "error"}
    if not isinstance(result, dict) or not required <= result.keys() <= required | {"file_error"}:
        raise ValueError("Unexpected terminal receipt fields")
    if not RunState(result["state"]).is_terminal:
        raise ValueError("Receipt is not terminal")
    if result["failure_phase"] is not None:
        FailurePhase(result["failure_phase"])
    if result["return_code"] is not None and type(result["return_code"]) is not int:
        raise ValueError("Invalid terminal receipt return code")
    if result["error"] is not None and not isinstance(result["error"], str):
        raise ValueError("Invalid terminal receipt error")
    if "file_error" in result and not isinstance(result["file_error"], str):
        raise ValueError("Invalid terminal receipt file error")


def publish_outcome(receipt_id, outcome):
    """Publish an encoded terminal reply once, without rebuilding its facts."""
    _validate_outcome(outcome)
    path = _path(receipt_id)
    durable_mkdir(path.parent, parents=True, exist_ok=True, mode=0o700)
    return durable_write_json(
        path, outcome, separators=(",", ":"), mode=0o600, overwrite=False,
    )


def read_outcome(receipt_id):
    """Read non-destructively so interrupted clients can retry."""
    try:
        result = json.loads(_path(receipt_id).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    try:
        _validate_outcome(result)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid terminal receipt") from exc
    return result


def acknowledge_outcome(receipt_id, *, active_path):
    """Retire the status files after the client has committed its own state."""
    path = _path(receipt_id)
    try:
        path.stat()
    except FileNotFoundError:
        return False
    # Retire the transient state first. Otherwise a racing STATUS could
    # report it after the terminal receipt has been acknowledged.
    active_path.unlink(missing_ok=True)
    return durable_unlink(path, missing_ok=True)
