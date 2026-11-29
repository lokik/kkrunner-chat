"""Durable submission and outcome receipts."""

import hashlib
import json
import os
import re
from pathlib import Path

from kkrunner.backends.support.messages import status_reply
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


def publish_submission(run_id, reply):
    """Temporary identity handoff, never a target-side run lifecycle record."""
    path = _submission_ticket(run_id)
    durable_mkdir(path.parent, parents=True, exist_ok=True, mode=0o700)
    durable_write_json(path, reply, mode=0o600)


def recover_submission(run_id):
    try:
        return json.loads(_submission_ticket(run_id).read_text())
    except FileNotFoundError:
        return None


def acknowledge_submission(run_id):
    return durable_unlink(_submission_ticket(run_id), missing_ok=True)


def publish_outcome(receipt_id, state, return_code, failure_phase=None, *, error=None, file_error=None):
    """Publish once: cancellation must not overwrite natural completion."""
    state = RunState(state)
    if not state.is_terminal:
        raise ValueError("Backend receipt requires a terminal state")
    path = _path(receipt_id)
    durable_mkdir(path.parent, parents=True, exist_ok=True, mode=0o700)
    return durable_write_json(
        path,
        status_reply(
            state, None if return_code is None else int(return_code),
            failure_phase=None if failure_phase is None else FailurePhase(failure_phase),
            error=error, file_error=file_error,
        ),
        separators=(",", ":"),
        mode=0o600,
        overwrite=False,
    )


def read_outcome(receipt_id):
    """Read non-destructively so interrupted clients can retry."""
    try:
        result = json.loads(_path(receipt_id).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    try:
        state = RunState(result["state"])
        if not state.is_terminal:
            raise ValueError("Receipt is not terminal")
        phase = result.get("failure_phase")
        return status_reply(
            state, result.get("return_code"),
            failure_phase=None if phase is None else FailurePhase(phase),
            error=result.get("error"), file_error=result.get("file_error"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid terminal receipt") from exc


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
