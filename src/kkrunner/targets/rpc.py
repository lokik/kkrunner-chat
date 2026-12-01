"""Build remote Python calls and decode their JSON replies.

JSON encoding is a wire concern; local functions receive native values.
"""

from __future__ import annotations

import json

from kkrunner.backends.contracts import SubmissionNotStarted

# Fixed protocol allowlist; never import a type named by the remote host.
_REMOTE_ERRORS = {kind.__name__: kind for kind in (
    ValueError, TypeError, FileNotFoundError, PermissionError, IsADirectoryError,
    NotADirectoryError, FileExistsError, NotImplementedError, OSError,
)}


class RemoteOperationError(RuntimeError):
    """The target ran the operation and reported an application failure."""

def operation_payload(args, kwargs, **header):
    """Encode remote arguments and any transport-specific request fields."""
    return json.dumps({**header, "args": args, "kwargs": kwargs}, allow_nan=False, separators=(",", ":"))


def operation_result(payload):
    """Decode a target reply independently of SSH process/connection failures."""
    return operation_reply_value(decode_operation_reply(payload))


def decode_operation_reply(payload):
    """Decode and validate the envelope without raising reported application errors."""
    try:
        reply = json.loads(payload)
    except (ValueError, UnicodeError) as exc:
        raise RemoteOperationError("Invalid backend operation reply") from exc
    if not isinstance(reply, dict) or reply.get("version") != 1:
        raise RemoteOperationError("Invalid backend operation reply")
    if "error" not in reply:
        if "result" not in reply:
            raise RemoteOperationError("Backend operation reply has no result")
    else:
        error = reply["error"]
        if (
            "result" in reply or not isinstance(error, dict)
            or not isinstance(error.get("type"), str) or not isinstance(error.get("message"), str)
        ):
            raise RemoteOperationError("Invalid backend operation error")
    return reply


def operation_reply_value(reply):
    """Interpret a validated reply, raising only the reported application error."""
    if "error" not in reply:
        return reply["result"]
    error = reply["error"]
    message = error["message"]
    if error.get("submission_started") is False:
        raise SubmissionNotStarted(message)
    kind = _REMOTE_ERRORS.get(error["type"])
    if kind is not None:
        if issubclass(kind, OSError):
            raise kind(error.get("errno"), message)
        raise kind(message)
    raise RemoteOperationError(f"{error['type']}: {message}")
