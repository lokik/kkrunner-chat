"""Portable backend job handles.

Opaque to generic clients: backend-specific code validates and interprets
their contents. Job handles do not define client Run identity.
"""

import base64
import json
import re


def encode_handle(data):
    payload = json.dumps(data, separators=(",", ":"), sort_keys=True).encode("utf8")
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def decode_handle(value, *, expected_kind=None):
    """Decode a native handle, including its validated supervisor process identity."""
    if not isinstance(value, str):
        raise ValueError("Invalid remote execution id")
    padding = "=" * (-len(value) % 4)
    try:
        payload = base64.b64decode(value + padding, altchars=b"-_", validate=True)
        data = json.loads(payload.decode("utf8"))
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid remote execution id") from exc
    if not isinstance(data, dict):
        raise ValueError("Invalid remote execution id")
    kind = data.get("kind")
    if expected_kind is not None and kind != expected_kind:
        raise ValueError(f"Invalid remote execution id for {expected_kind} backend")
    if kind == "kkrunner":
        from kkrunner.support.process_identity import ProcessIdentity

        try:
            data["identity"] = ProcessIdentity.from_dict(data.get("identity"))
        except ValueError as exc:
            raise ValueError("Invalid remote execution id") from exc
        valid = (
            isinstance(data.get("receipt_id"), str)
            and re.fullmatch(r"[0-9a-f]{32}", data["receipt_id"]) is not None
            and isinstance(data.get("socket_path"), str)
            and bool(data["socket_path"])
        )
    elif kind == "slurm":
        valid = (
            isinstance(data.get("native_id"), str)
            and re.fullmatch(r"[1-9][0-9]*", data["native_id"]) is not None
            and isinstance(data.get("name"), str)
            and re.fullmatch(r"kkrunner:[0-9a-f]{32}", data["name"]) is not None
            and (data.get("cluster") is None or (
                isinstance(data["cluster"], str)
                and re.fullmatch(r"[A-Za-z0-9_.-]+", data["cluster"]) is not None
            ))
        )
    elif kind == "psij":
        valid = (
            isinstance(data.get("executor_name"), str)
            and bool(data["executor_name"])
            and (data.get("url") is None or isinstance(data["url"], str))
            and isinstance(data.get("native_id"), str)
            and bool(data["native_id"])
        )
    else:
        valid = False
    if not valid:
        raise ValueError("Invalid remote execution id")
    return data
