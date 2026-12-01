"""Shared JSON serialization of opaque backend handle payloads."""

import base64
import json


def encode_handle(kind, data):
    payload = json.dumps(data, separators=(",", ":"), sort_keys=True).encode("utf8")
    return kind + ":" + base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def decode_handle(value, kind):
    """Check the envelope and decode a mapping, without interpreting its fields."""
    if not isinstance(value, str):
        raise ValueError("Invalid remote execution id")
    prefix, separator, encoded = value.partition(":")
    if prefix != kind or not separator:
        raise ValueError(f"Invalid remote execution id for {kind} backend")
    padding = "=" * (-len(encoded) % 4)
    try:
        payload = base64.b64decode(encoded + padding, altchars=b"-_", validate=True)
        data = json.loads(payload.decode("utf8"))
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid remote execution id") from exc
    if not isinstance(data, dict):
        raise ValueError("Invalid remote execution id")
    return data
