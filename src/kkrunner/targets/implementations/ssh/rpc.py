"""Assemble one-shot SSH Python operation scripts."""

from __future__ import annotations

from kkrunner.remote.stream import encode_operation
from kkrunner.targets.contracts import Operation
from kkrunner.targets.rpc import operation_payload
from .bootstrap import _async_call, _stream_call
from .source import operation_bundle


def live_payload(args, kwargs):
    """Length-prefixed JSON before the control commands."""
    payload = operation_payload(args, kwargs)
    return len(payload).to_bytes(8, "big") + payload


def operation_command(operation: Operation, *, python=("python3",), stream=None):
    """Compile a live or binary-stream operation."""
    live = stream is None
    bootstrap = _async_call if live else _stream_call
    helpers = (bootstrap, encode_operation) if live and not operation.framed else (bootstrap,)
    (entrypoint, bootstrap, *adapters), definitions = operation_bundle(operation, *helpers)
    if adapters:
        entrypoint = f"{adapters[0]}({entrypoint})"
    options = f", {stream!r}" if stream else ""
    script = "".join(source for _, source in definitions) + f"{bootstrap}({entrypoint}{options})\n"
    return (*python, "-u", "-c", script) if live else (*python, "-c", script)
