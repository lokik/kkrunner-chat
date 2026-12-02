"""Assemble one-shot SSH Python operation scripts."""

from __future__ import annotations

from kkrunner.remote.stream import encode_operation
from kkrunner.targets.contracts import Operation
from .bootstrap import _json_call, _async_call, _stream_call
from .source import operation_bundle


def operation_command(operation: Operation, *, python=("python3",), live=False, stream=None):
    """Compile a one-shot operation with its selected transport channel."""
    if stream not in (None, "input", "output") or (stream and live):
        raise ValueError("Invalid operation stream mode")
    bootstrap = _stream_call if stream else _async_call if live else _json_call
    helpers = (bootstrap, encode_operation) if live and not operation.framed else (bootstrap,)
    (entrypoint, bootstrap, *adapters), definitions = operation_bundle(operation, *helpers)
    if adapters:
        entrypoint = f"{adapters[0]}({entrypoint})"
    options = f", {stream!r}" if stream else ""
    script = "".join(source for _, source in definitions) + f"{bootstrap}({entrypoint}{options})\n"
    return (*python, "-u", "-c", script) if live else (*python, "-c", script)
