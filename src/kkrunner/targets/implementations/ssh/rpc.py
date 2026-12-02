"""Assemble one-shot SSH Python operation scripts."""

from __future__ import annotations

from itertools import chain

from kkrunner.remote.stream import encode_operation
from kkrunner.targets.contracts import Operation
from .bootstrap import _json_call, _async_call, _stream_call
from .source import operation_bundle, portable_bundle


def operation_command(operation: Operation, *, python=("python3",), live=False, stream=None):
    """Compile a one-shot operation with its selected transport channel."""
    entrypoint, definitions = operation_bundle(operation)
    if stream not in (None, "input", "output") or (stream and live):
        raise ValueError("Invalid operation stream mode")
    bootstrap, bootstrap_definitions = portable_bundle(
        _stream_call if stream else _async_call if live else _json_call,
    )
    if live and not operation.framed:
        adapter, adapter_definitions = portable_bundle(encode_operation)
        definitions = (*definitions, *adapter_definitions)
        entrypoint = f"{adapter}({entrypoint})"
    options = f", {stream!r}" if stream else ""
    script = "".join(
        source for _, source in chain(definitions, bootstrap_definitions)
    ) + f"{bootstrap}({entrypoint}{options})\n"
    return (*python, "-u", "-c", script) if live else (*python, "-c", script)
