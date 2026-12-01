"""Assemble one-shot SSH Python operation scripts."""

from __future__ import annotations

from itertools import chain

from kkrunner.targets.contracts import Operation
from .bootstrap import _json_call, _framed_call, _stream_call
from .helpers import ssh_function
from .source import portable_bundle


def operation_command(operation: Operation, *, python=("python3",), submitting=None, stream=None):
    """Compile an operation; a submission flag selects framed invocation."""
    entrypoint, definitions = portable_bundle(ssh_function(operation))
    framed = submitting is not None
    if stream not in (None, "input", "output") or (stream and framed):
        raise ValueError("Invalid operation stream mode")
    bootstrap, bootstrap_definitions = portable_bundle(
        _stream_call if stream else _framed_call if framed else _json_call,
    )
    protocol_definitions = ()
    options = f", {stream!r}" if stream else ""
    if framed:
        from kkrunner.remote.stream import stream_protocol
        protocol, protocol_definitions = portable_bundle(stream_protocol)
        options = f", {protocol}, {submitting!r}"
    script = "".join(
        source for _, source in chain(definitions, bootstrap_definitions, protocol_definitions)
    ) + f"{bootstrap}({entrypoint}{options})\n"
    return (*python, "-u", "-c", script) if framed else (*python, "-c", script)
