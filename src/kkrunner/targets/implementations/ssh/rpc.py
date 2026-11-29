"""Assemble one-shot SSH Python operation scripts."""

from __future__ import annotations

from kkrunner.targets.contracts import Operation
from .bootstrap import _json_call, _framed_call
from .helpers import ssh_function
from .source import portable_bundle


def operation_command(operation: Operation, *, python=("python3",), framed=None):
    """Compile the selected source and its invocation protocol into Python argv."""
    entrypoint, definitions = portable_bundle(ssh_function(operation))
    bootstrap, bootstrap_definitions = portable_bundle(_framed_call if framed else _json_call)
    definitions = (*definitions, *bootstrap_definitions)
    options = ""
    if framed:
        from kkrunner.remote.stream import stream_protocol
        protocol, protocol_definitions = portable_bundle(stream_protocol)
        definitions = (*definitions, *protocol_definitions)
        options = f", {protocol}, {framed!r}"
    script = "".join(source for _, source in definitions) + f"{bootstrap}({entrypoint}{options})\n"
    return (*python, "-u", "-c", script) if framed else (*python, "-c", script)
