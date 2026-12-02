"""Persistent Python command loop sent over an SSH channel.

The remote host needs only Python's standard library, not kkrunner. Function
definitions live under generated Python names, not in a remote function cache.
"""

from .bootstrap import _json_reply
from .source import portable_bundle


(_entrypoint,), _definitions = portable_bundle(_json_reply)
WORKER_SOURCE = "".join(source for _, source in _definitions) + f'''
import sys

_output = sys.stdout
_globals = {{"__name__": "__kkrunner_session__"}}
_output.write("KKRUNNER_SESSION_1\\n")
_output.flush()

for _line in sys.stdin.buffer:
    _output.write({_entrypoint}(_line, namespace=_globals) + "\\n")
    _output.flush()
'''
