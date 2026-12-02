"""Local SSH transport diagnostics."""

from contextlib import suppress
from tempfile import TemporaryFile

DIAGNOSTIC_LIMIT = 65536


def diagnostic_file():
    return TemporaryFile(mode="a+b", buffering=0)


def diagnostic_tail(file):
    with suppress(OSError):
        size = file.seek(0, 2)
        file.seek(max(0, size - DIAGNOSTIC_LIMIT))
        return file.read(DIAGNOSTIC_LIMIT)
    return b""
