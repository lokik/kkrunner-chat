"""Test targets: real SSH protocol locally, or in-process file transfer."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryFile

from kkrunner.targets import LocalTarget, SshTarget
from kkrunner.files.transport import get_files, query_target_files


def loopback_command(argv, cwd=None):
    assert cwd is None
    return tuple(map(os.fspath, argv))


class LoopbackSshTransport(SshTarget):
    """Run real SSH payloads in local subprocesses, without an SSH server."""

    def __init__(self, *, compression="auto", isolated=False):
        python = (sys.executable, "-I", "-S") if isolated else (sys.executable,)
        super().__init__("loopback", python_command=python, compression=compression, pool_size=0)

    def _command(self, argv, cwd=None):
        return loopback_command(argv, cwd)


class LoopbackFileTransfer(LocalTarget):
    """Use the real transfer protocol in process for separate-filesystem policy tests."""

    host = "loopback"
    is_local = False
    supports_file_transfer = True
    python_command = (sys.executable,)
    compression = None

    def call_stream(self, operation, *args, stream_from=None, stream_to=None, **kwargs):
        function = operation.resolve()
        with TemporaryFile() as stream:
            if stream_from is not None:
                stream_from(stream=stream)
                stream.seek(0)
                return function(*args, stream=stream, **kwargs)
            function(*args, stream=stream, **kwargs)
            stream.seek(0)
            return stream_to(stream=stream)


def download_one(target, source, destination, *, source_directory=None,
                 overwrite=True, expected_digest=None, digest=True, **options):
    """Exercise a real one-member batch and return its sole version."""
    source, destination = Path(source), Path(destination).absolute()
    if source_directory is None:
        source = source.absolute()
        source_directory = source.anchor
    versions = get_files(target,
        [(source, destination.name, expected_digest if expected_digest is not None else digest)],
        source_directory, destination.parent, overwrite=overwrite, **options)
    version, = versions.values()
    return version


def local_query_files(target, sources, *, digest=False):
    return query_target_files(LocalTarget(), sources, digest=digest)
