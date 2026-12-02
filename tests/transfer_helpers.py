"""In-process file-transfer double for tests of remote execution policy."""

import os
from pathlib import Path
from tempfile import TemporaryFile

from kkrunner.targets import LocalTarget
from kkrunner.files.transport import get_files as download_files, put_files as upload_files
from kkrunner.files.transfer import archive_file_maps, transfer_path
from kkrunner.files.transport import query_target_files


class LoopbackFileTransfer(LocalTarget):
    """Simulate a separate target filesystem without an SSH connection."""

    is_local = False
    supports_file_transfer = True

    compression = None

    def call_stream(self, operation, *args, stream_from=None, stream_to=None, **kwargs):
        """Invoke either stream endpoint in process, without an SSH subprocess.

        These small policy-test transfers use a temporary stream to avoid
        introducing worker threads or a second transfer implementation.
        """
        function = operation.resolve()
        with TemporaryFile() as stream:
            if stream_from is not None:
                stream_from(stream=stream)
                stream.seek(0)
                return function(*args, stream=stream, **kwargs)
            function(*args, stream=stream, **kwargs)
            stream.seek(0)
            return stream_to(stream=stream)

    def put_file(self, source, destination, *, digest=True, **kwargs):
        source, destination = Path(source).absolute(), Path(destination).absolute()
        uploaded = upload_files(
            LoopbackFileTransfer(), [(source, destination.name, digest)],
            source.anchor, destination.parent, **kwargs,
        )
        digest, = uploaded.values()
        return digest

    def get_file(self, source, destination, *, source_directory=None, expected_digest=None, digest=True, **kwargs):
        source, destination = Path(source), Path(destination).absolute()
        if source_directory is None:
            source = source.absolute()
            source_directory = source.anchor
        downloaded = download_files(
            LoopbackFileTransfer(), [(source, destination.name, expected_digest if expected_digest is not None else digest)],
            source_directory, destination.parent, **kwargs,
        )
        version, = downloaded.values()
        return version

    def _transfer_files(self, files, source_directory, destination_directory, transfer, *, published=None):
        source_root = Path(source_directory).expanduser().resolve()
        destination_root = Path(destination_directory).expanduser().resolve()
        pairs, _, _ = archive_file_maps(files, source_root, destination_root)
        result = {}
        for destination, source in pairs.items():
            source = transfer_path(source_root, source, source=True)
            destination = transfer_path(destination_root, destination, source=False)
            version = transfer(source, destination)
            path = os.fspath(destination)
            result[path] = version
            if published is not None:
                published[path] = version
        return result

    def put_files(self, files, source_directory, destination_directory, **kwargs):
        return upload_files(self, files, source_directory, destination_directory, **kwargs)

    def get_files(self, files, source_directory, destination_directory, **kwargs):
        return download_files(self, files, source_directory, destination_directory, **kwargs)


def local_query_files(target, sources, *, digest=False):
    return query_target_files(LocalTarget(), sources, digest=digest)
