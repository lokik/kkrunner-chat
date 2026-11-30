"""In-process file-transfer double for tests of remote execution policy."""

import os
from functools import partial
from pathlib import Path
from tempfile import TemporaryFile

from kkrunner.targets import LocalTarget
from kkrunner.targets.contracts import Operation
from kkrunner.files.transport import get_files as download_files, put_files as upload_files
from kkrunner.files.transfer import relative_file_pairs, transfer_path
from kkrunner.files.queries import checked_files, query_files


class LoopbackFileTransfer(LocalTarget):
    """Simulate a separate target filesystem without an SSH connection."""

    is_local = False
    supports_file_transfer = True

    compression = None

    async def call_stream(self, operation, *args, stream_from=None, stream_to=None, **kwargs):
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

    async def put_file(self, source, destination, **kwargs):
        source, destination = Path(source).absolute(), Path(destination).absolute()
        uploaded = await upload_files(
            LoopbackFileTransfer(), [(source, destination.name)],
            source.anchor, destination.parent, **kwargs,
        )
        digest, = uploaded.values()
        return digest

    async def get_file(self, source, destination, *, source_directory=None, **kwargs):
        source, destination = Path(source), Path(destination).absolute()
        if source_directory is None:
            source = source.absolute()
            source_directory = source.anchor
        downloaded = await download_files(
            LoopbackFileTransfer(), [(source, destination.name)],
            source_directory, destination.parent, **kwargs,
        )
        version, = downloaded.values()
        return version

    async def _transfer_files(self, files, source_directory, destination_directory, transfer, *, published=None):
        source_root = Path(source_directory).expanduser().resolve()
        destination_root = Path(destination_directory).expanduser().resolve()
        pairs = relative_file_pairs(files, source_root, destination_root)
        result = {}
        for source, destination in pairs:
            source = transfer_path(source_root, source, source=True)
            destination = transfer_path(destination_root, destination, source=False)
            version = await transfer(source, destination)
            path = os.fspath(destination)
            result[path] = version
            if published is not None:
                published[path] = version
        return result

    async def put_files(self, files, source_directory, destination_directory, *, digest=True):
        root = Path(destination_directory).expanduser().resolve()
        selected = digest if isinstance(digest, bool) else {
            root / name for _, name in relative_file_pairs(digest, root, root)
        }

        async def transfer(source, destination):
            needed = selected if isinstance(selected, bool) else destination in selected
            return await self.put_file(source, destination, digest=needed)

        return await self._transfer_files(files, source_directory, destination_directory, transfer)

    async def get_files(self, files, source_directory, destination_directory, *, published=None,
                        digest=True, overwrite=True, expected_digest=None):
        return await self._transfer_files(files, source_directory, destination_directory,
                                          partial(self.get_file, digest=digest, overwrite=overwrite,
                                                  expected_digest=expected_digest), published=published)


async def local_query_files(target, sources, *, root=None, digest=False):
    return checked_files(await LocalTarget().call(
        Operation.standalone(query_files), sources, root=root, digest=digest,
    ))
