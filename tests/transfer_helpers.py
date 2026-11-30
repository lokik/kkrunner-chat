"""In-process file-transfer double for tests of remote execution policy."""

import asyncio
import os
import shutil
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from kkrunner.targets import LocalTarget
from kkrunner.files.queries import directory_digest, file_digest, local_file_signature
from kkrunner.files.fingerprints import file_fingerprint
from kkrunner.files.versions import FileVersion
from kkrunner.files.staging import staged_directory, staged_local_file
from kkrunner.files.transfer import relative_file_pairs, transfer_path


class LoopbackFileTransfer(LocalTarget):
    """Simulate a separate target filesystem without an SSH connection."""

    is_local = False
    supports_file_transfer = True

    @staticmethod
    async def _copy_file(source, destination, *, expected_digest=None, overwrite=True, digest=True):
        if expected_digest is not None and not digest:
            raise ValueError("Expected digest requires content hashing")
        source = os.fspath(source)
        signature = local_file_signature(source)
        if signature is None:
            raise FileNotFoundError(source)
        destination = Path(destination)
        try:
            if os.path.samefile(source, destination):
                if not overwrite:
                    raise FileExistsError(destination)
                content_digest = file_digest(source) if digest else None
                if expected_digest is not None and expected_digest != content_digest:
                    raise OSError(f"Historical result files have been overwritten: {destination}")
                return FileVersion(destination, file_fingerprint(source), content_digest)
        except FileNotFoundError:
            pass  # A new destination will be published by atomic replacement.
        receipt = SimpleNamespace(fingerprint=None)
        with staged_local_file(destination, overwrite=overwrite, receipt=receipt) as temporary:
            await asyncio.to_thread(shutil.copyfile, source, temporary)
            content_digest = file_digest(temporary) if digest else None
            if expected_digest is not None and expected_digest != content_digest:
                raise OSError(f"Historical result files have been overwritten: {destination}")
            if local_file_signature(source) != signature:
                raise RuntimeError(f"Local file changed while copying: {source}")
            stat = temporary.stat()
            os.utime(temporary, ns=(stat.st_atime_ns, signature[1]))
            receipt.fingerprint = file_fingerprint(temporary)
        return FileVersion(destination, receipt.fingerprint, content_digest)

    async def put_file(self, source, destination, **kwargs):
        return (await LoopbackFileTransfer._copy_file(source, destination, **kwargs)).digest

    async def get_file(self, source, destination, *, source_directory=None, **kwargs):
        if source_directory is not None:
            root = Path(source_directory)
            source = Path(source)
            relative = source.relative_to(root) if source.is_absolute() else source
            source = transfer_path(root.resolve(), relative.as_posix(), source=True)
        return await LoopbackFileTransfer._copy_file(source, destination, **kwargs)

    async def put_directory(self, source, destination):
        """Copy a whole tree before replacing the destination."""
        source, destination = Path(source), Path(destination)
        if source.is_symlink() or not source.is_dir():
            raise ValueError(f"Directory source is invalid: {source}")
        if destination.is_symlink():
            raise ValueError(f"Cannot replace symbolic link with directory: {destination}")
        source_path, destination_path = source.resolve(), destination.resolve()
        if source_path == destination_path:
            return directory_digest(source)
        if source_path in destination_path.parents or destination_path in source_path.parents:
            raise ValueError("Directory source and destination overlap")
        with staged_directory(destination) as received:
            await asyncio.to_thread(shutil.copytree, source, received, dirs_exist_ok=True)
        return directory_digest(destination)

    async def get_directory(self, source, destination, *, source_directory=None):
        if source_directory is not None:
            boundary = Path(source_directory)
            if not boundary.is_absolute():
                raise ValueError("A confined source directory must be absolute")
            source = Path(source)
            if not source.is_absolute():
                source = boundary / source
            source = Path(os.path.abspath(source))
            source.relative_to(Path(os.path.abspath(boundary)))
            source.resolve().relative_to(boundary.resolve())
        return await self.put_directory(source, destination)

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

    async def put_files(self, files, source_directory, destination_directory):
        return await self._transfer_files(files, source_directory, destination_directory, self.put_file)

    async def get_files(self, files, source_directory, destination_directory, *, published=None, digest=True):
        return await self._transfer_files(files, source_directory, destination_directory,
                                          partial(self.get_file, digest=digest), published=published)

