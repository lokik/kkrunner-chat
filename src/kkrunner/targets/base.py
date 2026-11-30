"""Low-level asynchronous command and file targets."""

from __future__ import annotations

import os
import posixpath
import subprocess
from asyncio.subprocess import Process
from dataclasses import asdict
from pathlib import Path

from kkrunner.targets.contracts import Operation


class Target:
    """Run commands and move files on one target machine.

    Target operations are asynchronous because remote execution is mostly
    I/O. Only targets supporting file transfer implement the transfer methods.
    ``put_file()`` and ``get_file()`` are exact one-file primitives.
    ``put_files()`` and ``get_files()`` accept exact relative paths or explicit
    source/destination pairs, with separate roots for the two filesystems.
    Single-file transfers return the SHA-256 digest of the published bytes;
    batch transfers return a mapping of destination paths to those digests.
    Pattern expansion belongs to the caller. Filesystem and transport I/O
    failures raise OSError (including its specific filesystem subclasses);
    raw command execution via run() retains its subprocess contract.
    """

    is_local = False
    supports_file_transfer = False
    available = True
    host: str | None

    def transfers_files(self, *, shared_filesystem=False):
        """Whether the workspace requires a separate target file copy."""
        return self.supports_file_transfer and not shared_filesystem

    def close(self):
        """Release transport resources, if any."""

    def to_dict(self):
        """Return the immutable connection settings used for persistence."""
        from . import require_persistable_target
        return asdict(require_persistable_target(self))

    async def open_call(self, operation, request, on_output, *, local_io=None,
                        observe_only=False, output=True):
        """Open an invocation with explicitly requested local I/O and output.

        An observation-only invocation has no in-band cancellation commands;
        closing its connection releases the observation.
        """
        raise NotImplementedError

    async def follow(self, operation, identity, on_output, **options):
        raise NotImplementedError

    async def run(self, argv, *, cwd=None, input=None, check=True):
        raise NotImplementedError

    async def home_directory(self):
        """Return the absolute home directory on this target."""
        if self.is_local:
            return str(Path.home())
        result = await self.run(("sh", "-c", 'printf "%s" "$HOME"'))
        home = result.stdout.decode("utf8").strip()
        if not home or not posixpath.isabs(home):
            raise RuntimeError("Could not determine absolute remote home directory")
        return posixpath.normpath(home)

    async def resolve_path(self, path):
        """Resolve an already-target-side path, without mapping it again."""
        if self.is_local:
            return os.path.abspath(path)
        path = os.fspath(path)
        if path == "~" or path.startswith("~/"):
            home = await self.home_directory()
            return home if path == "~" else posixpath.normpath(posixpath.join(home, path[2:]))
        return posixpath.normpath(path)

    async def call(self, operation: Operation, *args, **kwargs):
        """Run one context-independent operation and return its JSON result."""
        raise NotImplementedError

    async def start(self, argv, *, cwd=None, stdin=None) -> Process:
        raise NotImplementedError

    async def call_stream(self, operation, *args, stream_from=None, stream_to=None, **kwargs):
        """Invoke a remote operation with one binary stream."""
        raise NotImplementedError

    # File operations delegate to the file layer, not a transport implementation.
    async def put_file(self, source, destination):
        from kkrunner.files.transport import put_file
        return await put_file(self, source, destination)

    async def get_file(self, source, destination, *, source_directory=None, expected_digest=None, overwrite=True,
                       digest=True):
        """Publish a regular file, optionally confined to source_directory."""
        from kkrunner.files.transport import get_file
        return await get_file(self, source, destination, source_directory=source_directory,
                              expected_digest=expected_digest, overwrite=overwrite, digest=digest)

    async def put_files(self, files, source_directory, destination_directory, *, digest=True):
        """Upload exact files; digest selects all, none, or destination paths."""
        from kkrunner.files.transport import put_files
        return await put_files(self, files, source_directory, destination_directory, digest=digest)

    async def get_files(self, files, source_directory, destination_directory, *, published=None, digest=True):
        """Publish exact files and return destination-keyed FileVersions.

        With digest=False, receipts contain only metadata identity.
        If supplied, published receives each verified local publication, even
        when a later publication fails. An invalid archive publishes nothing.
        """
        from kkrunner.files.transport import get_files
        return await get_files(self, files, source_directory, destination_directory,
                               published=published, digest=digest)

    async def query_files(self, sources, *, root=None, digest=False):
        """Query literal paths or root-confined patterns; raise OSError for I/O errors.

        Missing paths are explicit observations, not exceptions.
        digest is a boolean or a mapping of exact path strings to expected
        sizes (None requests an unconditional digest for that path).
        """
        from kkrunner.files.transport import query_target_files
        return await query_target_files(self, sources, root=root, digest=digest)

    async def query_file_groups(self, sources, *, root):
        """Observe rooted patterns together, retaining membership per source."""
        from kkrunner.files.queries import checked_files, query_files

        sources = list(dict.fromkeys(os.fsdecode(path) for path in sources))
        grouped = await self.call(Operation.standalone(query_files), sources,
                                  root=os.fsdecode(root), grouped=True)
        return {source: checked_files(grouped[source]) for source in sources}

    async def snapshot_file(self, source, *, destination=None, source_directory=None):
        """Read a changing regular file, optionally confined to a source root."""
        from kkrunner.files.transport import snapshot_file
        return await snapshot_file(self, source, destination=destination, source_directory=source_directory)

    async def file_digest(self, path):
        """Return the SHA-256 digest of a regular file, or None."""
        item = (await self.query_files([path], digest=True))[0]
        return item.get("digest")

    async def file_signature(self, path):
        """Return (size, mtime_ns) for a regular file, or None."""
        item = (await self.query_files([path]))[0]
        if item["status"] == "missing" or item["type"] != "file":
            return None
        return item["size"], item["mtime_ns"]


async def _completed_process(process, argv, input=None, check=True):
    try:
        stdout, stderr = await process.communicate(input)
    except BaseException:
        # Cancelling a command must not abandon its subprocess (or leave an
        # unreaped zombie). This also handles failures during pipe I/O.
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        await process.wait()
        raise
    result = subprocess.CompletedProcess(tuple(argv), process.returncode, stdout, stderr)
    if check:
        result.check_returncode()
    return result
