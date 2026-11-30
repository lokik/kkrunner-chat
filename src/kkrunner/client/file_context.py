"""Local and remote filesystem mapping; no job execution or agent protocol."""

from __future__ import annotations

import os
import posixpath
from dataclasses import replace
from pathlib import Path

from kkrunner.files.manifest import FileMapping, FileSyncPolicy
from kkrunner.files.transport import requires_file_transfer
from kkrunner.client.staging import StagingSpec


class FileContext:
    """Per-run filesystem and synchronization policy."""

    def __init__(self, target, staging: StagingSpec | FileMapping | None):
        if staging is None:
            staging = StagingSpec()
        self.target = target
        self.filesystem_id = staging.filesystem_id
        self.shared_filesystem = staging.shared_filesystem
        self.transfers_files = requires_file_transfer(target, shared_filesystem=self.shared_filesystem)
        if isinstance(staging, FileMapping):
            staging = staging.validated()
            self.local_root = Path(staging.local_root)
            self.remote_root = staging.remote_root
        else:
            self.local_root = Path(
                staging.local_root or (Path("/") if self.target.is_local else Path.home())
            ).expanduser().resolve()
            self.remote_root = staging.remote_root
        self.input_files = FileSyncPolicy(staging.input_sync) if self.transfers_files else FileSyncPolicy.NEVER
        self.output_files = FileSyncPolicy(staging.output_sync) if self.transfers_files else FileSyncPolicy.NEVER

    async def _resolved_remote_root(self):
        root = self.remote_root if self.remote_root is not None else "~"
        if posixpath.isabs(root):
            return posixpath.normpath(root)
        if root != "~" and not root.startswith("~/"):
            root = "~/" + root
        return await self.target.resolve_path(root)

    async def map_footprint(self, manifest, directory):
        """Map the working directory and all declared files in one observation."""
        remote_root = await self._resolved_remote_root()
        mapping = FileMapping(
            local_root=os.fspath(self.local_root), remote_root=remote_root,
            input_sync=self.input_files.value, output_sync=self.output_files.value,
            filesystem_id=self.filesystem_id, shared_filesystem=self.shared_filesystem,
        )
        mapped_paths = {}

        def mapped_path(path):
            path = os.fspath(path)
            if path not in mapped_paths:
                mapped_paths[path] = mapping.map_local(path)
            return mapped_paths[path]

        def mapped(entry, role):
            if entry.local_path is None:
                return entry
            path = mapped_path(entry.local_path)
            return entry if path == entry.remote_path else replace(entry, remote_path=path)

        return manifest.map_entries(mapped, mapping=mapping), replace(directory, remote=mapped_path(directory.local))
