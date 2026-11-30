"""Local and remote filesystem mapping; no job execution or agent protocol."""

from __future__ import annotations

import os
import posixpath
from dataclasses import replace
from pathlib import Path, PurePosixPath

from kkrunner.files.manifest import FileMapping, FileSyncPolicy
from kkrunner.files.paths import relative_local_path
from kkrunner.files.queries import checked_files, query_files
from kkrunner.client.staging import StagingSpec


class FileContext:
    """Per-run filesystem and synchronization policy."""

    def __init__(self, target, staging: StagingSpec | FileMapping | None):
        if staging is None:
            staging = StagingSpec()
        self.target = target
        self.filesystem_id = staging.filesystem_id
        self.shared_filesystem = staging.shared_filesystem
        self.transfers_files = self.target.transfers_files(shared_filesystem=self.shared_filesystem)
        if isinstance(staging, FileMapping):
            # A recorded mapping is an established namespace, not a new
            # staging request. Do not silently adopt a retargeted local root.
            self.local_root = Path(staging.local_root)
            if self.local_root.resolve() != self.local_root:
                raise ValueError(f"Recorded local root is no longer canonical: {self.local_root}")
            self.remote_root = staging.remote_root
            if not posixpath.isabs(self.remote_root):
                raise ValueError(f"Recorded remote root must be absolute: {self.remote_root}")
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

    def _map_path(self, path, remote_root, *, recorded=None):
        """Validate local containment and preserve an explicitly recorded target name."""
        relative = relative_local_path(path, self.local_root)
        return recorded if recorded is not None else posixpath.join(remote_root, *relative.parts)

    async def map_footprint(self, manifest, directory):
        """Map the working directory and all declared files in one observation."""
        remote_root = await self._resolved_remote_root()
        mapped_paths = {}

        def mapped_path(path):
            path = os.fspath(path)
            if path not in mapped_paths:
                mapped_paths[path] = self._map_path(path, remote_root)
            return mapped_paths[path]

        def mapped(entry):
            if entry.local_path is None:
                return entry
            return replace(entry, remote_path=mapped_path(entry.local_path))

        mapping = FileMapping(
            local_root=os.fspath(self.local_root), remote_root=remote_root,
            input_sync=self.input_files.value, output_sync=self.output_files.value,
            filesystem_id=self.filesystem_id, shared_filesystem=self.shared_filesystem,
        )
        return manifest.map_entries(mapped, mapping=mapping), replace(directory, remote=mapped_path(directory.local))

    def _unmap_path(self, path, remote_root):
        path = posixpath.normpath(os.fspath(path))
        if not posixpath.isabs(path):
            raise ValueError(f"Remote path must be absolute: {path}")
        if not posixpath.isabs(remote_root):
            raise ValueError(f"Remote path {path} is outside mapped root {remote_root}")
        relative = posixpath.relpath(path, remote_root)
        if relative == ".." or relative.startswith("../"):
            raise ValueError(f"Remote path {path} is outside mapped root {remote_root}")
        local = self.local_root.joinpath(*PurePosixPath(relative).parts)
        relative_local_path(local, self.local_root)
        return local

    def expand_inputs(self, entries, remote_root):
        """Expand reserved remote patterns together into exact local/target pairs.

        Never follow a wildcard match into a different reserved namespace.
        """
        sources = {pattern: os.fspath(self._unmap_path(pattern, remote_root))
                   for pattern in entries}
        grouped = query_files(sources.values(), root=self.local_root,
                              reject_file_aliases=True, grouped=True)
        return {
            pattern: tuple(
                replace(entries[pattern], local_path=item["path"],
                        source_pattern=entries[pattern].local_path, remote_path=posixpath.join(
                            remote_root, *Path(item["path"]).relative_to(self.local_root).parts,
                        ))
                for item in checked_files(grouped[source])
                if item["status"] == "ok" and item["type"] == "file"
            )
            for pattern, source in sources.items()
        }
