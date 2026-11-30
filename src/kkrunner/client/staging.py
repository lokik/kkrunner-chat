"""Client-only file mapping and synchronization policy."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
import posixpath

from kkrunner.files.manifest import FileMapping, FileSyncPolicy, _normalize_mapping_policy


@dataclass(frozen=True)
class StagingSpec:
    """Map client files to a target and select their synchronization policy."""

    local_root: str | None = None
    remote_root: str | None = None
    input_sync: str = FileSyncPolicy.CHANGED.value
    output_sync: str = FileSyncPolicy.CHANGED.value
    filesystem_id: str | None = None
    shared_filesystem: bool = False

    def __post_init__(self):
        for name in ("local_root", "remote_root"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, os.fspath(value))
        _normalize_mapping_policy(self)


    def canonicalized(self, target):
        """Freeze the local namespace before preprocessing or submission."""
        if target.is_local:
            return self
        local = Path(self.local_root or Path.home()).expanduser().resolve()
        return replace(self, local_root=os.fspath(local))

    async def resolve_mapping(self, target):
        """Resolve the target root once, using the frozen local namespace."""
        from kkrunner.files.transport import requires_file_transfer

        root = self.remote_root if self.remote_root is not None else "~"
        if posixpath.isabs(root):
            root = posixpath.normpath(root)
        else:
            if root != "~" and not root.startswith("~/"):
                root = "~/" + root
            root = await target.resolve_path(root)
        transfer = requires_file_transfer(target, shared_filesystem=self.shared_filesystem)
        return FileMapping(
            local_root=self.local_root, remote_root=root,
            input_sync=self.input_sync if transfer else FileSyncPolicy.NEVER.value,
            output_sync=self.output_sync if transfer else FileSyncPolicy.NEVER.value,
            filesystem_id=self.filesystem_id, shared_filesystem=self.shared_filesystem,
        )
