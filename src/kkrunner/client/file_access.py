"""Backend-independent snapshots, retrieval and cleanup on a filesystem target."""

import os
import posixpath
from pathlib import Path
from subprocess import SubprocessError

from kkrunner.files.paths import directory_entry_path, relative_local_path
from kkrunner.targets.contracts import Operation
from kkrunner.files.manifest import FileEntry
from kkrunner.files.versions import FileVersion, FileVersionCaptureError
from kkrunner.files.queries import remote_file_cleanup
from kkrunner.files.snapshots import local_snapshot, snapshot_request
from kkrunner.files import transport


def plan_result_downloads(mapping, files, versions, *, overwrite=False):
    """Resolve and group literal destinations before any transfer or reservation."""
    if mapping is None:
        raise ValueError("Remote file access requires a committed file mapping")
    mapping = mapping.validated()
    remote_root = mapping.remote_root
    transfers, errors = {}, {}
    for path, recorded in files.items():
        try:
            local = os.path.abspath(os.fspath(path))
            destination = directory_entry_path(local)
            if overwrite and recorded is not None:
                # Normal collection replaces the final entry, not its symlink target.
                Path(destination).relative_to(mapping.local_root)
                remote = recorded
            else:
                remote = mapping.map_local(local, recorded=recorded)
            remote = posixpath.normpath(posixpath.join(remote_root, remote))
            if (remote == remote_root
                    or posixpath.commonpath((remote_root, remote)) != remote_root):
                raise ValueError(f"File {remote} is outside source root {remote_root}")
            entry = FileEntry(local_path=destination, remote_path=remote)
        except (OSError, SubprocessError) as exc:
            errors[path] = exc
            continue
        previous, digest, aliases = transfers.get(entry.local_path, (entry, None, []))
        if previous.remote_path != entry.remote_path:
            raise ValueError(f"Different result sources map to {entry.local_path}")
        for key in (path, entry.local_path):
            version = versions.get(key)
            if version is None or version.digest is None:
                continue
            if digest is not None and digest != version.digest:
                raise ValueError(f"Conflicting result versions map to {entry.local_path}")
            digest = version.digest
        aliases.append(path)
        transfers[entry.local_path] = previous, digest, aliases
    return transfers, errors


def download_result_files(target, transfers, *, source_directory, destination_directory,
                          overwrite, mark, digest=True, best_effort=False):
    """Publish each concrete receipt once, including interrupted batches."""
    if not transfers:
        return
    received = {}
    conditions = {path: (overwrite, expected)
                  for path, (_, expected, _) in transfers.items()
                  if not overwrite or expected is not None}
    options = dict(results=received, digest=digest)
    if conditions:
        options["conditions"] = conditions
        if not digest:
            options["digest"] = tuple(conditions)
    if best_effort:
        options["best_effort"] = True
    error = None
    try:
        transport.get_files(
            target, [(entry.remote_path, path) for path, (entry, _, _) in transfers.items()],
            source_directory=source_directory, destination_directory=destination_directory,
            **options,
        )
        if received.keys() != transfers.keys():
            raise OSError("Incomplete result publication receipt")
    except (OSError, SubprocessError, RuntimeError) as exc:
        if not best_effort:
            raise
        for path in transfers:
            received.setdefault(path, str(exc))
    finally:
        for destination, (_, expected, aliases) in transfers.items():
            if destination not in received:
                continue
            result = received[destination]
            for path in aliases:
                try:
                    if isinstance(result, FileVersion):
                        if expected is not None and expected != result.digest:
                            raise FileVersionCaptureError(f"Published output changed before capture: {path}")
                        mark(path, "available", version=result)
                    else:
                        mark(path, "failed", result)
                        error = error or OSError(result)
                except FileVersionCaptureError as exc:
                    mark(path, "failed", str(exc))
                    error = error or exc
    if error is not None and not best_effort:
        raise error


class FileAccess:
    """File operations requiring only a target and a manifest, never a backend."""

    def __init__(self, target):
        self.target = target

    def _validate_target(self, run):
        if run.execution.target != self.target:
            raise ValueError("Run belongs to a different transport")

    def snapshot_file(self, run, file, *, destination=None):
        execution, files = run.execution, run.files
        if execution is None or (execution.backend_id is None and files.captured_at is None):
            raise RuntimeError("Run has not been submitted and has no captured artifacts")
        self._validate_target(run)
        local = self.target.is_local or files.shared_filesystem
        if not local and not self.target.available:
            raise ValueError("Unsupported transport; only local history is available")
        path, entry, destination = snapshot_request(files, execution.directory.local, file, destination)
        if local:
            if files.mapping is not None:
                root = Path(files.mapping.validated().local_root)
                path = root / relative_local_path(path, root)
            return local_snapshot(path, destination=destination)
        if files.mapping is None:
            raise ValueError("Remote file access requires a committed file mapping")
        mapping = files.mapping.validated()
        remote = entry.remote_path if entry.local_path == path else None
        root = mapping.remote_root
        remote = mapping.map_local(path, recorded=remote)
        normalized = posixpath.normpath(remote)
        if not posixpath.isabs(normalized):
            raise ValueError(f"Remote snapshot path must be absolute: {remote}")
        return transport.snapshot_file(
            self.target, normalized, destination=destination, source_directory=root,
        )

    def _remote_cleanup(self, run, paths, *, expected=None):
        """Operate on declared remote files, including TAUDIR outside the run directory."""
        self._validate_target(run)
        if not transport.requires_file_transfer(self.target, shared_filesystem=run.files.shared_filesystem):
            raise ValueError("Remote-file cleanup requires a separate target filesystem")
        paths = tuple(paths)
        if not paths:
            return ()
        selected = set(paths)
        declared = {}
        for entry in run.files.namespace_entries():
            if entry.remote_path is None or entry.remote_path not in selected or entry.is_pattern():
                continue
            kind = "directory" if entry.kind == "tree" else entry.kind
            previous = declared.setdefault(entry.remote_path, kind)
            if previous != kind:
                raise ValueError(f"Contradictory declared kinds for {entry.remote_path}")
        if selected != declared.keys() or len(paths) != len(selected):
            raise ValueError("Only distinct, declared remote manifest paths may be inspected or deleted")
        # Authorization uses the persisted names. Only the target resolves
        # those names to filesystem paths; confirmation keys remain unchanged.
        return tuple(self.target.call(
            Operation.standalone(remote_file_cleanup),
            paths, expected=expected, kinds=declared,
            rpc_timeout=45 if expected is not None else 15,
        ))

    def inspect_remote_files(self, run, paths):
        """Retrieve exact remote file identities for a deletion confirmation."""
        return self._remote_cleanup(run, paths)

    def delete_remote_files(self, run, expected):
        """Delete approved files, reporting per-file failures.

        A transport timeout does not establish whether the remote deletion
        occurred. Inspect the paths again before making another request.
        """
        return self._remote_cleanup(run, tuple(expected), expected=expected)
