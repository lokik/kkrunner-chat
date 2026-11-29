"""Backend-independent snapshots, retrieval and cleanup on a filesystem target."""

import asyncio
import glob
import os
import posixpath
from subprocess import SubprocessError

from kkrunner.client.file_context import FileContext
from kkrunner.files.paths import relative_local_path, rooted_literal_pattern
from kkrunner.targets.contracts import Operation
from kkrunner.files.manifest import FileEntry
from kkrunner.files.versions import file_digest
from kkrunner.files.queries import remote_file_cleanup
from kkrunner.files.snapshots import local_snapshot, snapshot_request
from kkrunner.support.async_utils import run_coro_sync as _run_sync


def _destination_path(path):
    """Canonicalize the parent without following the final directory entry."""
    path = os.fspath(path)
    return os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))


class FileAccess:
    """File operations requiring only a target and a manifest, never a backend."""

    def __init__(self, target):
        self.target = target

    def _validate_target(self, run):
        if run.execution.target != self.target:
            raise ValueError("Run belongs to a different transport")

    async def collect_ended_files_async(self, run, status, *, on_resolved=None, sync=True):
        """Return (manifest, error) after finalizing an ended run's files.

        The caller owns the file reservation and any history update. A transfer
        failure returns the partially finalized manifest and the original error;
        successful collection returns the finalized manifest and None.
        """
        from kkrunner.client.file_session import FileSession

        self._validate_target(run)
        if not status.state.is_terminal:
            raise ValueError("File collection requires terminal execution status")
        if run.files.captured_at is not None:
            return run.files, None

        session = None
        try:
            session = FileSession.from_attachment(
                self.target, run.execution, run.files,
            )
            return await session.finalize_async(status, on_resolved=on_resolved, sync=sync), None
        except (OSError, SubprocessError, RuntimeError, ValueError) as exc:
            # A session that failed to initialize has no partial state yet.
            files = run.files.fail_pending_files(str(exc)) if session is None else session.files
            return files, exc

    async def _snapshot_file(self, files, file, entry, destination):
        """Observe the resolved target-side file without affecting result downloads."""
        context = FileContext(self.target, files.mapping)
        remote = entry.remote_path if os.path.abspath(entry.local_path) == file else None
        if remote is not None:
            relative_local_path(file, context.local_root)
        root = await context._resolved_remote_root()
        if remote is None:
            remote = context._map_path(file, root)
        normalized = posixpath.normpath(remote)
        if not posixpath.isabs(normalized) or posixpath.commonpath((root, normalized)) != root:
            raise ValueError(f"Remote snapshot path is outside mapped root: {remote}")
        # Also reject remote symlinks that escape the mapped filesystem root.
        # query_files checks real path containment without requiring a stable file.
        observed = await self.target.query_files([rooted_literal_pattern(normalized, root)], root=root)
        if not observed or observed[0]["status"] == "missing":
            raise FileNotFoundError(normalized)
        if observed[0]["type"] != "file":
            raise ValueError(f"Snapshot source is not a regular file: {normalized}")
        return await self.target.snapshot_file(normalized, destination=destination)

    def snapshot_file(self, run, file, *, destination=None):
        execution, files = run.execution, run.files
        if execution is None or (execution.backend_id is None and files.captured_at is None):
            raise RuntimeError("Run has not been submitted and has no captured artifacts")
        if execution.target != self.target:
            raise ValueError("Run belongs to a different transport")
        local = self.target.is_local or files.shared_filesystem
        if not local and not self.target.available:
            raise ValueError("Unsupported transport; only local history is available")
        path, entry, destination = snapshot_request(files, execution.directory.local, file, destination)
        if local:
            if files.mapping is not None:
                relative_local_path(path, files.mapping.local_root)
            return local_snapshot(path, destination=destination)
        return _run_sync(self._snapshot_file(files, path, entry, destination))

    async def resolve_result_groups_async(self, run, files):
        """Read-only discovery of exact pairs or an I/O failure per declaration."""
        self._validate_target(run)
        groups = {}
        context = FileContext(self.target, run.files.mapping)
        if not context.transfers_files:
            return groups  # No independent target copy exists.
        remote_root = await context._resolved_remote_root()
        declared = {
            entry.local_path: entry for entry in run.files.entries
            if entry.local_path is not None
        }
        captured_paths = {os.path.abspath(os.fspath(version.path)) for version in run.files.all_versions}
        plans = {}
        exact = {}
        for value in files:
            groups[value] = ()
            try:
                local = os.path.abspath(os.fspath(value))
                entry = declared.get(local)
                remote = entry.remote_path if entry is not None else None
                if remote is None:
                    remote = context._map_path(local, remote_root)
                else:
                    relative_local_path(local, context.local_root)
                concrete = local in captured_paths or (entry is not None and not run.files.is_pattern(entry))
                wildcard = not concrete and glob.has_magic(remote)
                source = rooted_literal_pattern(remote, remote_root) if concrete else remote
                exclude_outputs = wildcard and entry is not None and entry in run.files.outputs
                plans[value] = (local, source, wildcard, exclude_outputs)
                if not wildcard and posixpath.isabs(remote):
                    exact[source] = posixpath.normpath(remote)
            except (OSError, SubprocessError) as exc:
                groups[value] = exc

        # Resolve each exact source once. If a batch fails, isolate its
        # distinct sources; wildcards still need independent discovery.
        observations = {}
        if len(exact) > 1:
            try:
                observed = await self.target.query_files(tuple(exact), root=remote_root)
            except (OSError, SubprocessError):
                pass
            else:
                by_path = {item["path"]: item for item in observed}
                observations = {source: (by_path[path],) if path in by_path else ()
                                for source, path in exact.items()}
        for source in exact:
            if source not in observations:
                try:
                    observations[source] = await self.target.query_files(source, root=remote_root)
                except (OSError, SubprocessError) as exc:
                    observations[source] = exc

        for value, (local, source, wildcard, exclude_outputs) in plans.items():
            pairs = {}
            try:
                if not wildcard and source in observations:
                    observed = observations[source]
                    if isinstance(observed, (OSError, SubprocessError)):
                        groups[value] = observed
                        continue
                else:
                    observed = await self.target.query_files(source, root=remote_root)
                for matched in sorted(item["path"] for item in observed
                                      if item["status"] == "ok" and item["type"] == "file"):
                    destination = os.fspath(context._unmap_path(matched, remote_root)) if wildcard else local
                    if exclude_outputs and run.files.output_excluded(matched, remote=True):
                        continue
                    # Retain exact historical file identities. A wildcard is
                    # expanded in the persisted mapped namespace, not today's alias.
                    # Resolve the parent, but never follow or replace a final
                    # symlink at the destination (including a dangling one).
                    target = _destination_path(destination)
                    pair = FileEntry(local_path=target, remote_path=matched)
                    previous = pairs.setdefault(target, pair)
                    if previous.remote_path != matched:
                        raise ValueError(f"Different historical sources map to {target}")
            except (OSError, SubprocessError) as exc:
                groups[value] = exc
            else:
                groups[value] = tuple(pairs.values())
        return groups

    async def download_result_file(self, entry, *, expected_digest=None):
        """Restore one file, verifying its recorded digest before publication."""
        target = entry.local_path
        if os.path.lexists(target):
            raise FileExistsError(f"Historical file was not retrieved: {target} already exists")

        def verify(temporary):
            if file_digest(temporary) != expected_digest:
                raise OSError(f"Historical result files have been overwritten: {target}")

        await self.target.get_file(
            entry.remote_path, target,
            verify=verify if expected_digest is not None else None,
            overwrite=False,
        )

    async def _remote_cleanup(self, run, paths, *, expected=None):
        """Operate on declared remote files, including TAUDIR outside the run directory."""
        self._validate_target(run)
        if not self.target.transfers_files(shared_filesystem=run.files.shared_filesystem):
            raise ValueError("Remote-file cleanup requires a separate target filesystem")
        paths = tuple(paths)
        if not paths:
            return ()
        selected = set(paths)
        declared = {}
        for entry in run.files.entries:
            if entry.remote_path is None or entry.remote_path not in selected or run.files.is_pattern(entry):
                continue
            previous = declared.setdefault(entry.remote_path, entry.kind)
            if previous != entry.kind:
                raise ValueError(f"Contradictory declared kinds for {entry.remote_path}")
        if selected != declared.keys() or len(paths) != len(selected):
            raise ValueError("Only distinct, declared remote manifest paths may be inspected or deleted")
        # Authorization uses the persisted names. Only the target resolves
        # those names to filesystem paths; confirmation keys remain unchanged.
        replies = await asyncio.wait_for(
            self.target.call(
                Operation.standalone(remote_file_cleanup),
                paths, expected=expected, kinds=declared,
            ),
            timeout=45 if expected is not None else 15,
        )
        return tuple(replies)

    def inspect_remote_files(self, run, paths):
        """Retrieve exact remote file identities for a deletion confirmation."""
        return _run_sync(self._remote_cleanup(run, paths))

    def delete_remote_files(self, run, expected):
        """Delete explicitly approved files, reporting per-file failures."""
        return _run_sync(self._remote_cleanup(run, tuple(expected), expected=expected))
