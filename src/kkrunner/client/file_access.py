"""Backend-independent snapshots, retrieval and cleanup on a filesystem target."""

import os
import posixpath
import stat
from itertools import chain
from pathlib import Path
from subprocess import SubprocessError

from kkrunner.files.paths import directory_entry_path, relative_local_path
from kkrunner.targets.contracts import Operation
from kkrunner.files.versions import FileVersion, FileVersionCaptureError
from kkrunner.files.queries import remote_file_cleanup
from kkrunner.files.snapshots import snapshot_request
from kkrunner.files import transport
from kkrunner.support.durability import directory_barrier_paths, sync_file_data, fsync_directory


def plan_result_downloads(mapping, files, version_at=None, *, overwrite=False):
    """Resolve and group literal destinations before any transfer or reservation."""
    if mapping is None:
        raise ValueError("Remote file access requires a committed file mapping")
    mapping.validate()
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
        except (OSError, SubprocessError) as exc:
            errors[path] = exc
            continue
        previous, digest, aliases = transfers.get(destination, (remote, None, []))
        if previous != remote:
            raise ValueError(f"Different result sources map to {destination}")
        for key in (path, destination):
            version = version_at(key) if version_at is not None else None
            if version is None or version.digest is None:
                continue
            if digest is not None and digest != version.digest:
                raise ValueError(f"Conflicting result versions map to {destination}")
            digest = version.digest
        aliases.append(path)
        transfers[destination] = remote, digest, aliases
    return transfers, errors


def download_result_files(target, transfers, *, source_directory, destination_directory,
                          overwrite, mark, digest=True, best_effort=False, sync=False,
                          directories=(), existing=None):
    """Publish verified new transfers and explicitly retried local members."""
    if not transfers and not directories and not existing:
        return
    existing = existing or {}
    received = {}
    expected_digests = {path: expected for path, (_, expected, _) in transfers.items()
                        if expected is not None}
    error = batch_error = directory_error = None
    try:
        for path, previous in existing.items():
            try:
                # A failed publication may already have installed its bytes.
                # Reuse the captured digest, never establish a new baseline.
                Path(directory_entry_path(path)).relative_to(destination_directory)
                if previous.digest is None or not stat.S_ISREG(os.lstat(path).st_mode):
                    raise FileVersionCaptureError(f"Cannot verify historical file: {path}")
                current = FileVersion.capture(previous, require_digest=True)
                if current.digest != previous.digest:
                    raise FileVersionCaptureError(f"Historical result files have been overwritten: {path}")
                received[path] = current
            except (OSError, ValueError) as exc:
                received[path] = str(exc)
        if transfers:
            transport.get_files(
                target, [(remote, path) for path, (remote, _, _) in transfers.items()],
                source_directory=source_directory, destination_directory=destination_directory,
                results=received, digest=digest, overwrite=overwrite,
                expected_digests=expected_digests, best_effort=best_effort,
            )
    except (OSError, SubprocessError, RuntimeError) as exc:
        if not best_effort:
            raise
        batch_error = str(exc)
    finally:
        if sync:
            # The batch has published its completed receipts. Synchronize their
            # verified identities, then each affected parent, before reporting
            # availability. A failed barrier affects only its own receipts.
            parents = dict.fromkeys(parent for directory in directories
                                    for parent in directory_barrier_paths(directory, destination_directory))
            for destination, receipt in received.items():
                if not isinstance(receipt, FileVersion):
                    continue
                try:
                    if receipt.fingerprint is None:
                        raise FileVersionCaptureError(f"Missing publication fingerprint: {destination}")
                    sync_file_data(destination, receipt.fingerprint)
                except (OSError, ValueError) as exc:
                    received[destination] = str(exc)
                else:
                    parents.update(dict.fromkeys(directory_barrier_paths(
                        os.path.dirname(destination), destination_directory)))
            for parent in sorted(parents, key=lambda path: (-len(Path(path).parts), path)):
                try:
                    fsync_directory(parent)
                except OSError as exc:
                    parents[parent] = str(exc)
            for destination, receipt in received.items():
                if isinstance(receipt, FileVersion):
                    failure = next((parents[parent] for parent in directory_barrier_paths(
                        os.path.dirname(destination), destination_directory) if parents[parent] is not None), None)
                    if failure is not None:
                        received[destination] = failure
            # A directory is itself captured membership, not a file receipt.
            # Keep the original membership and report an unconfirmed barrier
            # after publishing independently successful regular files.
        for directory in directories:
            failure = next((parents[parent] for parent in directory_barrier_paths(
                directory, destination_directory) if parents[parent] is not None), None) if sync else None
            mark(directory, "failed" if failure is not None else "available", failure)
            if directory_error is None:
                directory_error = failure
        for destination, aliases in chain(((path, (path,)) for path in existing),
                                          ((path, aliases) for path, (_, _, aliases) in transfers.items())):
            if destination not in received and batch_error is None:
                continue
            result = received.get(destination, batch_error)
            for path in aliases:
                try:
                    if isinstance(result, FileVersion):
                        mark(path, "available", version=result)
                    else:
                        mark(path, "failed", result)
                        if not best_effort and error is None:
                            error = OSError(result)
                except FileVersionCaptureError as exc:
                    mark(path, "failed", str(exc))
                    if not best_effort and error is None:
                        error = exc
    if error is not None and not best_effort:
        raise error
    if directory_error is not None:
        raise OSError(directory_error)


def snapshot_file(run, file, *, destination=None):
    """Read or copy a declared file using the recorded filesystem target."""
    execution, files = run.execution, run.files
    if execution is None or (execution.backend_id is None and files.outputs.captured_at is None):
        raise RuntimeError("Run has not been submitted and has no captured artifacts")
    target = execution.target
    local = target.is_local or files.shared_filesystem
    if not local and not target.available:
        raise ValueError("Unsupported transport; only local history is available")
    path, entry, destination = snapshot_request(files, execution.directory.local, file, destination)
    mapping = files.mapping
    source_root = None
    if mapping is not None:
        mapping.validate()
        if local:
            root = Path(mapping.local_root)
            path = root / relative_local_path(path, root)
        else:
            source_root = mapping.remote_root
            path = mapping.map_local(path, recorded=entry.remote_path if entry.local_path == path else None)
            if not posixpath.isabs(path):
                raise ValueError(f"Remote snapshot path must be absolute: {path}")
    elif not local:
        raise ValueError("Remote file access requires a committed file mapping")
    return transport.snapshot_file(
        target, path, destination=destination, source_directory=source_root,
        shared_filesystem=files.shared_filesystem,
    )


def _remote_cleanup(run, paths, *, expected=None):
    """Operate on declared remote files, including TAUDIR outside the run directory."""
    target = run.execution.target
    if not transport.requires_file_transfer(target, shared_filesystem=run.files.shared_filesystem):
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
    return tuple(target.call(
        Operation.standalone(remote_file_cleanup),
        paths, expected=expected, kinds=declared,
        rpc_timeout=45 if expected is not None else 15,
    ))


def inspect_remote_files(run, paths):
    """Retrieve exact remote file identities for a deletion confirmation."""
    return _remote_cleanup(run, paths)


def delete_remote_files(run, expected):
    """Delete approved files, reporting per-file failures.

    A transport timeout does not establish whether the remote deletion
    occurred. Inspect the paths again before making another request.
    """
    return _remote_cleanup(run, expected, expected=expected)
