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


def plan_result_downloads(mapping, files, version_at=None, *, overwrite=False, existing=()):
    """Group destinations; a None source denotes verification of existing contents."""
    if mapping is None:
        raise ValueError("Remote file access requires a committed file mapping")
    mapping.validate()
    remote_root = mapping.remote_root
    transfers, errors = {}, {}
    for path, recorded in chain(files.items(), ((path, None) for path in existing)):
        try:
            local = os.path.abspath(os.fspath(path))
            destination = directory_entry_path(local)
            if path in existing:
                Path(destination).relative_to(mapping.local_root)
                remote = None
            elif overwrite and recorded is not None:
                # Normal collection replaces the final entry, not its symlink target.
                Path(destination).relative_to(mapping.local_root)
                remote = recorded
            else:
                remote = mapping.map_local(local, recorded=recorded)
            if remote is not None:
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
                          overwrite, mark, digest=True, best_effort=False):
    """Publish verified receipts for one destination plan."""
    if not transfers:
        return
    received, expected_digests, pairs = {}, {}, []
    error = batch_error = None
    try:
        for path, (remote, expected, _) in transfers.items():
            if remote is not None:
                pairs.append((remote, path))
                if expected is not None:
                    expected_digests[path] = expected
                continue
            try:
                if (directory_entry_path(path) != path or expected is None
                        or not stat.S_ISREG(os.lstat(path).st_mode)):
                    raise FileVersionCaptureError(f"Cannot verify historical file: {path}")
                current = FileVersion.capture(path, require_digest=True)
                if current.digest != expected:
                    raise FileVersionCaptureError(f"Historical result files have been overwritten: {path}")
                received[path] = current
            except (OSError, ValueError) as exc:
                received[path] = str(exc)
        if pairs:
            transport.get_files(
                target, pairs,
                source_directory=source_directory, destination_directory=destination_directory,
                results=received, digest=digest, overwrite=overwrite,
                expected_digests=expected_digests, best_effort=best_effort,
            )
    except (OSError, SubprocessError, RuntimeError) as exc:
        if not best_effort:
            raise
        batch_error = str(exc)
    finally:
        for destination, (_, _, aliases) in transfers.items():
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


def deletion_candidates(files, *, remote=False, selected=None):
    """Return exact declared deletion names and kinds, without expanding patterns.

    Keep remote confirmation keys as recorded: normalizing them here could
    hide parent traversal or change the names authorized by the caller.
    A selected subset is validated independently of unrelated declarations.
    """
    declared = {}
    for entry in files.namespace_entries():
        path = entry.remote_path if remote else entry.local_path
        if path is None or entry.is_pattern() or (selected is not None and path not in selected):
            continue
        kind = "directory" if entry.kind == "tree" else entry.kind
        if declared.setdefault(path, kind) != kind:
            raise ValueError(f"Contradictory declared kinds for {path}")
    return declared


def _remote_cleanup(run, paths, *, expected=None):
    """Operate on declared remote files, including TAUDIR outside the run directory."""
    target = run.execution.target
    if not transport.requires_file_transfer(target, shared_filesystem=run.files.shared_filesystem):
        raise ValueError("Remote-file cleanup requires a separate target filesystem")
    paths = tuple(paths)
    if not paths:
        return ()
    selected = set(paths)
    declared = deletion_candidates(run.files, remote=True, selected=selected)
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
