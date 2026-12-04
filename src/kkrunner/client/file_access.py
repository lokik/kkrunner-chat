"""Backend-independent snapshots, retrieval and cleanup on a filesystem target."""

import os
from pathlib import Path
from subprocess import SubprocessError

from kkrunner.files.paths import discovered_paths, relative_local_path
from kkrunner.targets.contracts import Operation
from kkrunner.files.versions import FileVersion
from kkrunner.files.queries import remote_file_cleanup, ensure_directories
from kkrunner.files.snapshots import snapshot_request
from kkrunner.files import transport


def transfer_selected_files(target, mapping, transfers, members, *, overwrite, mark,
                            upload=False, sync=False, selected=None):
    """Execute exact selected transfers in either direction and publish their receipts."""
    selected = tuple(transfers if selected is None else selected)
    directories = [path for path in selected if members[transfers[path][0]].kind == "directory"]
    if directories:
        options = dict(root=mapping.remote_root if upload else mapping.local_root, best_effort=not upload)
        results = (target.call(Operation.standalone(ensure_directories), directories, **options)
                   if upload else ensure_directories(directories, **options))
        for path, present in results.items():
            if upload and isinstance(present, str):
                raise OSError(present)
            mark(transfers[path], "failed" if isinstance(present, str) else "available",
                 present if isinstance(present, str) else None)
    selected = [path for path in selected if members[transfers[path][0]].kind == "file"]
    if not selected:
        return
    pairs = ((os.path.realpath(member.local_path) if upload else member.remote_path,
              path, member.version if member.version is not None else False)
             for path in selected for member in (members[transfers[path][0]],))
    if upload:
        received = transport.put_files(target, pairs, source_directory=mapping.local_root,
                                       destination_directory=mapping.remote_root, overwrite=overwrite)
        for destination, version in received.items():
            mark(transfers[destination], "available", version=version)
        return
    received = {}
    batch_error = None
    try:
        transport.get_files(target, pairs, source_directory=mapping.remote_root, destination_directory=mapping.local_root,
                            results=received, overwrite=overwrite, best_effort=True, sync=sync)
    except (OSError, SubprocessError, RuntimeError) as exc:
        batch_error = str(exc)
    finally:
        for destination in selected:
            result = received.get(destination, batch_error or "File transfer returned no receipt")
            version = result if isinstance(result, FileVersion) else None
            state, message = ("available", None) if version is not None else ("failed", result)
            if version is None:
                mark(transfers[destination], state, message)
            else:
                mark(transfers[destination], state, message, version=version)


def snapshot_file(run, file, *, destination=None):
    """Read or copy a declared file using the recorded filesystem target."""
    execution, files = run.execution, run.files
    if execution is None or (execution.backend_id is None and files.outputs.captured_at is None):
        raise RuntimeError("Run has not been submitted and has no captured files")
    target = execution.target
    local = target.is_local or files.shared_filesystem
    if not local and not target.available:
        raise ValueError("Unsupported transport; only local history is available")
    path, entry, destination = snapshot_request(files, execution.directory.local, file, destination)
    mapping = files.mapping
    source_root = None
    if mapping is not None:
        mapping.check_local_root()
        if local:
            path = Path(mapping.local_root) / relative_local_path(path, mapping.local_root)
        elif entry.remote_path is not None and (entry.local_path == path or entry.kind == "tree"):
            relative_local_path(path, mapping.local_root)
            path = discovered_paths(entry, path, map_other=mapping.map_local)[1] if entry.kind == "tree" else entry.remote_path
        else:
            path = mapping.map_local(path)
        source_root = None if local else mapping.remote_root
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


def _remote_cleanup(run, expected=None):
    """Operate on declared remote files, including TAUDIR outside the run directory."""
    target = run.execution.target
    if not transport.requires_file_transfer(target, shared_filesystem=run.files.shared_filesystem):
        raise ValueError("Remote-file cleanup requires a separate target filesystem")
    declared = deletion_candidates(run.files, remote=True, selected=expected)
    if expected is not None and declared.keys() != expected.keys():
        raise ValueError("Only declared remote manifest paths may be deleted")
    if not declared:
        return ()
    # Authorization uses the persisted names. Only the target resolves
    # those names to filesystem paths; confirmation keys remain unchanged.
    return tuple(target.call(
        Operation.standalone(remote_file_cleanup),
        declared, expected=expected,
        rpc_timeout=45 if expected is not None else 15,
    ))


def inspect_remote_files(run):
    """Review all declared remote files."""
    return _remote_cleanup(run)


def delete_remote_files(run, expected):
    """Delete approved files, reporting per-file failures.

    A transport timeout does not establish whether the remote deletion
    occurred. Inspect the paths again before making another request.
    """
    return _remote_cleanup(run, expected)
