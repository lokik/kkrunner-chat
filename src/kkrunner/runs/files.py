"""File versions, snapshots and verified retrieval for tracked runs.

Operations use an explicitly resolved record and its target, under the
caller's file ownership.
"""

from __future__ import annotations

import os
import posixpath
from dataclasses import replace
from pathlib import Path
import stat
from subprocess import SubprocessError

from kkrunner.client import backend_execution
from kkrunner.client.file_access import transfer_selected_files
from kkrunner.files.transport import requires_file_transfer
from kkrunner.files.fingerprints import FileFingerprint
from kkrunner.files.paths import directory_entry_path, relative_local_path
from kkrunner.files.versions import FileState, FileVersion, FileVersionCaptureError, directory_state
from kkrunner.execution import FailurePhase, RunFileState
from kkrunner.runs.conflicts import FileReference, FileReservation, filesystem_namespace


def acknowledge_receipt(record):
    """Best-effort final ACK once the client no longer needs the native receipt."""
    if (not record.state.is_terminal or record.file_failure_phase == FailurePhase.DOWNLOAD
            or record.files.outputs.pending_downloads):
        return False
    if not record.file_state.is_terminal and not (
        record.file_state in (RunFileState.READY, RunFileState.POSTPROCESSING)
        and record.files.outputs.settled
    ):
        return False
    try:
        return backend_execution.acknowledge_native(record.execution)
    except (OSError, SubprocessError, RuntimeError, ValueError):
        return False


def _historical_files(files, *, include_outputs):
    """Select concrete recorded members and local verification, not new sources."""
    captured = files.outputs.captured_at is not None
    pending = {name for _, names in files.outputs.pending_downloads for name in names}
    versions = {}
    for entry in files.versioned_entries():
        versions.setdefault(entry.local_path, entry.version)

    members = {entry.local_path: entry for entry in files.inputs
               if entry.version is not None and entry.version.digest is not None}
    fallback = not captured and not members
    if fallback:
        members.update((entry.local_path, entry) for entry in files.inputs
                       if entry.kind == "file" and entry.local_path is not None)

    results = {entry.local_path: entry for entry in (*files.outputs.entries, *files.outputs.caches)
               if entry.local_path is not None and entry.kind in ("file", "directory")
               and entry.local_path not in pending}
    outputs = files.outputs.entries
    if captured and include_outputs:
        outputs = sorted(outputs, key=lambda entry: Path(entry.local_path or ""))
    for entry in outputs:
        path = entry.local_path
        if path in pending:
            members.pop(path, None)
        elif include_outputs and path is not None and (
                entry.kind == "file" and (entry.version is not None or not captured)
                or entry.kind == "directory" and captured and (
                    entry.availability_state in ("pending", "failed") or entry.availability_state == "available"
                    and directory_state(path) is FileState.MISSING)):
            members[path] = entry

    verify = set()
    for path, entry in tuple(members.items()):
        if entry.kind == "directory":
            continue
        result = results.get(path) is entry
        declared = not captured and (fallback or result)
        try:
            info = os.stat(path)
            missing = declared and not stat.S_ISREG(info.st_mode)
        except OSError as exc:
            missing = declared or isinstance(exc, FileNotFoundError)
        if not missing:
            version = versions.get(path)
            if captured and result and entry.availability_state in ("pending", "failed") and version is not None and version.digest is not None:
                verify.add(path)
            else:
                del members[path]
    return members, verify, versions, results


def retrieve_result_files(record, *, reserve):
    """Restore files of the current record under its caller's history ownership."""
    if record.is_active or not record.state.is_terminal:
        raise RuntimeError(f"Run {record.id} is not finished")

    if not requires_file_transfer(record.execution.target, shared_filesystem=record.files.shared_filesystem):
        return record  # There is no separate target copy to restore.
    if not record.execution.target.available:
        return record
    if record.execution.backend_id is None and record.files.outputs.captured_at is None:
        return record
    include_outputs = (record.failure_phase != FailurePhase.LAUNCH
                       and (record.file_failure_phase != FailurePhase.DISCOVERY
                            or record.files.outputs.captured_at is not None))
    requests, verify, versions, result_paths = _historical_files(record.files, include_outputs=include_outputs)
    if not requests:
        return record

    # Historical identities are content constraints, not remote inode identities.
    # Group exact destinations by the same rules as ordinary collection.
    mapping = record.files.mapping
    if mapping is None:
        raise ValueError("Remote file access requires a committed file mapping")
    transfers, updates = {}, {}
    try:
        mapping.check_local_root()
    except (OSError, SubprocessError) as exc:
        if any(entry.kind == "directory" for entry in requests.values()):
            raise
        return record.publish_restored_files({path: ("failed", str(exc)) for path in requests if path in result_paths})
    pending = dict(record.files.outputs.pending_downloads)
    for path, entry in requests.items():
        try:
            destination = directory_entry_path(path) if entry.kind == "file" else path
            if not Path(destination).is_relative_to(mapping.local_root):
                raise ValueError(f"Local path {destination} is outside mapped root {mapping.local_root}")
            if destination in pending:
                continue  # An alias cannot bypass ownership of an unfinished delivery.
            if entry.kind == "file":
                remote = None if path in verify else entry.remote_path
                if path not in verify:
                    if remote is None:
                        remote = os.fspath(mapping.map_local(destination, resolve=Path(destination).is_symlink()))
                    elif Path(destination).is_symlink():
                        relative_local_path(destination, mapping.local_root)
                if remote is not None and (remote == mapping.remote_root or
                                           posixpath.commonpath((mapping.remote_root, remote)) != mapping.remote_root):
                    raise ValueError(f"File {remote} is outside source root {mapping.remote_root}")
                entry = replace(entry, remote_path=remote, version=None)
        except (OSError, SubprocessError) as exc:
            if path in result_paths:
                updates[path] = ("failed", str(exc))
            continue
        requests[path] = entry
        aliases = transfers.setdefault(destination, [])
        if aliases:
            first = requests[aliases[0]]
            if first.cache_only != entry.cache_only:
                raise ValueError(f"Conflicting result roles: {destination}")
            if (first.kind, first.remote_path) != (entry.kind, entry.remote_path):
                raise ValueError(f"Different result sources map to {destination}")
        aliases.append(path)
        if entry.kind == "directory":
            continue
        first = aliases[0]
        identities = [version for version in (requests[first].version, versions.get(path), versions.get(destination))
                      if version is not None and version.digest is not None]
        if identities:
            if any(version != identities[0] for version in identities):
                raise ValueError(f"Conflicting result versions map to {destination}")
            requests[first] = replace(requests[first], version=identities[0])

    if not transfers:
        return record.publish_restored_files(updates)

    def mark(names, state, message=None, *, version=None):
        updates.update((name, (state, message)) for name in names if name in result_paths)

    verification = {path: transfers.pop(path) for path in tuple(transfers)
                    if transfers[path][0] in verify}
    reservation = FileReservation(
        local=(frozenset(map(FileReference, verification)),
               frozenset(FileReference(path, directory=requests[names[0]].kind == "directory")
                         for path, names in transfers.items())),
        target=(frozenset(FileReference(requests[names[0]].remote_path) for names in transfers.values()
                          if requests[names[0]].kind == "file"), frozenset()),
        namespace=filesystem_namespace(record),
    )
    with reserve(reservation, owner=record.store):
        try:
            for path, aliases in verification.items():
                expected = requests[aliases[0]].version
                try:
                    if directory_entry_path(path) != path or expected is None:
                        raise FileVersionCaptureError(f"Cannot verify historical file: {path}")
                    FileVersion.capture(path, expected=FileVersion(None, expected.digest),
                                        fingerprint=FileFingerprint.from_stat(os.lstat(path)))
                except (OSError, ValueError) as exc:
                    mark(aliases, "failed", str(exc))
                else:
                    mark(aliases, "available")
            transfer_selected_files(
                record.execution.target, mapping, transfers, requests,
                overwrite=False, mark=mark,
            )
        finally:
            # Commit confirmed publications before releasing file ownership,
            # even if a later member interrupted the transfer.
            record = record.publish_restored_files(updates)
        return record
