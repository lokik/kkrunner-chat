"""File versions, snapshots and verified retrieval for tracked runs.

Operations use an explicitly resolved record and its target, under the
caller's file ownership.
"""

from __future__ import annotations

import os
from pathlib import Path
import stat
from subprocess import SubprocessError

from kkrunner.client import backend_execution
from kkrunner.client.file_access import download_result_files, plan_result_downloads
from kkrunner.files.transport import requires_file_transfer
from kkrunner.files.queries import ensure_directories
from kkrunner.files.fingerprints import FileFingerprint
from kkrunner.files.paths import directory_entry_path
from kkrunner.files.versions import FileState, FileVersion, FileVersionCaptureError, directory_state
from kkrunner.execution import FailurePhase, NO_EXECUTION_FAILURES, RunFileState
from kkrunner.runs.conflicts import FileReference, FileReservation, filesystem_namespace


def acknowledge_receipt(record):
    """Best-effort final ACK once the client no longer needs the native receipt."""
    if not record.state.is_terminal or record.file_failure_phase == FailurePhase.DOWNLOAD:
        return False
    if not record.file_state.is_terminal and not (
        record.file_state in (RunFileState.READY, RunFileState.POSTPROCESSING)
        and record.files.outputs.captured_at is not None
    ):
        return False
    try:
        return backend_execution.acknowledge_native(record.execution)
    except (OSError, SubprocessError, RuntimeError, ValueError):
        return False


def _historical_files(files, *, include_outputs=True):
    """Select literal restoration requests and their recorded content evidence."""
    captured = files.outputs.captured_at is not None
    restore_captured = captured and include_outputs
    paths, versions, result_paths, directories = {}, {}, {}, []
    for entry in files.versioned_entries():
        versions.setdefault(entry.local_path, entry.version)
    for entry in files.input_members:
        if entry.version is not None:
            paths.setdefault(entry.local_path, (entry, False))
    if not captured and not paths:
        paths.update((entry.local_path, (entry, True))
                     for entry in files.inputs if entry.kind == "file" and entry.local_path is not None)

    outputs = (entry for entry in files.outputs.entries if entry.local_path is not None)
    if restore_captured:
        outputs = sorted(outputs, key=lambda entry: Path(entry.local_path))
    for entry in outputs:
        path = entry.local_path
        unconfirmed = entry.availability_state in ("pending", "failed")
        if entry.kind == "file":
            result_paths[path] = restore_captured and unconfirmed
            if include_outputs and (not captured or entry.version is not None):
                paths[path] = entry, not captured
        elif entry.kind == "directory" and restore_captured and (
                unconfirmed or entry.availability_state == "available"
                and directory_state(path) is FileState.MISSING):
            directories.append(path)

    requests = []
    for path, (entry, declared) in paths.items():
        try:
            info = os.stat(path)
        except OSError as exc:
            missing = declared or isinstance(exc, FileNotFoundError)
        else:
            missing = declared and not stat.S_ISREG(info.st_mode)
        if missing or (result_paths.get(path) and (version := versions.get(path)) is not None and version.digest is not None):
            requests.append((entry, not missing))
    result_paths.update((entry.local_path, False) for entry in files.outputs.caches if entry.kind == "file")
    return requests, versions, result_paths, directories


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
    include_outputs = (record.failure_phase not in NO_EXECUTION_FAILURES
                       and record.file_failure_phase != FailurePhase.DISCOVERY)
    requests, versions, result_paths, directories = _historical_files(
        record.files, include_outputs=include_outputs,
    )
    if not requests and not directories:
        return record

    # Each destination has one transfer, one agreed digest and all its
    # requested aliases. Reserve all mapped requests before attempting I/O
    # on their remote sources, including sources that may have disappeared.
    try:
        mapping = record.files.mapping
        if mapping is None:
            raise ValueError("Remote file access requires a committed file mapping")
        mapping.check_local_root()
        transfers, errors = plan_result_downloads(mapping, requests, versions.get)
    except (OSError, SubprocessError) as exc:
        if directories:
            raise
        transfers, errors = {}, dict.fromkeys((entry.local_path for entry, _ in requests), exc)
    for path in directories:
        Path(path).relative_to(mapping.local_root)
    updates = {path: {"availability": ("failed", str(error))}
               for path, error in errors.items() if path in result_paths}

    def mark(members, state, message=None, *, version=None):
        facts = {"availability": (state, message)}
        updates.update((member.local_path, facts) for member in members if member.local_path in result_paths)

    reservation = FileReservation(
        local=(frozenset(FileReference(path) for path, (remote, _, _) in transfers.items() if remote is None),
               frozenset(FileReference(path) for path, (remote, _, _) in transfers.items() if remote is not None) |
               frozenset(FileReference(path, directory=True) for path in directories)),
        target=(frozenset(FileReference(remote) for remote, _, _ in transfers.values() if remote is not None), frozenset()),
        namespace=filesystem_namespace(record),
    )
    with reserve(reservation, owner=record.store):
        try:
            # Restore only recorded literal directories; never walk the target.
            for path in directories:
                try:
                    ensure_directories((path,), root=mapping.local_root)
                except (OSError, ValueError) as exc:
                    updates[path] = {"availability": ("failed", str(exc))}
                else:
                    updates[path] = {"availability": ("available", None)}
            for path in [path for path, (remote, _, _) in transfers.items() if remote is None]:
                _, expected, aliases = transfers.pop(path)
                try:
                    if directory_entry_path(path) != path or expected is None:
                        raise FileVersionCaptureError(f"Cannot verify historical file: {path}")
                    FileVersion.capture(path, expected=FileVersion(None, expected),
                                        fingerprint=FileFingerprint.from_stat(os.lstat(path)))
                except (OSError, ValueError) as exc:
                    mark(aliases, "failed", str(exc))
                else:
                    mark(aliases, "available")
            download_result_files(
                record.execution.target, transfers,
                source_directory=mapping.remote_root,
                destination_directory=mapping.local_root,
                overwrite=False, best_effort=True, digest=False, mark=mark,
            )
        finally:
            # Commit confirmed publications before releasing file ownership,
            # even if a later member interrupted the transfer.
            record = record.publish_restored_files(updates)
        return record
