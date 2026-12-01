"""File versions, snapshots and verified retrieval for tracked runs.

Operations use an explicitly resolved record and its target. RunManager owns
history lookup and lifecycle transitions.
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
from kkrunner.files.versions import FileState, directory_state
from kkrunner.execution import FailurePhase, NO_EXECUTION_FAILURES, RunFileState, RunState
from kkrunner.runs.conflicts import FileReference, FileReservation, filesystem_namespace
from kkrunner.runs.records import _changed_record


def receipt_ready_to_acknowledge(run):
    """Retain receipts while output is pending or a download can be retried."""
    if not run.state.is_terminal:
        return False
    if not run.file_state.is_terminal and not (
        run.file_state in (RunFileState.READY, RunFileState.POSTPROCESSING)
        and run.files.outputs.captured_at is not None
    ):
        return False
    return run.file_failure_phase != FailurePhase.DOWNLOAD


def acknowledge_receipts(record, *, submission=False, result=False):
    """Reconcile eligible receipts on the calling thread, without a client loop."""
    execution = record.execution
    if execution.backend_id is None or not execution.available:
        return False
    if submission:
        try:
            backend_execution.acknowledge_native(execution, "acknowledge_submission")
        except (OSError, SubprocessError, RuntimeError):
            pass
    if result and receipt_ready_to_acknowledge(record):
        try:
            return backend_execution.acknowledge_native(execution, "acknowledge")
        except (OSError, SubprocessError, RuntimeError, ValueError):
            return False
    return False


def _historical_files(files, *, include_outputs=True):
    """Select literal sources and content evidence without expanding declarations."""
    captured = files.outputs.captured_at is not None
    paths, versions = {}, {}

    materialized = files.inputs_materialized
    for entry in files.inputs:
        if (version := entry.version) is not None:
            paths.setdefault(entry.local_path, (entry.remote_path, False))
            if materialized:
                versions.setdefault(entry.local_path, version)
    if not captured and not paths:
        paths.update((entry.local_path, (entry.remote_path, True))
                     for entry in files.inputs if entry.kind == "file" and entry.local_path is not None)

    outputs = (entry for entry in files.outputs.collected()
               if entry.kind == "file" and entry.local_path is not None)
    if captured and include_outputs:
        # Preserve historical transfer order without a second pathname map.
        outputs = sorted(outputs, key=lambda entry: Path(entry.local_path))
    for entry in outputs:
        path = entry.local_path
        if entry.version is not None:
            # Even excluded outputs can provide the final identity of an input.
            versions[path] = entry.version
        if include_outputs and (not captured or entry.version is not None):
            paths[path] = entry.remote_path, not captured

    missing = {}
    for path, (remote, declared) in paths.items():
        try:
            info = os.stat(path)
        except FileNotFoundError:
            missing[path] = remote
        except OSError:
            if declared:
                missing[path] = remote
        else:
            if declared and not stat.S_ISREG(info.st_mode):
                missing[path] = remote

    result_paths = {
        entry.local_path for _, entries in files.outputs.result_groups()
        for entry in entries if entry.kind == "file" and entry.local_path in missing
    } if missing else set()
    return missing, versions, result_paths


def _update_file_availabilities(record, updates):
    if not updates:
        return record

    def update(latest):
        if latest.is_active and latest.files.outputs.captured_at is None:
            raise RuntimeError("Uncaptured file progress belongs to the collection owner")
        files = latest.files.with_outputs(latest.files.outputs.publish_results(updates))
        return _changed_record(latest, files=files)

    return record.update(update)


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
    missing, versions, result_paths = _historical_files(record.files, include_outputs=include_outputs)
    # Retry interrupted or failed captured files with recorded content
    # identity. Ordinary existing files are untouched.
    captured = record.files.outputs.captured_at is not None and include_outputs
    existing = {entry.local_path
                for entry in record.files.outputs.collected()
                if entry.kind == "file" and entry.availability_state in ("pending", "failed")
                and entry.local_path in versions and entry.local_path not in missing
                and versions[entry.local_path].digest is not None} if captured else set()
    result_paths.update(existing)
    # Captured directory membership is itself the recorded evidence.
    directories = dict.fromkeys(
        entry.local_path for entry in record.files.outputs.collected()
        if entry.kind == "directory" and entry.local_path is not None
        and (entry.availability_state in ("pending", "failed") or
             entry.availability_state == "available" and directory_state(entry.local_path) is FileState.MISSING)
    ) if captured else {}
    result_paths.update(directories)
    if not missing and not directories and not existing:
        return record

    # Each destination has one transfer, one agreed digest and all its
    # requested aliases. Reserve all mapped requests before attempting I/O
    # on their remote sources, including sources that may have disappeared.
    try:
        transfers, errors = plan_result_downloads(record.files.mapping, missing, versions.get,
                                                  existing=existing)
    except (OSError, SubprocessError) as exc:
        transfers, errors = {}, dict.fromkeys((*missing, *existing), exc)
    if directories:
        mapping = record.files.mapping
        if mapping is None:
            raise ValueError("Remote file access requires a committed file mapping")
        mapping.validate()
        for path in directories:
            Path(path).relative_to(mapping.local_root)
    updates = {path: {"availability": ("failed", str(error))}
               for path, error in errors.items() if path in result_paths}

    def mark(path, state, message=None, *, version=None):
        if path in result_paths:
            updates[path] = {"availability": (state, message)}

    reservation = FileReservation(
        local=(frozenset(FileReference(path) for path, (remote, _, _) in transfers.items() if remote is None),
               frozenset(FileReference(path) for path, (remote, _, _) in transfers.items() if remote is not None) |
               frozenset(FileReference(path, directory=True) for path in directories)),
        target=(frozenset(FileReference(remote) for remote, _, _ in transfers.values() if remote is not None), frozenset()),
        namespace=filesystem_namespace(record),
    )
    with reserve(reservation, owner=record.store):
        if captured and record.durable:
            # Commit the selected restoration intent before creating anything.
            # A crash after publication must not make an existing name look
            # like a completed restoration on the next attempt.
            pending = {path: {"availability": ("pending", None)}
                       for path in (*directories, *(alias for _, digest, aliases in transfers.values()
                                                    if digest is not None for alias in aliases))
                       if path in result_paths}
            record = _update_file_availabilities(record, pending)
        try:
            # Restore only recorded literal directories; never walk the target.
            restored = []
            for path in directories:
                try:
                    ensure_directories((path,), root=record.files.mapping.local_root)
                except (OSError, ValueError) as exc:
                    mark(path, "failed", str(exc))
                    continue
                restored.append(path)
            if transfers or restored:
                download_result_files(
                    record.execution.target, transfers,
                    source_directory=record.files.mapping.remote_root,
                    destination_directory=Path(record.files.mapping.local_root),
                    overwrite=False, best_effort=True, digest=False, mark=mark,
                    sync=record.durable, directories=restored,
                )
        finally:
            # Commit confirmed publications before releasing file ownership,
            # even if a later member interrupted the transfer.
            record = _update_file_availabilities(record, updates)
        return record
