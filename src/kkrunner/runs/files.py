"""File versions, snapshots and verified retrieval for tracked runs.

Operations use an explicitly resolved record and its target. RunManager owns
history lookup and lifecycle transitions.
"""

from __future__ import annotations

import os
from pathlib import Path
import stat
from subprocess import SubprocessError

from kkrunner.client.backend_execution import receipt_identity
from kkrunner.client.file_access import download_result_files, plan_result_downloads
from kkrunner.files.manifest import InputFiles
from kkrunner.files.transport import requires_file_transfer
from kkrunner.execution import FailurePhase, NO_EXECUTION_FAILURES, RunFileState, RunState
from kkrunner.runs.records import _changed_record


def receipt_ready_to_acknowledge(run):
    """Retain receipts while output is pending or a download can be retried."""
    if not run.state.is_terminal:
        return False
    if not run.file_state.is_terminal and not (
        run.file_state in (RunFileState.READY, RunFileState.POSTPROCESSING)
        and run.files.captured_at is not None
    ):
        return False
    return run.file_failure_phase != FailurePhase.DOWNLOAD


def acknowledge_receipts(record, *, submission=False, result=False, client=None, client_for=None):
    """Reconcile eligible receipts on the calling thread, without a client loop."""
    execution = record.execution
    if execution.backend_id is None or not execution.available:
        return False
    submission = submission and receipt_identity(execution, "acknowledge_submission") is not None
    result = (result and receipt_identity(execution, "acknowledge") is not None
              and receipt_ready_to_acknowledge(record))
    if not (submission or result):
        return False
    try:
        if client is None:
            client = client_for(record)
    except (OSError, SubprocessError, RuntimeError):
        return False
    except ValueError:
        if submission:
            raise
        return False
    if client is None:
        return False
    if submission:
        try:
            client.acknowledge_submission(execution)
        except (OSError, SubprocessError, RuntimeError):
            pass
    if result:
        try:
            return client.acknowledge(execution)
        except (OSError, SubprocessError, RuntimeError, ValueError):
            return False
    return False


def _historical_files(files, *, include_outputs=True):
    """Select literal sources and content evidence without expanding declarations."""
    captured = files.captured_at is not None
    paths, versions = {}, {}

    materialized = isinstance(files.inputs, InputFiles)
    for entry in files.inputs:
        if (version := entry.version) is not None:
            paths.setdefault(entry.local_path, (entry.remote_path, False))
            if materialized:
                versions.setdefault(entry.local_path, version)
    if not captured and not paths:
        paths.update((entry.local_path, (entry.remote_path, True))
                     for entry in files.inputs if entry.kind == "file" and entry.local_path is not None)

    recorded_outputs = {}
    result_paths = set()
    for entry in files.outputs.collected():
        if entry.kind == "file" and entry.local_path is not None:
            result_paths.add(entry.local_path)
            if include_outputs and not captured:
                paths[entry.local_path] = entry.remote_path, True
        if (version := entry.version) is not None:
            # Even excluded outputs can provide the final identity of an input.
            versions[entry.local_path] = version
            if include_outputs and captured:
                recorded_outputs[entry.local_path] = entry.remote_path
    paths.update((path, (recorded_outputs[path], False))
                 for path in sorted(recorded_outputs, key=Path))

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

    if missing:
        result_paths.intersection_update(missing)
        result_paths.update(entry.local_path for entry in files.outputs.caches
                            if entry.collect and entry.kind == "file" and entry.local_path in missing)
    return missing, versions, result_paths


def _update_file_availabilities(record, updates):
    if not updates:
        return record

    def update(latest):
        if latest.is_active and latest.files.captured_at is None:
            raise RuntimeError("Uncaptured file progress belongs to the collection owner")
        files = latest.files.publish_results(availability=updates)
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
    if record.execution.backend_id is None and record.files.captured_at is None:
        return record
    missing, versions, result_paths = _historical_files(
        record.files, include_outputs=(record.failure_phase not in NO_EXECUTION_FAILURES
                                       and record.file_failure_phase != FailurePhase.DISCOVERY),
    )
    if not missing:
        return record

    # Each destination has one transfer, one agreed digest and all its
    # requested aliases. Reserve all mapped requests before attempting I/O
    # on their remote sources, including sources that may have disappeared.
    try:
        transfers, errors = plan_result_downloads(record.files.mapping, missing, versions)
    except (OSError, SubprocessError) as exc:
        transfers, errors = {}, dict.fromkeys(missing, exc)
    updates = {path: ("failed", str(error))
               for path, error in errors.items() if path in result_paths}

    def mark(path, state, message=None, *, version=None):
        if path in result_paths:
            updates[path] = state, message

    from contextlib import nullcontext
    scope = (reserve(record, transfers.keys(), (remote for remote, _, _ in transfers.values()))
             if transfers else nullcontext())
    with scope:
        try:
            if transfers:
                download_result_files(
                    record.execution.target, transfers,
                    source_directory=record.files.mapping.remote_root,
                    destination_directory=Path(record.files.mapping.local_root),
                    overwrite=False, best_effort=True, mark=mark,
                )
        finally:
            # Commit confirmed publications before releasing file ownership,
            # even if a later member interrupted the transfer.
            record = _update_file_availabilities(record, updates)
        return record
