"""File versions, snapshots and verified retrieval for tracked runs.

Operations use an explicitly resolved record and its target. RunManager owns
history lookup and lifecycle transitions.
"""

from __future__ import annotations

import os
from dataclasses import replace
from datetime import datetime, timezone
from subprocess import SubprocessError

from kkrunner.client.file_access import FileAccess
from kkrunner.files.manifest import FileAvailabilityState, FileEntry
from kkrunner.execution import FailurePhase, NO_EXECUTION_FAILURES, RunFileState, RunState


def receipt_ready_to_acknowledge(run):
    """Retain receipts while output is pending or a download can be retried."""
    if not run.state.is_terminal:
        return False
    if not run.file_state.is_terminal and not (
        run.file_state in (RunFileState.READY, RunFileState.POSTPROCESSING)
        and run.files.captured_at is not None
    ):
        return False
    return run.file_failure_phase != FailurePhase.DOWNLOAD or run.files.remote_patterns_resolved is False


def _missing_result_files(result_files, *, include_outputs=True):
    # Submission captures inputs independently of terminal output capture.
    # Historical restoration consumes concrete identities only. Pattern
    # discovery belongs to staging and result collection, not retrieval.
    captured = result_files.captured_at is not None
    versions = result_files.input_versions
    entries = () if captured or versions else result_files.input_entries
    if include_outputs and result_files.remote_patterns_resolved is not False:
        if captured:
            versions += result_files.output_versions
        else:
            entries += result_files.collected_output_entries

    # Retrieval needs existence, not content identity. Only verify the
    # contents of files actually being restored.
    missing = []
    for path in dict.fromkeys(version.path for version in versions if version.kind == "file"):
        try:
            path.stat()
        except FileNotFoundError:
            missing.append(os.fspath(path))
        except OSError:
            continue
    for entry in dict.fromkeys(entries):
        if (entry.kind == "file" and entry.local_path is not None
                and not result_files.is_pattern(entry)
                and not os.path.isfile(entry.local_path)):
            missing.append(entry.local_path)
    return tuple(dict.fromkeys(missing))


def _update_file_availabilities(record, updates):
    if not updates:
        return record

    def update(latest):
        if latest.is_active and latest.files.captured_at is None:
            raise RuntimeError("Uncaptured file progress belongs to the collection owner")
        known = {entry.local_path for entry in latest.files.result_files}
        files = latest.files.with_file_availabilities(updates)
        # Captured versions can identify a file without an existing declaration.
        missing = tuple(
            FileEntry(local_path=path, availability_state=state, availability_message=message)
            for path, (state, message) in updates.items() if path not in known
        )
        if missing:
            files = replace(files, outputs=(*files.outputs, *missing))
        if files == latest.files:
            return latest
        return replace(latest, updated_at=datetime.now(timezone.utc).isoformat(), files=files)

    return record.store.update(record, update)


async def retrieve_result_files(record, *, reserve):
    """Restore files of the current record under its caller's history ownership."""
    if record.is_active or not record.state.is_terminal:
        raise RuntimeError(f"Run {record.id} is not finished")

    if not record.execution.target.transfers_files(shared_filesystem=record.files.shared_filesystem):
        return record  # There is no separate target copy to restore.
    if not record.execution.target.available:
        return record
    if record.execution.backend_id is None and record.files.captured_at is None:
        return record
    missing = _missing_result_files(
        record.files, include_outputs=record.failure_phase not in NO_EXECUTION_FAILURES,
    )
    if not missing:
        return record

    access = FileAccess(record.execution.target)

    # The manifest supplies final versions in sorted pathname order.
    # Preserve that precedence even when distinct spellings normalize alike.
    digests = {os.path.abspath(version.path): version.digest
               for version in record.files.all_versions}
    # Input identity is tracked by input_versions, not output availability.
    result_paths = {entry.local_path for entry in record.files.result_files}
    result_paths.update(os.fspath(version.path) for version in record.files.output_versions)

    expected = {}

    # Resolve concrete identities before reserving anything; pass the same
    # entries to reservation and transfer.
    planned = {}
    errors = {}
    by_destination = {}
    try:
        resolved = await access.resolve_result_files_async(record, missing)
    except (OSError, SubprocessError) as exc:
        # A context-level failure affects every requested path.
        resolved = dict.fromkeys(missing, exc)
    for path in missing:
        entry = resolved.get(path)
        if isinstance(entry, (OSError, SubprocessError)):
            errors[path] = str(entry)
            continue
        if entry is None:
            errors[path] = f"Historical file was not retrieved: {path}"
            continue
        previous = by_destination.setdefault(entry.local_path, entry)
        if previous.remote_path != entry.remote_path:
            raise ValueError(f"Different historical sources map to {entry.local_path}")
        # Every alias of the canonical destination must enforce its digest.
        for key in (path, entry.local_path):
            digest = digests.get(os.path.abspath(key))
            if digest is None:
                continue
            prior = expected.setdefault(entry.local_path, digest)
            if prior != digest:
                raise ValueError(f"Conflicting historical versions map to {entry.local_path}")
        planned[path] = entry.local_path

    from contextlib import nullcontext
    scope = reserve(record, tuple(by_destination.values())) if by_destination else nullcontext()
    with scope:
        # Transfer each reserved destination once; failures are isolated
        # from other destinations and reported for all its aliases.
        failures = {}
        for entry in by_destination.values():
            path = entry.local_path
            try:
                await access.download_result_file(entry, expected_digest=expected.get(path))
            except (OSError, SubprocessError, RuntimeError) as exc:
                failures[path] = str(exc)
        for path, destination in planned.items():
            if destination in failures:
                errors[path] = failures[destination]
        updates = {
            os.fspath(path): (FileAvailabilityState.FAILED.value if path in errors
                             else FileAvailabilityState.AVAILABLE.value, errors.get(path))
            for path in dict.fromkeys((*errors, *planned))
            if path in result_paths
        }
        return _update_file_availabilities(record, updates)
