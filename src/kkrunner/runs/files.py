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
from kkrunner.files.availability import file_is_current
from kkrunner.files.manifest import FileAvailabilityState, FileEntry
from kkrunner.files.paths import expand_local_candidates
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
    # Never expand a historical input glob again once its versions are known.
    captured = result_files.captured_at is not None
    versions = result_files.input_versions
    entries = () if captured or versions else result_files.input_entries
    if include_outputs and result_files.remote_patterns_resolved is not False:
        if captured:
            versions += result_files.output_versions
        else:
            entries += (
                result_files.stdout, result_files.stderr,
                *(entry for entry in result_files.outputs if entry.collect and entry.local_path is not None
                  and (result_files.remote_patterns_resolved is not True
                       or not result_files.is_pattern(entry))),
            )

    # Retrieval needs existence, not content identity. Only verify the
    # contents of files actually being restored.
    missing = []
    for version in versions:
        if version.kind != "file":
            continue
        try:
            version.path.stat()
        except FileNotFoundError:
            missing.append(os.fspath(version.path))
        except OSError:
            continue
    for entry in dict.fromkeys(entries):
        if entry is None or entry.kind != "file" or entry.local_path is None:
            continue
        path = entry.local_path
        if result_files.is_pattern(entry):
            output = entry in result_files.outputs
            exists = any(os.path.isfile(candidate) and not (
                output and result_files.output_excluded(candidate)
            ) for candidate in expand_local_candidates(path))
        else:
            exists = os.path.isfile(path)
        if not exists:
            missing.append(path)
    return tuple(dict.fromkeys(missing))


def input_file_is_current(record):
    files = record.files
    return file_is_current(files, files.input_file, files.input_versions)


def output_file_is_current(record):
    if record.state == RunState.NEW or record.failure_phase in NO_EXECUTION_FAILURES:
        return False
    files = record.files
    return file_is_current(files, files.output_file, files.output_versions)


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


def snapshot_file(record, file, *, destination=None):
    """Read current bytes of a declared output/cache, regardless of run state.

    The calculation may be writing concurrently: this is an observational
    copy, not a consistent version. Destination copies never replace run
    files or affect persistent artifact metadata.
    """
    return FileAccess(record.execution.target).snapshot_file(record, file, destination=destination)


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

    # Preserve the final output for the same path. Distinct spellings that
    # normalize to one path retain the former sorted-path precedence.
    digests = {}
    for versions in (record.files.input_versions, record.files.output_versions):
        for version in versions:
            raw = os.fspath(version.path)
            path = os.path.abspath(raw)
            previous = digests.get(path)
            if previous is None or raw >= previous[0]:
                digests[path] = (raw, version.digest)
    # Input identity is tracked by input_versions, not output availability.
    result_paths = {entry.local_path for entry in record.files.result_files}
    result_paths.update(os.fspath(version.path) for version in record.files.output_versions)

    expected = {}

    # Resolve all concrete pairs before reserving anything. Expansion is
    # read-only; the exact same pairs are passed to the transfer below.
    planned = {}
    errors = {}
    by_destination = {}
    try:
        groups = await access.resolve_result_groups_async(record, missing)
    except (OSError, SubprocessError) as exc:
        # A context-level failure affects every requested declaration.
        groups = dict.fromkeys(missing, exc)
    for path in missing:
        entries = groups.get(path, ())
        if isinstance(entries, (OSError, SubprocessError)):
            errors[path] = str(entries)
            continue
        if not entries:
            errors[path] = f"Historical file was not retrieved: {path}"
            continue
        for entry in entries:
            previous = by_destination.setdefault(entry.local_path, entry)
            if previous.remote_path != entry.remote_path:
                raise ValueError(f"Different historical sources map to {entry.local_path}")
            # An exact declaration may retain an alias, whereas a
            # wildcard resolves to a canonical transfer destination.
            # Every route to that destination must enforce its digest.
            for key in (path, entry.local_path):
                _, digest = digests.get(os.path.abspath(key), (None, None))
                if digest is None:
                    continue
                prior = expected.setdefault(entry.local_path, digest)
                if prior != digest:
                    raise ValueError(f"Conflicting historical versions map to {entry.local_path}")
        planned[path] = entries

    from contextlib import nullcontext
    scope = reserve(record, tuple(by_destination.values())) if by_destination else nullcontext()
    with scope:
        # Transfer each reserved destination once, regardless of how
        # many declarations refer to it. One failed member must not
        # prevent the remaining members of a wildcard from being restored.
        failures = {}
        for entry in by_destination.values():
            path = entry.local_path
            try:
                await access.download_result_file(entry, expected_digest=expected.get(path))
            except (OSError, SubprocessError, RuntimeError) as exc:
                failures[path] = str(exc)
        for path, entries in planned.items():
            message = next((failures[entry.local_path] for entry in entries
                            if entry.local_path in failures), None)
            if message is not None:
                errors[path] = message
        updates = {
            os.fspath(path): (FileAvailabilityState.FAILED.value if path in errors
                             else FileAvailabilityState.AVAILABLE.value, errors.get(path))
            for path in dict.fromkeys((*errors, *planned))
            if path in result_paths
        }
        return _update_file_availabilities(record, updates)
