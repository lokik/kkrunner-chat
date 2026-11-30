"""File versions, snapshots and verified retrieval for tracked runs.

Operations use an explicitly resolved record and its target. RunManager owns
history lookup and lifecycle transitions.
"""

from __future__ import annotations

import os
import stat
from dataclasses import replace
from subprocess import SubprocessError

from kkrunner.backends.contracts import BackendCapability
from kkrunner.client.file_access import FileAccess
from kkrunner.files.manifest import FileAvailabilityState, FileEntry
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


async def acknowledge_receipts(record, *, submission=False, result=False, client=None, client_for=None):
    """Best-effort receipt cleanup using one client for the requested ACKs."""
    execution = record.execution
    if (execution.backend_id is None
            or BackendCapability.ACKNOWLEDGE not in execution.backend.supports):
        return False
    submission = submission and execution.submission_key is not None
    result = result and receipt_ready_to_acknowledge(record)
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

    # ACKs are independent and idempotent. A failed submission ACK must
    # not prevent cleanup of an eligible outcome receipt.
    if submission:
        try:
            await client.acknowledge_submission_async(execution)
        except (OSError, SubprocessError, RuntimeError):
            pass
    if result:
        try:
            return await client.acknowledge_async(execution)
        except (OSError, SubprocessError, RuntimeError, ValueError):
            return False
    return False


def _missing_result_files(result_files, *, include_outputs=True):
    # Submission captures inputs independently of terminal output capture.
    # Historical restoration consumes concrete identities only. Pattern
    # discovery belongs to staging and result collection, not retrieval.
    captured = result_files.captured_at is not None
    versions = result_files.input_versions
    entries = () if captured or versions else result_files.input_entries
    if include_outputs:
        if captured:
            versions += result_files.output_versions
        else:
            entries += result_files.collected_output_entries

    # Retrieval needs existence, not content identity. Only verify the
    # contents of files actually being restored.
    # Versions require existence; unresolved declarations also require
    # a regular file. A pathname appearing in both roles is observed once.
    paths = dict.fromkeys((os.fspath(version.path) for version in versions), False)
    paths.update((entry.local_path, True) for entry in entries
                 if entry.kind == "file" and entry.local_path is not None
                 and not result_files.is_pattern(entry))
    missing = []
    for path, declared in paths.items():
        try:
            info = os.stat(path)
        except FileNotFoundError:
            missing.append(path)
        except OSError:
            if declared:
                missing.append(path)
        else:
            if declared and not stat.S_ISREG(info.st_mode):
                missing.append(path)
    return tuple(missing)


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
            FileEntry(local_path=path, discovered=True,
                      availability_state=state, availability_message=message)
            for path, (state, message) in updates.items() if path not in known
        )
        if missing:
            files = replace(files, outputs=(*files.outputs, *missing))
        return _changed_record(latest, files=files)

    return record.update(update)


async def retrieve_result_files(record, *, reserve):
    """Restore files of the current record under its caller's history ownership."""
    if record.is_active or not record.state.is_terminal:
        raise RuntimeError(f"Run {record.id} is not finished")

    if not requires_file_transfer(record.execution.target, shared_filesystem=record.files.shared_filesystem):
        return record  # There is no separate target copy to restore.
    if not record.execution.target.available:
        return record
    if record.execution.backend_id is None and record.files.captured_at is None:
        return record
    missing = _missing_result_files(
        record.files, include_outputs=(record.failure_phase not in NO_EXECUTION_FAILURES
                                       and record.file_failure_phase != FailurePhase.DISCOVERY),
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

    # Each destination has one transfer, one agreed digest and all its
    # requested aliases. Reserve all mapped requests before attempting I/O
    # on their remote sources, including sources that may have disappeared.
    transfers = {}
    updates = {}
    try:
        source_directory, resolved = await access.resolve_result_files_async(record, missing)
    except (OSError, SubprocessError) as exc:
        # A context-level failure affects every requested path.
        source_directory, resolved = None, dict.fromkeys(missing, exc)
    for path in missing:
        entry = resolved.get(path)
        if isinstance(entry, (OSError, SubprocessError)) or entry is None:
            if path in result_paths:
                message = (str(entry) if entry is not None
                           else f"Historical file was not retrieved: {path}")
                updates[path] = (FileAvailabilityState.FAILED.value, message)
            continue
        previous, expected_digest, aliases = transfers.get(entry.local_path, (entry, None, []))
        if previous.remote_path != entry.remote_path:
            raise ValueError(f"Different historical sources map to {entry.local_path}")
        # Every alias of the canonical destination must enforce its digest.
        for key in (path, entry.local_path):
            digest = digests.get(os.path.abspath(key))
            if digest is None:
                continue
            if expected_digest is not None and expected_digest != digest:
                raise ValueError(f"Conflicting historical versions map to {entry.local_path}")
            expected_digest = digest
        aliases.append(path)
        transfers[entry.local_path] = (previous, expected_digest, aliases)

    from contextlib import nullcontext
    scope = reserve(record, tuple(entry for entry, _, _ in transfers.values())) if transfers else nullcontext()
    with scope:
        for entry, expected_digest, aliases in transfers.values():
            try:
                await access.download_result_file(
                    entry, source_directory=source_directory, expected_digest=expected_digest,
                )
            except (OSError, SubprocessError, RuntimeError) as exc:
                outcome = (FileAvailabilityState.FAILED.value, str(exc))
            else:
                outcome = (FileAvailabilityState.AVAILABLE.value, None)
            for path in aliases:
                if path in result_paths:
                    updates[path] = outcome
        return _update_file_availabilities(record, updates)
