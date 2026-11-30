"""File versions, snapshots and verified retrieval for tracked runs.

Operations use an explicitly resolved record and its target. RunManager owns
history lookup and lifecycle transitions.
"""

from __future__ import annotations

import os
import stat
from subprocess import SubprocessError

from kkrunner.client.file_access import FileAccess
from kkrunner.files.manifest import FileAvailabilityState, InputFiles
from kkrunner.files.versions import FileVersion
from kkrunner.files.transport import requires_file_transfer
from kkrunner.files import transport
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


def receipt_acknowledgements(record, *, submission=False, result=False):
    """Select eligible receipt operations using only recorded facts."""
    execution = record.execution
    if execution.backend_id is None or not execution.backend.available:
        return False, False
    backend = execution.backend.implementation
    return (
        submission and execution.submission_key is not None and hasattr(backend, "acknowledge_submission"),
        result and hasattr(backend, "acknowledge") and receipt_ready_to_acknowledge(record),
    )


async def acknowledge_submission_receipt(record, client):
    """Release the accepted submission receipt while native observation is active."""
    submission, _ = receipt_acknowledgements(record, submission=True)
    if submission:
        try:
            await client.acknowledge_submission_async(record.execution)
        except (OSError, SubprocessError, RuntimeError):
            pass


def _receipt_client(record, submission, client, client_for):
    try:
        return client if client is not None else client_for(record)
    except (OSError, SubprocessError, RuntimeError):
        return None
    except ValueError:
        if submission:
            raise
        return None


def acknowledge_receipts(record, *, submission=False, result=False, client=None, client_for=None):
    """Reconcile eligible receipts on the calling thread, without a client loop."""
    submission, result = receipt_acknowledgements(record, submission=submission, result=result)
    if not (submission or result):
        return False
    client = _receipt_client(record, submission, client, client_for)
    if client is None:
        return False
    execution = record.execution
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


def _missing_result_files(result_files, *, include_outputs=True):
    # Submission captures inputs independently of terminal output capture.
    # Historical restoration never expands unresolved declarations.
    captured = result_files.captured_at is not None
    inputs = result_files.input_entries
    paths = {os.fspath(entry.version.path): False for entry in inputs
             if entry.version is not None}
    declarations = () if captured or paths else inputs
    if include_outputs:
        outputs = result_files.collected_output_entries
        if captured:
            paths.update((os.fspath(path), False) for path in sorted(
                entry.version.path for entry in outputs if entry.version is not None
            ))
        else:
            declarations += outputs

    # Recorded identities require existence; uncaptured declarations need a
    # regular file. Preserve the stronger check for overlapping roles.
    paths.update((entry.local_path, True) for entry in declarations
                 if entry.kind == "file" and entry.local_path is not None)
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
        files = latest.files.with_file_availabilities(updates)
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
    missing = _missing_result_files(
        record.files, include_outputs=(record.failure_phase not in NO_EXECUTION_FAILURES
                                       and record.file_failure_phase != FailurePhase.DISCOVERY),
    )
    if not missing:
        return record

    access = FileAccess(record.execution.target)

    # Select identities directly from their owners. For one normalized
    # pathname the greatest recorded spelling wins; for identical spellings
    # retain the first input but let the final output supersede it.
    files = record.files
    versions = {}
    if isinstance(files.inputs, InputFiles):
        for entry in files.inputs.entries:
            if (version := entry.version) is not None:
                path = os.path.abspath(version.path)
                previous = versions.get(path)
                if previous is None or str(version.path) > str(previous.path):
                    versions[path] = version

    outputs = files.collected_output_entries
    for entry in outputs:
        if (version := entry.version) is not None:
            path = os.path.abspath(version.path)
            previous = versions.get(path)
            if previous is None or str(version.path) >= str(previous.path):
                versions[path] = version

    # Only concrete regular results have availability to update after a
    # historical transfer. Expressions and their diagnostics are not paths.
    result_paths = {entry.local_path for entry in (*outputs, *files.caches)
                    if entry.collect and entry.kind == "file" and entry.local_path is not None}

    # Each destination has one transfer, one agreed digest and all its
    # requested aliases. Reserve all mapped requests before attempting I/O
    # on their remote sources, including sources that may have disappeared.
    transfers = {}
    updates = {}
    try:
        source_directory, resolved = access.resolve_result_files(record, missing)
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
            version = versions.get(os.path.abspath(key))
            if version is None or version.digest is None:
                continue
            digest = version.digest
            if expected_digest is not None and expected_digest != digest:
                raise ValueError(f"Conflicting historical versions map to {entry.local_path}")
            expected_digest = digest
        aliases.append(path)
        transfers[entry.local_path] = (previous, expected_digest, aliases)

    from contextlib import nullcontext
    scope = reserve(record, tuple(entry for entry, _, _ in transfers.values())) if transfers else nullcontext()
    with scope:
        results = {}
        if transfers:
            pairs = [(entry.remote_path, entry.local_path)
                     for entry, _, _ in transfers.values()]
            conditions = {path: (False, digest)
                          for path, (_, digest, _) in transfers.items()}
            destination_directory = os.path.commonpath(
                [os.path.dirname(path) for path in transfers]
            )
            try:
                transport.get_files(
                    record.execution.target, pairs,
                    source_directory=source_directory,
                    destination_directory=destination_directory,
                    conditions=conditions, results=results, best_effort=True,
                )
            except (OSError, SubprocessError, RuntimeError) as exc:
                for destination in transfers:
                    results.setdefault(destination, str(exc))
        for destination, (_, _, aliases) in transfers.items():
            result = results[destination]
            if isinstance(result, FileVersion):
                outcome = (FileAvailabilityState.AVAILABLE.value, None)
            else:
                outcome = (FileAvailabilityState.FAILED.value, result)
            for path in aliases:
                if path in result_paths:
                    updates[path] = outcome
        return _update_file_availabilities(record, updates)
