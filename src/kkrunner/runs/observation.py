"""Native observation of saved executions, with explicit read-only or owned operations."""

from contextlib import ExitStack

from kkrunner.backends.contracts import UnsupportedCapability, decode_job_status
from kkrunner.client import backend_execution
from kkrunner.execution import ExecutionStatus, RunFileState, RunState
from kkrunner.runs import files as run_files
from kkrunner.runs.processing import finish_files, skipped_collection_fields
from kkrunner.runs.records import validate_record_identity
from kkrunner.runs.stores import resolve_record, try_file_ownership
from kkrunner.backends.support.messages import status_reply
from kkrunner.files.fingerprints import FileFingerprint
from kkrunner.files.versions import FileVersion
from kkrunner.files.paths import open_regular_file
from kkrunner.support.growing_file_tail import close_output_sources, read_output_chunks


def record_facts(record, *, status=None):
    status = record if status is None else status
    return {
        **status_reply(status.state, status.return_code,
                       failure_phase=status.failure_phase, error=status.message),
        "file_state": record.file_state.value,
        "file_failure_phase": None if record.file_failure_phase is None else record.file_failure_phase.value,
        "file_error": record.file_message,
    }


def status_record(record):
    """Observe native status without modifying history or collecting files.

    Use recorded facts when the execution is terminal, not submitted, or
    cannot be independently observed with the recorded configuration.
    """
    if record.state.is_terminal:
        return record_facts(record)
    execution = record.execution
    if execution.backend_id is None or not execution.available:
        return record_facts(record)
    from kkrunner.client.backend_execution import status_executions

    status, = status_executions(execution)
    return record_facts(record, status=status)


def follow_record(record, on_output, *, from_start=False):
    """Observe native output or replay captured streams without updating history.

    The synchronous on_output callback receives (bytes, "out" or "err").
    Historical replay is limited to captured versions still current on the
    local filesystem; only live native observation enters the client loop.
    """
    if record.state.is_terminal and (record.files.outputs.captured_at is not None or not record.is_active):
        if from_start:
            paths, sources, limits = {}, {}, {}
            try:
                # Pin and verify the whole selection before emitting bytes.
                for kind, entry in (("out", record.files.outputs.stdout),
                                    ("err", record.files.outputs.stderr)):
                    if entry is None or entry.version is None or entry.local_path in paths.values():
                        continue
                    path = paths[kind] = entry.local_path
                    version = entry.version
                    current = FileVersion.capture(version, digest=version.digest is not None)
                    if current != version or current.fingerprint is None:
                        raise ValueError(f"Captured output has changed or is unavailable: {path}")
                    try:
                        sources[kind], info = open_regular_file(path, observed_mode=current.fingerprint.mode)
                    except (OSError, ValueError) as exc:
                        raise ValueError(f"Captured output has changed or is unavailable: {path}") from exc
                    if FileFingerprint.from_stat(info) != current.fingerprint:
                        raise ValueError(f"Captured output has changed or is unavailable: {path}")
                    limits[kind] = info.st_size
                offsets = dict.fromkeys(paths, 0)
                while any(offsets[kind] < size for kind, size in limits.items()):
                    copied = False
                    for kind, data in read_output_chunks(paths, offsets, sources, max_sizes=limits):
                        on_output(data, kind)
                        copied = True
                    if not copied:
                        raise OSError("Captured output could not be fully replayed")
            finally:
                close_output_sources(sources)
        return record_facts(record)

    execution = record.execution
    if execution.backend_id is None:
        raise RuntimeError("Run has not been submitted")
    if not execution.available:
        raise ValueError("Unsupported backend or transport; only local history is available")

    stdout, stderr = record.files.outputs.stream_paths(remote=not execution.target.is_local)
    from kkrunner.client.backend_execution import follow_native
    from kkrunner.support.client_loop import run_on_client_loop_sync

    return run_on_client_loop_sync(
        follow_native, execution, on_output, subscription=None,
        stdout_path=stdout, stderr_path=stderr,
        stdout_offset=0 if from_start and stdout is not None else None,
        stderr_offset=0 if from_start and stderr is not None else None,
    )


def apply_file_observation(record, *, status=None, before=None, collect=False,
                            retrieve_ended=False, publish=None):
    """Merge independent facts and settle files; recover unobserved publication under ownership."""
    before = record if before is None else before
    if status is not None and (status.output_pending is not None or record.store is None):
        record = record.update_native(status, before=before, recover_unobserved=record.store is None)
        status = None
    if status is None and not record.file_completion_pending:
        return record
    if record.store is None:
        return finish_observed_files(
            record, collect=collect, retrieve_ended=retrieve_ended, publish=publish,
        )
    with ExitStack() as ownership:
        latest, owned = ownership.enter_context(try_file_ownership(record, read_busy=status is not None))
        if status is not None:
            latest = latest.update_native(status, before=before, recover_unobserved=owned is not None)
        if owned is None:
            return record if latest is None else latest
        if not latest.file_completion_pending:
            return latest
        return finish_observed_files(
            latest, ownership, collect=collect, retrieve_ended=retrieve_ended,
        )


def finish_observed_files(record, ownership=None, *, collect=True, retrieve_ended=False, publish=None):
    """Finish and acknowledge newly settled collection after releasing any ownership."""
    current, _ = finish_files(record, collect=collect, retrieve_ended=retrieve_ended, publish=publish)
    if ownership is not None:
        ownership.close()
    if collect and record.file_state.is_finalizing:
        run_files.acknowledge_receipts(current, result=True)
    return current


def _recover_submission_owned(record):
    """Recover an identity under file ownership; query later only if status is missing."""
    try:
        recovery = backend_execution.recover_submission(
            record.execution, submitted_at=record.updated_at,
        )
    except UnsupportedCapability as exc:
        return record.update_native(ExecutionStatus(
            RunState.UNKNOWN, message=str(exc) or "Submission recovery is not supported by this client",
        )), False
    if recovery is None:
        return record, False

    backend_id = recovery["remote_id"]
    status = None
    try:
        if (observation := recovery.get("status")) is not None:
            status = decode_job_status(observation)
    finally:
        # Persist a valid identity before ACK or any further backend query.
        recovered = record.update_native(status, backend_id=backend_id, recover_unobserved=True)
        run_files.acknowledge_receipts(recovered, submission=True)
    return recovered, status is None


def _submission_recoverable(record):
    return (record.is_active and record.execution.available and record.submission_recovery_pending
            and record.file_state not in (RunFileState.READY, RunFileState.POSTPROCESSING))


def _refresh_owned(record, *, retrieve_ended):
    """Resolve and perform pending recovery or completion under one ownership scope."""
    with ExitStack() as ownership:
        try:
            latest, owned = ownership.enter_context(try_file_ownership(record))
            if owned is not None and latest.file_state == RunFileState.PREPROCESSING:
                latest = latest.update_files(**skipped_collection_fields(
                    latest.execution.target, latest.files,
                    preprocessing_error=("Client preprocessing was interrupted before submission"
                                         if latest.state != RunState.CANCELLED else None),
                ))
        except FileNotFoundError:
            if record.file_state == RunFileState.PREPROCESSING:
                return None, False
            raise

        # A stale completion request does not become a native status query.
        query = not record.file_completion_pending
        if owned is not None:
            if query and _submission_recoverable(latest):
                latest, query = _recover_submission_owned(latest)
            if latest.file_completion_pending:
                return finish_observed_files(latest, ownership, retrieve_ended=retrieve_ended), False
        return latest, query and latest.native_status_queryable


def refresh_records(records, *, already_read=False, retrieve_ended=False):
    """Refresh bound records, deduplicating native queries and owning file work."""
    # Preserve input positions but resolve each stored identity only once.
    keys = []
    current = {}
    for record in records:
        if record.store is None:
            raise ValueError("Refresh requires store-bound RunRecords")
        key = record.key
        keys.append(key)
        if key in current:
            validate_record_identity(current[key], record)
        current[key] = record
    groups = {}
    for key, record in tuple(current.items()):
        fresh = already_read
        while True:
            if (record.file_state == RunFileState.PREPROCESSING
                    or _submission_recoverable(record) or record.file_completion_pending):
                record, query = _refresh_owned(record, retrieve_ended=retrieve_ended)
                if record is None:
                    current.pop(key, None)
                else:
                    current[key] = record
                break
            query = record.native_status_queryable
            if query or fresh:
                break
            # A caller's snapshot with no actionable facts may be stale.
            record = current[key] = resolve_record(record, record.store)
            fresh = True
        if query:
            config = (record.execution.target, record.execution.backend.name)
            groups.setdefault(config, []).append(key)

    for group in groups.values():
        statuses = backend_execution.status_executions(
            *(current[key].execution for key in group)
        )
        for key, status in zip(group, statuses):
            current[key] = apply_file_observation(
                current[key], status=status, collect=True,
                retrieve_ended=retrieve_ended,
            )
    return tuple(current[key] for key in keys if key in current)
