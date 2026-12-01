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


def apply_file_observation(record, *, collect=False,
                            retrieve_ended=False, read_busy=False):
    """Apply confirmed file facts under one ownership scope.

    Cancellation only publishes known facts. Refresh may additionally
    collect files and acknowledge their receipt after releasing ownership.
    """
    if not record.file_completion_pending:
        return record
    with ExitStack() as ownership:
        latest, owned = ownership.enter_context(try_file_ownership(record, read_busy=read_busy))
        if owned is None:
            return record if latest is None else latest
        if not latest.file_completion_pending:
            return latest
        return finish_observed_files(
            latest, ownership, collect=collect, retrieve_ended=retrieve_ended,
        )

def finish_observed_files(record, ownership, *, collect=True, retrieve_ended=False):
    """Finish under file ownership, then acknowledge newly settled collection."""
    current, _ = finish_files(record, collect=collect, retrieve_ended=retrieve_ended)
    ownership.close()
    if collect and record.file_state.is_finalizing:
        run_files.acknowledge_receipts(current, result=True)
    return current


def _recover_submitting(record, *, retrieve_ended=False):
    """Return the current record and whether submission recovery handled this refresh."""
    with ExitStack() as ownership:
        record, owned = ownership.enter_context(try_file_ownership(record))
        if (not record.submission_recovery_pending or not record.is_active
                or record.file_state in (RunFileState.READY, RunFileState.POSTPROCESSING)):
            return record, False
        if owned is None or not record.execution.available:
            return record, True
        try:
            recovery = backend_execution.recover_submission(
                record.execution,
                submitted_at=record.updated_at,
            )
        except UnsupportedCapability as exc:
            return record.update_native(ExecutionStatus(
                RunState.UNKNOWN, message=str(exc) or "Submission recovery is not supported by this client",
            )), True
        if recovery is None:
            return record, True

        backend_id = recovery["remote_id"]
        status = None
        try:
            if (observation := recovery.get("status")) is not None:
                status = decode_job_status(observation)
        finally:
            # A valid receipt establishes identity even without a valid
            # status. Persist it before ACK or any further backend query.
            recovered = record.update_native(status, backend_id=backend_id)
            run_files.acknowledge_receipts(recovered, submission=True)
        if status is None and recovered.native_observation_pending:
            # The identity is durable; the normal refresh batch can observe it.
            return recovered, False
        if recovered.file_completion_pending:
            recovered = finish_observed_files(recovered, ownership, retrieve_ended=retrieve_ended)
        return recovered, True


def recover_preprocessing(record):
    """Recover abandoned preprocessing without consulting an execution backend."""
    with try_file_ownership(record) as (latest, owned):
        if owned is None or latest.file_state != RunFileState.PREPROCESSING:
            return latest
        return latest.update_files(**skipped_collection_fields(
            latest.execution.target, latest.files,
            preprocessing_error=("Client preprocessing was interrupted before submission"
                                 if latest.state != RunState.CANCELLED else None),
        ))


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
            if record.file_state == RunFileState.PREPROCESSING:
                try:
                    record = recover_preprocessing(record)
                except FileNotFoundError:
                    current.pop(key, None)
                    break
                current[key] = record
                fresh = True
                if record.file_state == RunFileState.PREPROCESSING:
                    break
            if record.is_active and record.execution.available and record.submission_recovery_pending:
                record, handled = _recover_submitting(record, retrieve_ended=retrieve_ended)
                current[key] = record
                fresh = True
                if handled:
                    break
            if record.file_completion_pending:
                current[key] = apply_file_observation(
                    record, collect=True, retrieve_ended=retrieve_ended, read_busy=True,
                )
                break
            if record.native_status_queryable:
                config = (record.execution.target, record.execution.backend.name)
                groups.setdefault(config, []).append(key)
                break
            if fresh:
                break
            # A caller's snapshot with no actionable facts may be stale.
            # Reclassify the resolved record once, without an extra read
            # for native queries or ownership-scoped recovery.
            record = current[key] = resolve_record(record, record.store)
            fresh = True

    for group in groups.values():
        statuses = backend_execution.status_executions(
            *(current[key].execution for key in group)
        )
        for key, status in zip(group, statuses):
            current[key] = apply_file_observation(
                current[key].update_native(status), collect=True,
                retrieve_ended=retrieve_ended,
            )
    return tuple(current[key] for key in keys if key in current)
