"""Native observation of saved executions, with explicit read-only or owned operations."""

from contextlib import ExitStack
from subprocess import SubprocessError

from kkrunner.backends.contracts import UnsupportedCapability
from kkrunner.client import backend_execution
from kkrunner.execution import ExecutionStatus, RunFileState, RunState
from kkrunner.runs import files as run_files
from kkrunner.runs.processing import finish_files, skipped_collection_fields
from kkrunner.runs.records import validate_record_identity
from kkrunner.runs.stores import file_ownership, resolve_record
from kkrunner.backends.support.messages import status_reply
from kkrunner.files.fingerprints import FileFingerprint
from kkrunner.files.versions import FileVersion
from kkrunner.files.paths import open_regular_file
from kkrunner.support.growing_file_tail import close_output_sources, output_remaining, read_output_chunks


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
    if not record.state.is_terminal and record.native_status_queryable:
        (_, status), = backend_execution.status_executions(record.execution)
        return record_facts(record, status=status)
    return record_facts(record)


def follow_record(record, on_output, *, from_start=False):
    """Observe native output or replay captured streams without updating history.

    The synchronous on_output callback receives (bytes, "out" or "err").
    Historical replay is limited to captured versions still current on the
    local filesystem; confirmed uncaptured output uses named-file replay.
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
                    try:
                        current = FileVersion.capture(path, expected=entry.version, digest=entry.version.digest is not None)
                        sources[kind], info = open_regular_file(path, observed_mode=current.fingerprint.mode)
                        if FileFingerprint.from_stat(info) != current.fingerprint:
                            raise ValueError("Opened file differs from verified identity")
                    except (OSError, ValueError) as exc:
                        raise ValueError(f"Captured output has changed or is unavailable: {path}") from exc
                    limits[kind] = info.st_size
                offsets = dict.fromkeys(paths, 0)
                while output_remaining(offsets, limits):
                    for kind, _, data in read_output_chunks(paths, offsets, sources, max_sizes=limits):
                        on_output(data, kind)
            finally:
                close_output_sources(sources)
        return record_facts(record)

    execution = record.execution
    stdout, stderr = record.files.outputs.stream_paths(remote=not execution.target.is_local)
    if not record.native_observation_pending:
        delivery = {}
        if from_start and record.file_state.is_finalizing:
            backend_execution.complete_output(
                execution.target, delivery, on_output, state=record.state, failure_phase=record.failure_phase,
                output_pending=False, follow_options=dict(stdout_path=stdout, stderr_path=stderr,
                    stdout_offset=0 if stdout is not None else None, stderr_offset=0 if stderr is not None else None),
            )
        return dict(record_facts(record), **delivery)
    if execution.backend_id is None:
        raise RuntimeError("Run has not been submitted")
    if not execution.available:
        raise ValueError("Unsupported backend or transport; only local history is available")
    return backend_execution.follow_saved_execution(
        execution, on_output, from_start=from_start, stdout_path=stdout, stderr_path=stderr,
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
        store, owned = ownership.enter_context(file_ownership(record, required=False))
        if status is not None:
            record = record.update_native(status, before=before, recover_unobserved=owned is not None)
        elif owned is not None:
            record = resolve_record(record, store)
        if owned is not None and record.file_completion_pending:
            return finish_observed_files(
                record, ownership, collect=collect, retrieve_ended=retrieve_ended,
            )
        return record


def finish_observed_files(record, ownership=None, *, collect=True, retrieve_ended=False, publish=None):
    """Finish and acknowledge newly settled collection after releasing any ownership."""
    current, _ = finish_files(record, collect=collect, retrieve_ended=retrieve_ended, publish=publish)
    if ownership is not None:
        ownership.close()
    if collect and record.file_state.is_finalizing:
        run_files.acknowledge_receipt(current)
    return current


def _recover_submission_owned(record):
    """Recover an identity under file ownership; query later only if status is missing."""
    try:
        recovery = backend_execution.recover_submission(
            record.execution, submitted_at=record.created_at,
        )
    except UnsupportedCapability as exc:
        return record.update_native(ExecutionStatus(
            RunState.UNKNOWN, message=str(exc) or "Submission recovery is not supported by this client",
        )), False
    except (OSError, SubprocessError, ValueError, RuntimeError) as exc:
        return record.observation_lost(message=str(exc)), False
    if recovery is None:
        return record, False

    backend_id, status, failure = recovery
    recovered = record.update_native(status, backend_id=backend_id, recover_unobserved=True)
    if failure is not None:
        raise failure
    return recovered, status is None


def _submission_recoverable(record):
    return (record.is_active and record.execution.available and record.submission_recovery_pending
            and record.file_state not in (RunFileState.READY, RunFileState.POSTPROCESSING))


def _refresh_owned(record, *, retrieve_ended):
    """Resolve and perform pending recovery or completion under one ownership scope."""
    with ExitStack() as ownership:
        try:
            store, owned = ownership.enter_context(file_ownership(record, required=False))
            latest = resolve_record(record, store)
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
    queries = []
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
            queries.append(key)

    if queries:
        for index, status in backend_execution.status_executions(*(current[key].execution for key in queries)):
            key = queries[index]
            current[key] = apply_file_observation(
                current[key], status=status, collect=True,
                retrieve_ended=retrieve_ended,
            )
    return tuple(current[key] for key in keys if key in current)
