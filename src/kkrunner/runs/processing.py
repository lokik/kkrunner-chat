"""Shared file completion under an already-owned RunRecord.

Live and historical callers own their resources and storage boundaries.
"""


from kkrunner.execution import FailurePhase, NO_EXECUTION_FAILURES, RunFileState, RunState
from kkrunner.files.transport import requires_file_transfer
from kkrunner.runs.records import _has_record_changes


def collection_failure_phase(transfers_files, file_state=RunFileState.COLLECTING):
    if file_state == RunFileState.DISCOVERING:
        return FailurePhase.DISCOVERY
    return FailurePhase.DOWNLOAD if transfers_files else FailurePhase.FILES


def skipped_collection_fields(files, *, transfers_files):
    """No producer ran; skip pending outputs but retain existing file failures."""
    files = files.settle_pending_files()
    failed = files.first_failed_file
    return dict(
        files=files,
        file_state=RunFileState.FAILED if failed else RunFileState.DONE,
        file_failure_phase=collection_failure_phase(transfers_files) if failed else None,
        file_message=(failed.availability_message or "File collection failed") if failed else None,
    )


def collection_fields(record, *, files=None, file_state=None, collection_error=None):
    """Classify one committed producer outcome and optional new file progress."""
    files = record.files if files is None else files
    file_state = record.file_state if file_state is None else file_state
    transfers_files = requires_file_transfer(record.execution.target, shared_filesystem=files.shared_filesystem)
    phase = message = None
    state = RunFileState.FAILED
    if record.file_failure_phase == FailurePhase.OUTPUT and record.file_message is not None:
        phase, message = FailurePhase.OUTPUT, record.file_message
        files = files.settle_pending_files(message)
    elif collection_error is not None:
        phase, message = collection_failure_phase(transfers_files, file_state), str(collection_error)
    elif record.failure_phase in NO_EXECUTION_FAILURES:
        return skipped_collection_fields(files, transfers_files=transfers_files)
    elif (failed := files.first_failed_file):
        phase = collection_failure_phase(transfers_files, file_state)
        message = failed.availability_message or "File collection failed"
    elif files.captured_at is None:
        state = file_state
    else:
        state = (RunFileState.READY if record.processing_required and record.state != RunState.CANCELLED
                 else RunFileState.DONE)
    return dict(files=files, file_state=state, file_failure_phase=phase, file_message=message)


def collect_result_files(record, *, close_error=None, publish_progress=None,
                               retrieve_ended=True):
    """Plan and collect confirmed output under the caller's file ownership.

    Live and historical callers use only committed producer and file facts.
    The live caller releases its staging streams before collection and can
    supply a closure error. No staging session participates in collection.
    Do not access files if the recorded decision is sufficient.
    The caller publishes the returned fields after its own resource cleanup.
    None fields mean a checkpoint write failed, not a file collection failure.
    A discovery checkpoint returns the confirmed record, including native
    facts refined during its publication.
    """
    from subprocess import SubprocessError

    from kkrunner.client.file_session import validate_collection, discover_results, collect_results

    if not record.state.is_terminal or record.file_state == RunFileState.WAITING:
        raise ValueError("File collection requires confirmed terminal output")
    files = record.files
    phase = record.file_state
    transfers = requires_file_transfer(record.execution.target, shared_filesystem=files.shared_filesystem)

    fields = collection_fields(record)
    if close_error is not None:
        if fields["file_failure_phase"] == FailurePhase.OUTPUT:
            # A stream-close error cannot replace the producer error.
            return fields, OSError(fields["file_message"])
        return collection_fields(
            record, files=files.settle_pending_files(str(close_error)), collection_error=close_error,
        ), close_error
    if not fields["file_state"].is_finalizing or (transfers and not retrieve_ended):
        return fields, None

    target = record.execution.target
    try:
        validate_collection(target, files)
    except (OSError, SubprocessError, RuntimeError, ValueError) as exc:
        return collection_fields(
            record, files=files.settle_pending_files(str(exc)), collection_error=exc,
        ), exc

    error = None
    try:
        if phase == RunFileState.DISCOVERING:
            files, error = discover_results(target, files, record.observed_status())
            if error is None:
                # The selected file set and collection phase are one checkpoint.
                if publish_progress is not None:
                    try:
                        record = publish_progress(files=files, file_state=RunFileState.COLLECTING)
                    except BaseException as exc:
                        return None, exc
                elif record.store is not None:
                    raise RuntimeError("Tracked discovery requires a file progress owner")
                phase = RunFileState.COLLECTING
        if error is None:
            files, error = collect_results(
                target, files, record.observed_status(), sync=record.durable,
                digest_regular_files=record.requires_file_digests,
            )
    except Exception as exc:
        error = exc
    except BaseException as exc:
        error = exc
    if error is not None and not isinstance(error, Exception):
        if phase == RunFileState.COLLECTING and publish_progress is not None:
            try:
                publish_progress(files=files, file_state=phase)
            except BaseException as exc:
                return None, exc
        raise error

    fields = collection_fields(record, files=files, file_state=phase, collection_error=error)
    if fields["file_state"].is_finalizing:
        raise RuntimeError("Successful file collection did not capture its files")
    return fields, error


class ProcessingPending(RuntimeError):
    """Execution finished, but this observer does not own result processing."""


def check_processing(record):
    """Validate the phase before claiming or using captured results."""
    if record.state == RunState.CANCELLED:
        raise ValueError("Cancelled calculations cannot be postprocessed")
    if not record.processing_required or not record.state.is_terminal:
        raise ValueError("Processing requires an ended calculation and a declared processor")
    if not (record.file_state in (RunFileState.READY, RunFileState.POSTPROCESSING)
            or (record.file_state == RunFileState.FAILED
                and record.file_failure_phase == FailurePhase.POSTPROCESSING)):
        raise ValueError("Only ready, failed or interrupted postprocessing can be retried")
    if record.files.captured_at is None:
        raise ValueError("Postprocessing requires captured artifacts")


def verify_processing_files(record):
    """Verify provenance under file ownership, without creating a new baseline."""
    from kkrunner.files.versions import FileState

    manifest = record.files
    if failed := manifest.first_failed_file:
        raise OSError(failed.availability_message or "Output artifacts unavailable")
    if manifest.state is not FileState.CURRENT:
        raise ValueError("Postprocessing requires unchanged captured artifacts")


def processing_claim_fields(record):
    """Validate a processing claim under existing file ownership."""
    check_processing(record)
    verify_processing_files(record)
    return dict(file_state=RunFileState.POSTPROCESSING)


def captured_outcome(files, status):
    """Expose only paths belonging to this calculation's captured artifacts.

    Both a fresh Run and recovered postprocessing use the same provenance
    rules. A skipped remote output must not resolve to an older local file.
    """
    import os
    from kkrunner.runs.base import ExecutionOutcome
    from kkrunner.files.manifest import InputFiles

    outcome = ExecutionOutcome.from_files(files, status)
    if outcome.input_file is not None:
        path = outcome.input_file
        primary = files.input
        if primary is not None and primary.kind in ("tree", "directory"):
            from pathlib import Path
            from kkrunner.files.versions import FileState, directory_state

            current = (any(entry.local_path == path and entry.kind == "directory" for entry in files.inputs)
                       and directory_state(path) is FileState.CURRENT) and all(
                directory_state(entry.local_path) is FileState.CURRENT
                if entry.kind == "directory" else
                entry.version is not None and entry.version.is_current()
                for entry in files.inputs
                if entry.local_path is not None and entry.kind != "pattern"
                and (entry.local_path != path or entry.kind != "directory")
                and (entry.availability_state == "available" or entry.version is not None)
                and Path(entry.local_path).is_relative_to(path)
            )
        elif isinstance(files.inputs, InputFiles):
            version = files.inputs.version(path)
            current = version is not None and version.is_current()
        else:
            current = files.captured_at is None and os.path.isfile(path)
        if not current:
            outcome.input_file = None
    if files.outputs.stdout is None or files.outputs.stdout.version is None:
        outcome.output_file = None
    if files.outputs.stderr is None or files.outputs.stderr.version is None:
        outcome.error_file = None
    return outcome


def complete_processing(record, process_result, *, publish=None):
    """Execute and publish one claimed attempt, without reclassifying a write error."""
    from kkrunner.files.versions import FileState

    try:
        outcome = captured_outcome(record.files, record)
        # Native facts may be refined independently of file ownership, including
        # while the processor claim is being committed. Never invoke a processor
        # for a claim that already contains confirmed cancellation.
        if record.state == RunState.CANCELLED:
            result, fields = outcome, dict(file_state=RunFileState.DONE)
        else:
            result = process_result(outcome)
            if record.files.state is not FileState.CURRENT:
                raise RuntimeError("Historical artifacts changed during postprocessing")
            fields = dict(file_state=RunFileState.POSTPROCESSED)
        error = None
    except BaseException as exc:
        result, error = None, exc
        fields = failed_file_fields(record, exc, phase=FailurePhase.POSTPROCESSING)
    return publish_completion(record, fields, error, result=result, publish=publish,
                              make_outcome=record.state == RunState.CANCELLED)


def publish_file_fields(record, fields, *, publish=None):
    """Publish through the owner; history need not write unchanged facts."""
    if publish is not None:
        return publish(**fields)
    if _has_record_changes(record, fields):
        return record.update_files(**fields)
    return record


def failed_file_fields(record, exc, *, files=None, phase=None):
    """Classify an actual operation failure, preserving captured evidence."""
    if phase is None:
        if record.file_state == RunFileState.POSTPROCESSING:
            phase = FailurePhase.POSTPROCESSING
        else:
            transfers = requires_file_transfer(
                record.execution.target, shared_filesystem=record.files.shared_filesystem,
            )
            phase = collection_failure_phase(transfers, record.file_state)
    fields = dict(file_state=RunFileState.FAILED, file_failure_phase=phase,
                  file_message=str(exc))
    if files is not None:
        fields["files"] = files
    return fields


def publish_completion(record, fields, error=None, *, publish=None, result=None, make_outcome=False):
    """Publish completed file facts, preserving an unconfirmed write as an operation error."""
    if fields is None:
        return None, None, error  # An unconfirmed checkpoint is not a transfer failure.
    if fields["file_state"] == RunFileState.FAILED:
        if error is None:
            error = OSError(fields["file_message"] or "Run file processing failed")
    elif fields["file_state"] == RunFileState.DONE and make_outcome and result is None:
        try:
            result = captured_outcome(fields["files"], record)
        except BaseException as exc:
            fields, error = failed_file_fields(record, exc, files=fields["files"]), exc
    try:
        confirmed = publish_file_fields(record, fields, publish=publish)
    except BaseException as exc:
        # Even when an actual file operation failed, this publication may
        # not have committed its diagnosis. Do not acknowledge the receipt.
        return None, result, exc
    if make_outcome and result is not None:
        # Native evidence may have been refined independently of file ownership.
        result.state, result.return_code = confirmed.state, confirmed.return_code
    return confirmed, result, error


def finish_files(record, *, publish=None, close_error=None, retrieve_ended=True,
                 process_result=None, make_outcome=False):
    """Complete confirmed output under ownership, synchronously.

    The return value is (confirmed record, application result, error). A missing
    record means no completion was confirmed and must not trigger receipt ACK.
    An interrupted collection keeps its committed checkpoint for explicit retry.
    History supplies no processor; a live owner can continue from READY directly.
    """
    if not record.state.is_terminal:
        raise ValueError("Completion requires a confirmed terminal execution state")

    def progress(**fields):
        nonlocal record
        record = (record.update_files(**fields) if publish is None else publish(**fields))
        return record

    try:
        if not record.is_active:
            return record, None, None
        if close_error is not None and not record.file_state.is_finalizing:
            fields = failed_file_fields(record, close_error)
            return publish_completion(record, fields, close_error, publish=publish)
        if record.file_state == RunFileState.WAITING:
            return None, None, None
        if record.file_state not in (RunFileState.READY, RunFileState.POSTPROCESSING):
            fields, error = collect_result_files(
                record, close_error=close_error, publish_progress=progress,
                retrieve_ended=retrieve_ended,
            )
            receipt, result, error = publish_completion(
                record, fields, error, publish=publish, make_outcome=make_outcome,
            )
            if receipt is None or receipt.file_state != RunFileState.READY:
                return receipt, result, error
            record = receipt
        if record.state == RunState.CANCELLED:
            return publish_completion(
                record, dict(file_state=RunFileState.DONE, files=record.files), None,
                publish=publish, make_outcome=make_outcome,
            )
        if record.file_state == RunFileState.POSTPROCESSING:
            return None, None, None
        if process_result is None:
            return record, None, None
        try:
            fields = processing_claim_fields(record)
        except BaseException as exc:
            fields = failed_file_fields(record, exc, phase=FailurePhase.POSTPROCESSING)
            return publish_completion(record, fields, exc, publish=publish)
        claimed = progress(**fields)
        return complete_processing(claimed, process_result, publish=publish)
    except BaseException as exc:
        # In particular, a claim or checkpoint publication can fail after commit.
        # Neither the caller nor this function may manufacture a file failure then.
        return None, None, exc
