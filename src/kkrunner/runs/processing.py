"""Result-processing synchronization contract.

Processing is coordinated by Run and durably claimed by RunManager.
"""


from kkrunner.execution import FailurePhase, NO_EXECUTION_FAILURES, RunFileState, RunState
from kkrunner.files.transport import requires_file_transfer


def collection_failure_phase(transfers_files, file_state=RunFileState.COLLECTING):
    if file_state == RunFileState.DISCOVERING:
        return FailurePhase.DISCOVERY
    return FailurePhase.DOWNLOAD if transfers_files else FailurePhase.FILES


def skipped_collection_fields(files, *, transfers_files):
    """No producer ran; skip pending outputs but retain existing file failures."""
    files = files.skip_pending_files()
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
        files = files.fail_pending_files(message)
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
    Do not open a filesystem session if the recorded decision is sufficient.
    The caller publishes the returned fields after its own resource cleanup.
    None fields mean a checkpoint write failed, not a file collection failure.
    """
    from subprocess import SubprocessError

    from kkrunner.client.file_session import FileSession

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
            record, files=files.fail_pending_files(str(close_error)), collection_error=close_error,
        ), close_error
    if not fields["file_state"].is_finalizing or (transfers and not retrieve_ended):
        return fields, None

    try:
        session = FileSession.from_attachment(record.execution.target, files)
    except (OSError, SubprocessError, RuntimeError, ValueError) as exc:
        return collection_fields(
            record, files=files.fail_pending_files(str(exc)), collection_error=exc,
        ), exc

    # Only the existing file I/O interface needs the status projection.
    status = record.observed_status()
    error = None
    try:
        if phase == RunFileState.DISCOVERING:
            session.discover(status)
            # The state and the complete selected file set form one durable
            # checkpoint. No collection I/O precedes that commit.
            if publish_progress is not None:
                try:
                    publish_progress(files=session.files, file_state=RunFileState.COLLECTING)
                except BaseException as exc:
                    # Do not publish a second, classified outcome over an
                    # unconfirmed discovery checkpoint, including interruption.
                    return None, exc
            elif record.store is not None:
                raise RuntimeError("Tracked discovery requires a file progress owner")
            phase = RunFileState.COLLECTING
        session.finalize(
            status, sync=record.durable, digest_regular_files=record.requires_file_digests,
        )
    except Exception as exc:
        error = exc
    except BaseException:
        # Preserve concrete progress before propagating interruption.
        if phase == RunFileState.COLLECTING and publish_progress is not None:
            try:
                publish_progress(files=session.files, file_state=phase)
            except BaseException as exc:
                return None, exc
        raise

    fields = collection_fields(record, files=session.files, file_state=phase, collection_error=error)
    if fields["file_state"].is_finalizing:
        raise RuntimeError("Successful file collection did not capture its artifacts")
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


def begin_processing(record):
    """Enter postprocessing when the caller already owns the files."""
    check_processing(record)
    verify_processing_files(record)
    return record.update_files(file_state=RunFileState.POSTPROCESSING)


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
        path = os.path.abspath(outcome.input_file)
        primary = files.input
        if primary is not None and primary.kind in ("tree", "directory"):
            from pathlib import Path
            from kkrunner.files.versions import FileState, directory_state

            members = [entry for entry in files.inputs
                       if entry.local_path is not None and Path(entry.local_path).is_relative_to(path)
                       and entry.kind != "pattern"]
            current = (any(entry.local_path == path and entry.kind == "directory" for entry in members)
                       and directory_state(path) is FileState.CURRENT) and all(
                directory_state(entry.local_path) is FileState.CURRENT
                if entry.kind == "directory" else
                entry.version is not None and entry.version.is_current()
                for entry in members
                if (entry.local_path != path or entry.kind != "directory")
                and (entry.availability_state == "available" or entry.version is not None)
            )
        elif not isinstance(files.inputs, InputFiles) and files.captured_at is None:
            current = os.path.isfile(path)
        else:
            version = files.input_version(path)
            current = version is not None and version.is_current()
        if not current:
            outcome.input_file = None
    if files.stdout is None or files.stdout.version is None:
        outcome.output_file = None
    if files.stderr is None or files.stderr.version is None:
        outcome.error_file = None
    return outcome


def process_captured_outcome(record, process_result):
    """Return the result, completion fields and error of one claimed attempt.

    The caller owns the reservation and has verified the captured files.
    Every exception after the claim is a processor failure, even a
    ProcessingPending raised by application code. The owner publishes the
    fields before releasing its reservation.
    """
    from kkrunner.files.versions import FileState

    try:
        outcome = captured_outcome(record.files, record)
        # Native facts may be refined independently of file ownership, including
        # while the processor claim is being committed. Never invoke a processor
        # for a claim that already contains confirmed cancellation.
        if record.state == RunState.CANCELLED:
            return outcome, dict(file_state=RunFileState.DONE), None
        result = process_result(outcome)
        if record.files.state is not FileState.CURRENT:
            raise RuntimeError("Historical artifacts changed during postprocessing")
    except BaseException as exc:
        return None, dict(file_state=RunFileState.FAILED,
                          file_failure_phase=FailurePhase.POSTPROCESSING,
                          file_message=str(exc)), exc
    return result, dict(file_state=RunFileState.POSTPROCESSED), None
