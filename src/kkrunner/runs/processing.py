"""Shared file completion under an already-owned RunRecord.

Live and historical callers own their resources and storage boundaries.
"""


from kkrunner.execution import FailurePhase, NO_EXECUTION_FAILURES, RunFileState, RunState
from kkrunner.files.transport import requires_file_transfer
from kkrunner.runs.records import _has_record_changes


def collection_failure_phase(target, files, file_state=RunFileState.COLLECTING):
    if file_state == RunFileState.DISCOVERING:
        return FailurePhase.DISCOVERY
    return (FailurePhase.DOWNLOAD if requires_file_transfer(target, shared_filesystem=files.shared_filesystem)
            else FailurePhase.FILES)


def skipped_collection_fields(target, files, *, preprocessing_error=None):
    """Settle unused outputs, retaining a preparation error or an existing file failure."""
    files = files.with_outputs(files.outputs.publish_results(pending=("skipped", None)))
    failed = files.outputs.first_failed_file
    phase, message = None, None
    if preprocessing_error is not None:
        phase, message = FailurePhase.PREPROCESSING, preprocessing_error
    elif failed:
        phase = collection_failure_phase(target, files)
        message = failed.availability_message or "File collection failed"
    return dict(files=files, file_state=RunFileState.FAILED if phase is not None else RunFileState.DONE,
                file_failure_phase=phase, file_message=message)


def collection_fields(record, *, files=None, collection_error=None):
    """Classify committed producer facts and optional new file progress."""
    producer_error = record.file_message if record.file_failure_phase == FailurePhase.OUTPUT else None
    if files is None:
        files = record.files
        if collection_error is not None and producer_error is None:
            files = files.with_outputs(files.outputs.publish_results(pending=("failed", str(collection_error))))
    target = record.execution.target
    phase = message = None
    state = RunFileState.FAILED
    if producer_error is not None:
        phase, message = FailurePhase.OUTPUT, producer_error
        files = files.with_outputs(files.outputs.publish_results(pending=("failed", message)))
    elif collection_error is not None:
        phase, message = collection_failure_phase(target, files, record.file_state), str(collection_error)
    elif record.failure_phase in NO_EXECUTION_FAILURES:
        return skipped_collection_fields(target, files)
    elif (failed := files.outputs.first_failed_file):
        phase = collection_failure_phase(target, files, record.file_state)
        message = failed.availability_message or "File collection failed"
        files = files.with_outputs(files.outputs.publish_results(pending=("failed", message)))
    elif files.outputs.captured_at is None:
        state = record.file_state
    else:
        state = (RunFileState.READY if record.processing_required and record.state != RunState.CANCELLED
                 else RunFileState.DONE)
    return dict(files=files, file_state=state, file_failure_phase=phase, file_message=message)


class ProcessingPending(RuntimeError):
    """Execution finished, but this observer does not own result processing."""


class CapturedResultUnavailable(RuntimeError):
    """The selected captured result cannot be read from its original files."""


def captured_outcome(record, *, include_error=True):
    """Expose confirmed native facts and selected captured named files."""
    from kkrunner.runs.base import ExecutionOutcome
    from kkrunner.files.versions import current_input_file

    if not record.state.is_terminal:
        return ExecutionOutcome(state=record.state, return_code=record.return_code)

    return ExecutionOutcome(files=record.files, input_file=current_input_file(record.files),
                            include_error=include_error,
                            state=record.state, return_code=record.return_code)


def read_captured_files(files, read, *, primary_only=False):
    """Read captured membership with one pre/post check, independent of execution.

    The callback receives the original input path selected for this read, or
    None. Inspection needs only stdout; full processing needs all outputs.
    """
    from kkrunner.files.versions import FileState, current_input_file

    outputs = files.outputs
    if outputs.captured_at is None:
        raise CapturedResultUnavailable("Captured output is unavailable: no authoritative file snapshot")
    if primary_only:
        stdout = outputs.stdout
        if stdout is None or stdout.local_path is None or stdout.version is None:
            raise CapturedResultUnavailable("output result file is unavailable")

    def verify():
        if primary_only:
            state = stdout.version.state(stdout.local_path)
        else:
            if (failed := outputs.first_failed_file):
                raise OSError(failed.availability_message or "Output files unavailable")
            state = outputs.state
        if state is not FileState.CURRENT:
            raise ValueError(f"Postprocessing requires unchanged captured files ({state.value})")

    try:
        verify()
    except (OSError, ValueError) as exc:
        if primary_only:
            raise CapturedResultUnavailable(f"historical output is unavailable: {exc}") from exc
        raise
    input_file = current_input_file(files)
    result = read(input_file)
    try:
        verify()
    except (OSError, ValueError) as exc:
        raise CapturedResultUnavailable(
            "historical output disappeared or changed during parsing" if primary_only
            else "Historical files changed during postprocessing"
        ) from exc
    if (primary_only or input_file is not None) and current_input_file(files) != input_file:
        raise CapturedResultUnavailable(
            "historical input changed during parsing" if primary_only
            else "Original input changed during postprocessing"
        )
    return result


def read_captured_result(record, process_result, *, primary_only=False):
    """Apply the execution contract, then read the same captured file model."""
    from kkrunner.runs.base import ExecutionOutcome

    if not record.state.is_terminal or record.failure_phase in NO_EXECUTION_FAILURES:
        raise CapturedResultUnavailable("Captured output is unavailable: no authoritative file snapshot")

    return read_captured_files(
        record.files,
        lambda input_file: process_result(ExecutionOutcome(
            files=record.files, input_file=input_file, state=record.state,
            return_code=record.return_code, include_error=not primary_only,
        )),
        primary_only=primary_only,
    )


def complete_processing(record, process_result, *, publish=None):
    """Publish a completed attempt; interruption retains its processing claim."""
    if record.file_state == RunFileState.DONE:
        # The claim settled a cancelled calculation without starting processing.
        return record, None, None
    result = error = None
    try:
        result = read_captured_result(record, process_result)
    except Exception as exc:
        fields = dict(file_state=RunFileState.FAILED, file_failure_phase=FailurePhase.POSTPROCESSING,
                      file_message=str(exc))
        result, error = None, exc
    else:
        fields = dict(file_state=RunFileState.POSTPROCESSED)
    return publish_file_fields(record, fields, publish=publish), result, error


def publish_file_fields(record, fields, *, publish=None):
    """Publish changed file facts through either owner, never a no-op transaction."""
    if not _has_record_changes(record, fields):
        return record
    return (publish or record.update_files)(**fields)


def finish_files(record, *, publish=None, close_error=None, collect=True, retrieve_ended=True):
    """Settle confirmed file collection, independently of application processing.

    With collect=False, settle only known facts without filesystem collection.
    Return (confirmed record, error). Interrupted or unconfirmed writes raise,
    retaining their recoverable checkpoint.
    """
    from subprocess import SubprocessError
    from kkrunner.client.file_session import validate_collection, discover_results, collect_results

    if not record.state.is_terminal:
        raise ValueError("Completion requires a confirmed terminal execution state")
    if not record.is_active:
        return record, None
    if record.file_state == RunFileState.WAITING or (
            close_error is not None and not record.file_state.is_finalizing):
        # Observer cleanup cannot settle unconfirmed producer publication
        # or fail an application processing attempt that it did not run.
        return record, close_error

    error = close_error
    if record.file_state not in (RunFileState.READY, RunFileState.POSTPROCESSING):
        files, target = record.files, record.execution.target
        fields = collection_fields(record, collection_error=error)
        if collect and fields["file_state"].is_finalizing and target.available and (
            retrieve_ended or not requires_file_transfer(target, shared_filesystem=files.shared_filesystem)
        ):
            try:
                validate_collection(target, files)
            except (OSError, SubprocessError, RuntimeError, ValueError) as exc:
                files, error = None, exc

            if error is None and record.file_state == RunFileState.DISCOVERING:
                stream_decision = None
                if record.failure_phase in (FailurePhase.FILES, FailurePhase.OUTPUT):
                    stream_decision = "failed", record.message or "Output publication failed"
                elif record.state == RunState.FAILED and record.failure_phase != FailurePhase.EXECUTION:
                    stream_decision = "skipped", None
                try:
                    files, error = discover_results(
                        target, files, require_outputs=record.state == RunState.FINISHED and record.return_code == 0,
                        local_stream_decision=stream_decision,
                    )
                except Exception as exc:
                    files, error = None, exc
                if error is None:
                    record = publish_file_fields(
                        record, dict(files=files, file_state=RunFileState.COLLECTING), publish=publish,
                    )
                    files = record.files
                elif not isinstance(error, Exception):
                    raise error

            # A newly confirmed no-producer outcome must not start transfer.
            if error is None and record.failure_phase not in NO_EXECUTION_FAILURES:
                try:
                    files, error = collect_results(
                        target, files, sync=record.durable,
                        digest_regular_files=record.requires_file_digests,
                    )
                except Exception as exc:
                    files, error = None, exc
                if error is not None and not isinstance(error, Exception):
                    publish_file_fields(record, dict(files=files, file_state=RunFileState.COLLECTING), publish=publish)
                    raise error
            fields = collection_fields(record, files=files, collection_error=error)
            if fields["file_state"].is_finalizing:
                raise RuntimeError("Successful file collection did not capture its files")

        record = publish_file_fields(record, fields, publish=publish)
        if record.file_state == RunFileState.FAILED and (
                error is None or record.file_failure_phase == FailurePhase.OUTPUT):
            error = OSError(record.file_message if record.file_message is not None else "Run file processing failed")
        if error is not None or record.file_state != RunFileState.READY:
            return record, error
    if record.state == RunState.CANCELLED:
        record = publish_file_fields(record, dict(file_state=RunFileState.DONE), publish=publish)
    return record, None
