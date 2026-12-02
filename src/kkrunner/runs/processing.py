"""Shared file completion under an already-owned RunRecord.

Live and historical callers own their resources and storage boundaries.
"""


from kkrunner.execution import FailurePhase, NO_EXECUTION_FAILURES, RunFileState, RunState
from kkrunner.files.transport import requires_file_transfer
from kkrunner.files.operations import FileOperations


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

    The callback receives the selected input path (or None) and the pre-read
    FileOperations. Inspection needs only stdout; full processing needs all
    outputs. Post-checks always observe fresh facts.
    """
    from kkrunner.files.versions import FileState, current_input_file

    outputs = files.outputs
    if outputs.captured_at is None:
        raise CapturedResultUnavailable("Captured output is unavailable: no authoritative file snapshot")
    if primary_only:
        stdout = outputs.stdout
        if stdout is None or stdout.local_path is None or stdout.version is None:
            raise CapturedResultUnavailable("output result file is unavailable")

    operations = FileOperations()

    def verify(observe=None):
        if primary_only:
            state = stdout.version.state(stdout.local_path, observe=observe)
        else:
            if (failed := outputs.first_failed_file):
                raise OSError(failed.availability_message or "Output files unavailable")
            state = outputs.state(observe)
        if state is not FileState.CURRENT:
            raise ValueError(f"Postprocessing requires unchanged captured files ({state.value})")

    try:
        verify(operations.fingerprint)
    except (OSError, ValueError) as exc:
        if primary_only:
            raise CapturedResultUnavailable(f"historical output is unavailable: {exc}") from exc
        raise
    input_file = current_input_file(files, observe=operations.fingerprint)
    try:
        result = read(input_file, operations)
    finally:
        operations.invalidate()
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
        lambda input_file, operations: process_result(ExecutionOutcome(
            files=record.files, input_file=input_file, state=record.state,
            return_code=record.return_code, include_error=not primary_only, file_operations=operations,
        )),
        primary_only=primary_only,
    )


def complete_processing(record, process_result, *, publish=None):
    """Publish a completed attempt; interruption retains its processing claim."""
    if record.file_state == RunFileState.DONE:
        # The claim settled a cancelled calculation without starting processing.
        return record, captured_outcome(record)
    try:
        result = read_captured_result(record, process_result)
    except Exception as exc:
        (publish or record.update_files)(file_state=RunFileState.FAILED,
                                        file_failure_phase=FailurePhase.POSTPROCESSING, file_message=str(exc))
        raise
    return (publish or record.update_files)(file_state=RunFileState.POSTPROCESSED), result


def finish_files(record, *, publish=None, close_error=None, collect=True, retrieve_ended=True):
    """Settle confirmed file collection, independently of application processing.

    With collect=False, settle only known facts without filesystem collection.
    Return (confirmed record, error). Interrupted or unconfirmed writes raise,
    retaining their recoverable checkpoint.
    """
    from kkrunner.client.file_session import validate_collection, discover_results, collect_results

    if not record.state.is_terminal:
        raise ValueError("Completion requires a confirmed terminal execution state")
    if not record.file_state.is_finalizing:
        # A late cancellation of an already captured result is the only
        # remaining completion work outside discovery and collection.
        if close_error is None and record.collection_phase():
            record = (publish or record.update_files)(file_state=RunFileState.DONE)
        return record, close_error if record.is_active else None

    error, observed = close_error, None
    files, target = record.files, record.execution.target
    fields = record.collection_fields(collection_error=error)
    if fields is None:
        if not collect or not target.available or (
            not retrieve_ended and requires_file_transfer(target, shared_filesystem=files.shared_filesystem)
        ):
            return record, None
        discovering = files.outputs.declarations is not None
        try:
            validate_collection(target, files)
            if discovering:
                stream_decision = None
                if record.failure_phase in (FailurePhase.FILES, FailurePhase.OUTPUT):
                    stream_decision = "failed", record.message or "Output publication failed"
                elif record.state == RunState.FAILED and record.failure_phase != FailurePhase.EXECUTION:
                    stream_decision = "skipped", None
                files, error, observed = discover_results(
                    target, files, require_outputs=record.state == RunState.FINISHED and record.return_code == 0,
                    local_stream_decision=stream_decision,
                )
        except Exception as exc:
            files, error = None, exc
        if discovering and error is None:
            record = (publish or record.update_files)(files=files)
            files = record.files

        # A newly confirmed no-producer outcome must not start transfer.
        if error is None and record.failure_phase not in NO_EXECUTION_FAILURES:
            files, error = collect_results(
                target, files, sync=record.durable,
                digest_regular_files=record.requires_file_digests, observed=observed if record.requires_file_digests else None,
            )
            if error is not None and not isinstance(error, Exception):
                if files is not record.files:
                    (publish or record.update_files)(files=files)
                raise error
        fields = record.collection_fields(files=files, collection_error=error)
        if fields is None:
            raise RuntimeError("Successful file collection did not capture its files")

    record = (publish or record.update_files)(**fields)
    if record.file_state == RunFileState.FAILED and (
            error is None or record.file_failure_phase == FailurePhase.OUTPUT):
        error = OSError(record.file_message if record.file_message is not None else "Run file processing failed")
    return record, error
