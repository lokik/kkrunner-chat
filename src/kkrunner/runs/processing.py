"""Result-processing synchronization contract.

Processing is coordinated by Run and durably claimed by RunManager.
"""


from kkrunner.execution import FailurePhase, NO_EXECUTION_FAILURES, RunFileState


def collection_failure_phase(transfers_files):
    return FailurePhase.DOWNLOAD if transfers_files else FailurePhase.FILES


def collection_fields(files, *, processing_required, failure_phase, transfers_files,
                      file_error=None, collection_error=None):
    """Classify confirmed publication and collection without I/O or persistence."""
    phase = message = None
    state = RunFileState.FAILED
    if file_error is not None:
        phase, message = FailurePhase.OUTPUT, file_error
        files = files.fail_pending_files(message)
    elif collection_error is not None:
        phase, message = collection_failure_phase(transfers_files), str(collection_error)
    elif failure_phase in NO_EXECUTION_FAILURES:
        files, state = files.skip_pending_files(), RunFileState.DONE
    elif files.failed_files:
        phase = collection_failure_phase(transfers_files)
        message = files.availability_message or "File collection failed"
    elif files.captured_at is None:
        state = RunFileState.COLLECTING
    else:
        state = RunFileState.READY if processing_required else RunFileState.DONE
    return dict(files=files, file_state=state, file_failure_phase=phase, file_message=message)


class ProcessingPending(RuntimeError):
    """Execution finished, but this observer does not own result processing."""


def captured_outcome(files, status):
    """Expose only paths belonging to this calculation's captured files.

    Both a fresh Run and recovered postprocessing use the same provenance
    rules. A skipped remote output must not resolve to an older local file.
    """
    import os
    from kkrunner.files.availability import file_is_current
    from kkrunner.runs.base import ExecutionOutcome

    outcome = ExecutionOutcome.from_files(files, status)
    if not file_is_current(files, outcome.input_file, files.input_versions):
        outcome.input_file = None
    paths = {name: os.path.abspath(path)
             for name in ("output_file", "error_file")
             if (path := getattr(outcome, name)) is not None}
    missing = set(paths.values())
    if missing:
        for version in files.output_versions:
            missing.discard(os.path.abspath(version.path))
            if not missing:
                break
        for name, path in paths.items():
            if path in missing:
                setattr(outcome, name, None)
    return outcome


def process_captured_outcome(record, process_result):
    """Process the claimed manifest and verify its files after the callback.

    The caller owns the file reservation and has already checked the captured
    artifacts. Other observers may change native facts or project membership,
    not the captured file manifest.
    """
    from kkrunner.files.versions import FileState

    result = process_result(captured_outcome(record.files, record))
    if any(v.state() is not FileState.CURRENT for v in record.files.output_versions):
        raise RuntimeError("Historical artifacts changed during postprocessing")
    return result
