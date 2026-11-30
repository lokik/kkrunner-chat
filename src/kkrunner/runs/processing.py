"""Result-processing synchronization contract.

Processing is coordinated by Run and durably claimed by RunManager.
"""


from kkrunner.execution import FailurePhase, NO_EXECUTION_FAILURES, RunFileState


def collection_failure_phase(transfers_files, file_state=RunFileState.COLLECTING):
    if file_state == RunFileState.DISCOVERING:
        return FailurePhase.DISCOVERY
    return FailurePhase.DOWNLOAD if transfers_files else FailurePhase.FILES


def skipped_collection_fields(files, *, transfers_files):
    """No producer ran; skip pending outputs but retain existing file failures."""
    files = files.skip_pending_files()
    failed = files.failed_files
    return dict(
        files=files,
        file_state=RunFileState.FAILED if failed else RunFileState.DONE,
        file_failure_phase=collection_failure_phase(transfers_files) if failed else None,
        file_message=(failed[0].availability_message or "File collection failed") if failed else None,
    )


def collection_fields(files, *, status, processing_required, transfers_files,
                      file_state, collection_error=None):
    """Classify confirmed publication and collection without I/O or persistence."""
    phase = message = None
    state = RunFileState.FAILED
    if status.file_error is not None:
        phase, message = FailurePhase.OUTPUT, status.file_error
        files = files.fail_pending_files(message)
    elif collection_error is not None:
        phase, message = collection_failure_phase(transfers_files, file_state), str(collection_error)
    elif status.failure_phase in NO_EXECUTION_FAILURES:
        return skipped_collection_fields(files, transfers_files=transfers_files)
    elif (failed := files.failed_files):
        phase = collection_failure_phase(transfers_files, file_state)
        message = failed[0].availability_message or "File collection failed"
    elif files.captured_at is None:
        state = file_state
    else:
        state = RunFileState.READY if processing_required else RunFileState.DONE
    return dict(files=files, file_state=state, file_failure_phase=phase, file_message=message)


async def collect_result_files(record, *, session=None, publish_progress=None,
                               retrieve_ended=True):
    """Plan and collect confirmed output under the caller's file ownership.

    Live and historical callers use the committed producer decision. Only
    the live caller can supply a session that already owns application streams.
    Collection takes that ownership on entry, including exceptional exits.
    Do not open a filesystem session if the recorded decision is sufficient.
    The caller publishes the returned fields after its own resource cleanup.
    """
    from subprocess import SubprocessError

    from kkrunner.client.file_session import FileSession

    close_error = None
    if session is not None:
        try:
            session.close()
        except Exception as exc:
            close_error = exc

    status = record.observed_status()
    if not status.state.is_terminal or status.output_pending:
        raise ValueError("File collection requires confirmed terminal output")
    files = record.files
    phase = record.file_state
    transfers = (record.execution.target.transfers_files(shared_filesystem=files.shared_filesystem)
                 if session is None else not session.files_are_local)

    def classify(files, error=None):
        return collection_fields(
            files, status=status, processing_required=record.processing_required,
            collection_error=error, transfers_files=transfers, file_state=phase,
        )

    fields = classify(files)
    if close_error is not None:
        if status.file_error is not None:
            # A stream-close error cannot replace the producer error.
            return fields, OSError(status.file_error)
        return classify(files.fail_pending_files(str(close_error)), close_error), close_error
    if not fields["file_state"].is_finalizing or (transfers and not retrieve_ended):
        return fields, None

    error = None
    if session is None:
        try:
            session = FileSession.from_attachment(record.execution.target, record.execution, files)
        except (OSError, SubprocessError, RuntimeError, ValueError) as exc:
            error = exc
            files = files.fail_pending_files(str(exc))
    if session is not None:
        try:
            if phase == RunFileState.DISCOVERING:
                await session.discover_async(status)
                # The state and the complete selected file set form one durable
                # checkpoint. No collection I/O precedes that commit.
                if publish_progress is not None:
                    publish_progress(files=session.files, file_state=RunFileState.COLLECTING)
                elif record.store is not None:
                    raise RuntimeError("Tracked discovery requires a file progress owner")
                phase = RunFileState.COLLECTING
            await session.finalize_async(
                status, sync=record.durable, digest_regular_files=record.requires_file_digests,
            )
        except Exception as exc:
            error = exc
        except BaseException:
            # A cancelled collection may already have published concrete
            # results. Preserve that progress even for a lazy session.
            if phase == RunFileState.COLLECTING and publish_progress is not None:
                publish_progress(files=session.files, file_state=phase)
            raise
        files = session.files

    fields = classify(files, error)
    if fields["file_state"].is_finalizing:
        raise RuntimeError("Successful file collection did not capture its artifacts")
    return fields, error


class ProcessingPending(RuntimeError):
    """Execution finished, but this observer does not own result processing."""


def check_processing(record, *, retry=False):
    """Validate the phase before claiming or using captured results."""
    if not record.processing_required or not record.state.is_terminal:
        raise ValueError("Processing requires an ended calculation and a declared processor")
    if retry:
        if not (record.file_state in (RunFileState.READY, RunFileState.POSTPROCESSING)
                or (record.file_state == RunFileState.FAILED
                    and record.file_failure_phase == FailurePhase.POSTPROCESSING)):
            raise ValueError("Only ready, failed or interrupted postprocessing can be retried")
    elif record.file_state != RunFileState.READY:
        raise ProcessingPending("Run files are not awaiting processing")
    if record.files.captured_at is None:
        raise ValueError("Postprocessing requires captured artifacts")


def verify_processing_files(record):
    """Verify provenance under file ownership, without creating a new baseline."""
    from kkrunner.files.versions import FileState

    manifest = record.files
    if failed := manifest.failed_files:
        raise OSError(failed[0].availability_message or "Output artifacts unavailable")
    if any(v.state() is not FileState.CURRENT for v in manifest.output_versions):
        raise ValueError("Postprocessing requires unchanged captured artifacts")


def begin_processing(record, *, retry=False):
    """Enter postprocessing when the caller already owns the files."""
    check_processing(record, retry=retry)
    verify_processing_files(record)
    return record.update_files(file_state=RunFileState.POSTPROCESSING)


def captured_outcome(files, status):
    """Expose only paths belonging to this calculation's captured artifacts.

    Both a fresh Run and recovered postprocessing use the same provenance
    rules. A skipped remote output must not resolve to an older local file.
    """
    import os
    from kkrunner.runs.base import ExecutionOutcome

    outcome = ExecutionOutcome.from_files(files, status)
    if outcome.input_file is not None:
        path = os.path.abspath(outcome.input_file)
        if files.input is not None and files.input.kind == "directory":
            from pathlib import Path

            members = [entry for entry in files.input_entries
                       if entry.local_path is not None and Path(entry.local_path).is_relative_to(path)
                       and not files.is_pattern(entry)]
            versions = {os.fspath(version.path): version for version in files.input_versions}
            current = os.path.isdir(path) and not os.path.islink(path) and all(
                os.path.isdir(entry.local_path) and not os.path.islink(entry.local_path)
                if entry.kind == "directory" else
                entry.local_path in versions and versions[entry.local_path].is_current()
                for entry in members
                if entry.availability_state == "available" or entry.local_path in versions
            )
        elif files.captured_at is None and not files.input_versions:
            current = os.path.isfile(path)
        else:
            version = files.input_version(path)
            current = version is not None and version.is_current()
        if not current:
            outcome.input_file = None
    streams = {name: os.path.abspath(path) for name in ("output_file", "error_file")
               if (path := getattr(outcome, name)) is not None}
    if streams:
        captured = set(streams.values()).intersection(os.path.abspath(v.path) for v in files.output_versions)
        for name, path in streams.items():
            if path not in captured:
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
