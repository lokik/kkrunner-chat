"""Read-only observation of a recorded execution, without lifecycle ownership."""

import os

from kkrunner.backends.support.messages import status_reply
from kkrunner.files.fingerprints import FileFingerprint
from kkrunner.files.paths import open_regular_file
from kkrunner.files.streams import select_stream_paths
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
    from kkrunner.backends.contracts import decode_job_status
    from kkrunner.client.backend_execution import query_native_status

    reply, = query_native_status(
        execution.backend.implementation, execution.target, [execution.backend_id],
    )
    return record_facts(record, status=decode_job_status(reply))


def follow_record(record, on_output, *, from_start=False):
    """Observe native output or replay captured streams without updating history.

    The synchronous on_output callback receives (bytes, "out" or "err").
    Historical replay is limited to captured versions still current on the
    local filesystem; only live native observation enters the client loop.
    """
    if record.state.is_terminal and (record.files.captured_at is not None or not record.is_active):
        if from_start:
            entries = {kind: entry for kind, entry in (
                ("out", record.files.stdout), ("err", record.files.stderr),
            ) if entry is not None and entry.version is not None}
            paths = select_stream_paths({
                kind: os.path.abspath(entry.local_path) for kind, entry in entries.items()
            })
            sources, limits = {}, {}
            try:
                # Pin and verify the whole selection before emitting bytes.
                for kind, path in paths.items():
                    version = entries[kind].version
                    current = version.current()
                    if current != version or current.fingerprint is None:
                        raise ValueError(f"Captured output has changed or is unavailable: {path}")
                    try:
                        sources[kind], info = open_regular_file(path)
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

    stdout, stderr = record.files.stream_paths(remote=not execution.target.is_local)
    from kkrunner.client.backend_execution import follow_native
    from kkrunner.support.client_loop import run_on_client_loop_sync

    return run_on_client_loop_sync(
        follow_native, execution.backend.implementation, execution.target,
        execution.backend_id, on_output, stdout_path=stdout, stderr_path=stderr,
        stdout_offset=0 if from_start and stdout is not None else None,
        stderr_offset=0 if from_start and stderr is not None else None,
    )
