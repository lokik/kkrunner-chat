"""Read-only observation of a recorded execution, without lifecycle ownership."""

import os

from kkrunner.targets.contracts import Operation


def _native_facts(status):
    return {
        "state": status.state.value, "return_code": status.return_code,
        "error": status.message,
        "failure_phase": None if status.failure_phase is None else status.failure_phase.value,
    }


def record_facts(record, *, status=None):
    return {
        **_native_facts(record if status is None else status),
        "file_state": record.file_state.value,
        "file_failure_phase": None if record.file_failure_phase is None else record.file_failure_phase.value,
        "file_error": record.file_message,
    }


async def status_record(record):
    """Observe native status without modifying history or collecting files.

    Use recorded facts when the execution is terminal, not submitted, or
    cannot be independently observed with the recorded configuration.
    """
    from kkrunner.backends.contracts import BackendCapability

    if record.state.is_terminal:
        return record_facts(record)
    execution = record.execution
    if (execution.backend_id is None or not execution.available
            or BackendCapability.STATUS not in execution.backend.supports):
        return record_facts(record)
    from kkrunner.client.backend_execution import status_or_unknown

    status = await status_or_unknown(execution.target.call(
        Operation.for_backend(execution.backend.implementation, "status"),
        execution.backend_id,
    ))
    return record_facts(record, status=status)


async def follow_record(record, on_output, *, from_start=False):
    """Observe native output or replay captured streams without updating history.

    on_output receives (bytes, "out" or "err"). Historical replay is limited
    to captured versions still current on the local filesystem.
    """
    if record.state.is_terminal and (record.files.captured_at is not None or not record.is_active):
        if from_start:
            streams = {}
            for path, kind in zip(record.files.stream_paths(), ("out", "err")):
                if path is not None:
                    streams.setdefault(os.path.abspath(path), kind)
            if streams:
                # Replay only the named streams, not every captured result.
                versions = {path: version for version in record.files.output_versions
                            if (path := os.path.abspath(version.path)) in streams}
                # Validate all captured streams before emitting any bytes.
                for path in streams:
                    if path in versions and not versions[path].is_current():
                        raise ValueError(f"Captured output has changed or is unavailable: {path}")
                for path, kind in streams.items():
                    if path in versions:
                        with open(path, "rb") as source:
                            while data := source.read(65536):
                                on_output(data, kind)
        return record_facts(record)

    execution = record.execution
    if execution.backend_id is None:
        raise RuntimeError("Run has not been submitted")
    if not execution.available:
        raise ValueError("Unsupported backend or transport; only local history is available")

    stdout, stderr = record.files.stream_paths(remote=not execution.target.is_local)
    from kkrunner.client.backend_execution import follow_native

    return await follow_native(
        execution.backend.implementation, execution.target,
        execution.backend_id, on_output, stdout_path=stdout, stderr_path=stderr,
        stdout_offset=0 if from_start and stdout is not None else None,
        stderr_offset=0 if from_start and stderr is not None else None,
    )
