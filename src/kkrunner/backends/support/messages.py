"""JSON-compatible arguments and replies of static target operations.

These values cross both local and SSH invocation boundaries. They contain
paths and opaque handles, never client file manifests or live I/O objects.
"""

from __future__ import annotations

import os
from typing import List, Optional, TypedDict

from kkrunner.execution import RunState, validate_command, validate_mpi_options
from kkrunner.support.decorators import depends_on, portable


class BackendOptions(TypedDict, total=False):
    executor_name: str
    url: Optional[str]


class MpiOptions(TypedDict, total=False):
    required: bool
    autodetect: bool
    launcher: List[str]
    process_count: Optional[int]
    warning: bool


class _CommandRequest(TypedDict):
    directory: str
    argv: List[str]


class ExecutionRequest(_CommandRequest, total=False):
    backend_options: BackendOptions
    submission_key: Optional[str]
    detached: bool
    mpi_argv: Optional[List[str]]
    mpi_uses_stdin: bool
    mpi: MpiOptions
    stdin: Optional[str]
    input_file: Optional[str]
    output_file: Optional[str]
    error_file: Optional[str]
    protected_files: List[str]
    protected_patterns: List[str]
    output_declarations: List[List[str]]


class _StatusFacts(TypedDict):
    state: str
    return_code: Optional[int]
    failure_phase: Optional[str]
    error: Optional[str]


class StatusReply(_StatusFacts, total=False):
    output_pending: Optional[bool]
    file_error: str


class ObservationReply(StatusReply, total=False):
    # Per invocation, never part of a native status or durable receipt.
    output_drained: bool
    output_error: str
    mpi_warning: str


class ExecutionReply(ObservationReply):
    remote_id: Optional[str]


class _RecoveryIdentity(TypedDict):
    remote_id: str


class RecoveryReceipt(_RecoveryIdentity, total=False):
    # A status observed in the same native query as the recovered identity.
    status: StatusReply


class SubmissionReply(StatusReply):
    remote_id: str


RecoveryReply = Optional[RecoveryReceipt]


def normalize_request(request: ExecutionRequest) -> ExecutionRequest:
    """Validate target-only values and resolve paths relative to its directory.

    This is a JSON request throughout, never a client ExecutionSpec. Validation
    and normalization do not create directories or modify any target files.
    """
    if "launch" in request or "staging" in request:
        raise ValueError("Target requests accept MPI options, not client staging configuration")
    result = dict(request)
    directory = request["directory"]
    if not isinstance(directory, str) or not directory:
        raise ValueError("Execution directory must be a nonempty string")
    directory = os.path.abspath(os.path.expanduser(directory))
    result["directory"] = directory

    def command(value):
        validate_command(value)
        if not value or not value[0]:
            raise ValueError("Execution commands must not be empty")
        return value if isinstance(value, list) else list(value)

    result["argv"] = command(request["argv"])
    result["mpi_argv"] = None if request.get("mpi_argv") is None else command(request["mpi_argv"])
    mpi = request.get("mpi", {})
    validate_mpi_options(**mpi)
    result["mpi"] = (dict(mpi, launcher=list(mpi["launcher"]))
                     if isinstance(mpi.get("launcher"), tuple) else mpi)
    for name, default in (("mpi_uses_stdin", True), ("detached", True)):
        value = request.get(name, default)
        if type(value) is not bool:
            raise TypeError(f"{name} must be bool")
        result[name] = value

    def path(value, *, required=False):
        if value is None and not required:
            return None
        if not isinstance(value, str) or not value:
            raise ValueError("Target file paths must be nonempty strings")
        return os.path.abspath(os.path.join(directory, value))

    for name in ("input_file", "stdin", "output_file", "error_file"):
        result[name] = path(request.get(name))
    for name in ("protected_files", "protected_patterns"):
        values = request.get(name, ())
        if not isinstance(values, (list, tuple)):
            raise TypeError(f"{name} must be a list of target paths")
        result[name] = list(dict.fromkeys(path(value, required=True) for value in values))
    if "output_files" in request or "output_directories" in request:
        raise ValueError("Target requests require typed output_declarations")
    declarations = request.get("output_declarations", ())
    if not isinstance(declarations, (list, tuple)):
        raise TypeError("output_declarations must be a list of path/kind pairs")
    outputs = {}
    for item in declarations:
        if (not isinstance(item, (list, tuple)) or len(item) != 2
                or item[1] not in ("file", "directory", "pattern", "tree")):
            raise ValueError("Invalid output declaration kind or pair")
        outputs[path(item[0], required=True), item[1]] = None
    result["output_declarations"] = [list(item) for item in outputs]
    return result


@portable
def status_reply(
    state: RunState | str, return_code: Optional[int] = None, *,
    failure_phase: Optional[str] = None, error: Optional[str] = None,
    output_pending: Optional[bool] = False, file_error: Optional[str] = None,
) -> StatusReply:
    """Encode pure backend facts, including source-portable string states."""
    from enum import Enum

    reply = {
        "state": state.value if isinstance(state, Enum) else state,
        "return_code": return_code,
        "failure_phase": failure_phase.value if isinstance(failure_phase, Enum) else failure_phase,
        "error": error,
    }
    if output_pending is not False:
        reply["output_pending"] = output_pending
    if file_error is not None:
        reply["file_error"] = file_error
    return reply


@portable
@depends_on(status_reply)
def process_exit_reply(code, *, cancelled=False):
    """Classify a confirmed owned process exit, independently of output delivery."""
    if cancelled:
        return status_reply("cancelled", code)
    if code == 0:
        return status_reply("finished", code)
    return status_reply("failed", code, failure_phase="execution",
                        error=f"Process exited with status {code}")


@portable
def validate_status_ids(remote_ids):
    if not isinstance(remote_ids, (list, tuple)) or any(
        not isinstance(identity, str) or not identity for identity in remote_ids
    ):
        raise ValueError("Status requires a list of nonempty native identities")


@portable
def status_query_error(exc):
    return f"Cannot query execution status: {exc}"


@portable
@depends_on(status_reply, validate_status_ids, status_query_error)
def collect_statuses(observe, remote_ids):
    """Observe independent identities on one target; preserve per-job I/O failures."""
    from subprocess import SubprocessError

    validate_status_ids(remote_ids)
    replies = []
    for identity in remote_ids:
        try:
            facts = observe(identity)
        except (OSError, SubprocessError) as exc:
            facts = status_reply("unknown", error=status_query_error(exc))
        replies.append(facts)
    return replies
