"""Shared scheduler payload selection and named-file preparation."""

from pathlib import Path

from kkrunner.backends.support.messages import status_reply
from kkrunner.backends.support.process import select_payload
from kkrunner.execution import FailurePhase, RunState

from kkrunner.files.streams import open_new_output
from kkrunner.files.queries import clear_target_outputs


def scheduler_status(state, code=None, message=None):
    """Interpret a mapped scheduler state without discarding native evidence."""
    if state == RunState.FINISHED and code not in (None, 0):
        state = RunState.FAILED
    if code is not None and type(code) is not int:
        raise TypeError("ExecutionStatus.return_code must be an integer or None")
    if message is not None and not isinstance(message, str):
        raise TypeError("ExecutionStatus.message must be a string or None")
    return status_reply(state, code,
                        failure_phase=FailurePhase.EXECUTION if state == RunState.FAILED else None,
                        error=message)


def scheduler_payload(request):
    """Select the compute-node payload, stdin and active MPI configuration."""
    argv, use_stdin, mpi = select_payload(request)
    return argv, request.get("stdin") if use_stdin else None, mpi


def prepare_outputs(request):
    """Clear declared results and initialize scheduler-owned streams."""
    if cleanup := request.get("output_cleanup"):
        clear_target_outputs(cleanup)
    for path in {request.get("output_file"), request.get("error_file")} - {None}:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open_new_output(path):
            pass
