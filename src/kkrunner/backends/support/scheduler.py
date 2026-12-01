"""Shared scheduler payload selection and named-file preparation."""

from pathlib import Path

from kkrunner.backends.support.messages import status_reply
from kkrunner.execution import FailurePhase, RunState

from kkrunner.files.availability import prepare_target_outputs
from kkrunner.files.streams import open_new_output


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
    mpi = request["mpi"]
    if request["mpi_argv"] is not None and (mpi.get("required") or mpi.get("autodetect") or mpi.get("launcher")):
        return request["mpi_argv"], request["stdin"] if request["mpi_uses_stdin"] else None, mpi
    return request["argv"], request["stdin"], None


def prepare_outputs(request):
    """Check declared inputs/caches and initialize scheduler-owned streams."""
    prepare_target_outputs(request)
    for path in {request.get("output_file"), request.get("error_file")} - {None}:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open_new_output(path):
            pass
