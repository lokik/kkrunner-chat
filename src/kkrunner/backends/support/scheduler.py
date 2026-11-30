"""Shared scheduler payload selection and named-file preparation."""

from pathlib import Path

from kkrunner.files.availability import prepare_target_outputs
from kkrunner.files.streams import open_new_output


def scheduler_payload(request):
    """Select the compute-node payload, stdin and active MPI configuration."""
    mpi = request["mpi"]
    if request["mpi_argv"] is not None and (mpi["required"] or mpi["autodetect"] or mpi["launcher"]):
        return request["mpi_argv"], request["stdin"] if request["mpi_uses_stdin"] else None, mpi
    return request["argv"], request["stdin"], None


def prepare_outputs(request):
    """Check declared inputs/caches and initialize scheduler-owned streams."""
    prepare_target_outputs(request)
    for path in {request.get("output_file"), request.get("error_file")} - {None}:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open_new_output(path):
            pass
