"""Translate an execution declaration to a native PSI/J job.

Submission and observation belong to PsijBackend. This module only builds the
native specification and prepares its named output files before submission.
"""

from kkrunner.backends.support.process import mpi_launcher_arguments
from kkrunner.backends.support.scheduler import scheduler_payload


def prepare_job(psij, request):
    """Build a native Job from validated target-only execution values."""
    argv, stdin, mpi = scheduler_payload(request)
    resources = launcher = None
    if mpi is not None:
        if mpi["launcher"]:
            # This builds a future compute-node command. The submission host's
            # PATH/filesystem cannot establish whether that payload exists.
            argv = [*mpi_launcher_arguments(mpi["launcher"], mpi["process_count"]), *argv]
        else:
            if mpi["process_count"] is not None:
                resources = psij.ResourceSpecV1(process_count=mpi["process_count"])
            launcher = "mpirun"
    job_spec = psij.JobSpec(
        executable=argv[0],
        arguments=argv[1:],
        directory=request["directory"],
        stdin_path=stdin,
        stdout_path=request["output_file"],
        stderr_path=request["error_file"],
        resources=resources,
        launcher=launcher,
    )
    return psij.Job(job_spec)
