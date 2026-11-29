"""Shared backend operations and stdlib-level process/MPI support."""
from __future__ import annotations

import asyncio
import os
import signal

from kkrunner.support.decorators import depends_on, portable


@portable
def validate_executable(executable, *, directory=None):
    """Check a command on its execution host, with subprocess cwd/PATH rules."""
    import errno
    import os
    import shutil

    directory = os.path.abspath(directory or os.curdir)
    executable = os.fspath(executable)
    if os.path.dirname(executable):
        candidates = [os.path.join(directory, executable)]
    else:
        search = [os.path.join(directory, entry) for entry in os.get_exec_path()]
        if shutil.which(executable, path=os.pathsep.join(search)) is not None:
            return
        candidates = [os.path.join(entry, executable) for entry in search]
    for path in candidates:
        if os.path.exists(path):
            if os.path.isfile(path) and os.access(path, os.X_OK):
                return
            raise PermissionError(
                errno.EACCES,
                f"Executable is not runnable on execution host (working directory: {directory})",
                executable,
            )
    raise FileNotFoundError(
        errno.ENOENT,
        f"Executable not found on execution host (working directory: {directory})",
        executable,
    )


@portable
def mpi_launcher_arguments(launcher, process_count):
    """Materialize an explicit launcher without consulting the host."""
    import os

    arguments = list(launcher)
    if process_count is not None:
        option = "-n" if os.path.basename(os.fspath(arguments[0])) == "srun" else "-np"
        arguments.extend((option, str(process_count)))
    return arguments


@portable
@depends_on(validate_executable, mpi_launcher_arguments)
def prepare_mpi(request):
    """Resolve MPI and check the selected process command on its host."""
    import errno
    import os
    import shutil

    prepared = dict(request)
    result = {"request": prepared, "launcher": None, "warning": None, "use_stdin": True}
    mpi = request.get("mpi") or {}
    if request.get("mpi_argv") is None:
        validate_executable(request["argv"][0], directory=request.get("directory"))
        return result
    launcher = tuple(mpi.get("launcher") or ())
    requested = mpi.get("required") or mpi.get("autodetect") or launcher
    if requested and not launcher:
        affinity = getattr(os, "sched_getaffinity", None)
        serial = (mpi.get("autodetect") and not mpi.get("required")
                  and affinity is not None and len(affinity(0)) == 1)
        if not serial:
            if os.environ.get("SLURM_NODELIST") and shutil.which("srun"):
                launcher = ("srun",)
            else:
                for candidate in ("mpirun", "mpirun.opmpirun", "mpirun.mpich", "mpiexec"):
                    if shutil.which(candidate):
                        launcher = (candidate,)
                        break
    if not launcher:
        if mpi.get("required"):
            raise FileNotFoundError(errno.ENOENT, "MPI was requested but no MPI launcher was found")
        if mpi.get("autodetect") and mpi.get("warning", True):
            result["warning"] = "MPI autodetection did not find an MPI launcher; the calculation will run without MPI."
        validate_executable(request["argv"][0], directory=request.get("directory"))
        return result
    # MPI can hide an exec failure behind launcher-specific diagnostics.
    # Validate the selected payload before handing it to the launcher.
    validate_executable(launcher[0], directory=request.get("directory"))
    validate_executable(request["mpi_argv"][0], directory=request.get("directory"))
    launcher = mpi_launcher_arguments(launcher, mpi.get("process_count"))
    result["launcher"] = launcher
    prepared["argv"] = [*launcher, *request["mpi_argv"]]
    if not request.get("mpi_uses_stdin", True):
        prepared["stdin"] = None
        result["use_stdin"] = False
    return result


async def pump_stream(source, sink, *, eof=None):
    """Forward subprocess bytes, allowing an asynchronous consumer to drain."""
    import inspect

    try:
        while data := await source.read(65536):
            result = sink(data)
            if inspect.isawaitable(result):
                await result
    finally:
        if eof is not None:
            eof()


async def stop_local_process(
    process,
    *,
    process_group=False,
    timeout=0.1,
    waiting=None,
):
    """Send SIGTERM, then SIGKILL on timeout, without cancelling process.wait().

    For a process group, signal even if its leader has already exited:
    descendants may still be alive and need the full SIGTERM grace period.
    ``waiting`` reuses an existing wait task.
    """
    if process is None or (process.returncode is not None and not process_group):
        return

    if waiting is None:
        waiting = asyncio.create_task(process.wait())

    try:
        if process_group:
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        await waiting
        return

    deadline = asyncio.get_running_loop().time() + timeout
    try:
        await asyncio.wait_for(asyncio.shield(waiting), timeout)
    except asyncio.TimeoutError:
        if process.returncode is not None and not process_group:
            return
    else:
        if not process_group:
            return
        # The group can outlive its leader. Preserve the SIGTERM grace
        # period if any descendant still belongs to the group.
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(max(0, deadline - asyncio.get_running_loop().time()))

    try:
        if process_group:
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except ProcessLookupError:
        pass
    await waiting
