"""Shared backend operations and stdlib-level process/MPI support."""
from __future__ import annotations

from kkrunner.support.decorators import depends_on, portable


@portable
def validate_executable(executable, *, directory=None):
    """Check a command on its execution host, with subprocess cwd/PATH rules."""
    import errno
    import os
    import stat

    directory = os.path.abspath(directory or os.curdir)
    executable = os.fspath(executable)
    if os.path.dirname(executable):
        candidates = [os.path.join(directory, executable)]
    else:
        search = [os.path.join(directory, entry) for entry in os.get_exec_path()]
        if os.name == "nt":
            # Preserve Windows executable-extension lookup.
            import shutil
            if shutil.which(executable, path=os.pathsep.join(search)) is not None:
                return
        candidates = [os.path.join(entry, executable) for entry in search]
    found = False
    for path in dict.fromkeys(candidates):
        try:
            mode = os.stat(path).st_mode
        except (OSError, ValueError):
            continue
        found = True
        if stat.S_ISREG(mode) and os.access(path, os.X_OK):
            return
    if found:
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
    result = {"request": prepared, "warning": None, "use_stdin": True}
    # Without a parallel command, MPI settings do not participate in launch.
    mpi = (request.get("mpi") or {}) if request.get("mpi_argv") is not None else {}
    launcher = tuple(mpi.get("launcher") or ())
    if not launcher and (mpi.get("required") or mpi.get("autodetect")):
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
    prepared["argv"] = [*launcher, *request["mpi_argv"]]
    if not request.get("mpi_uses_stdin", True):
        prepared["stdin"] = None
        result["use_stdin"] = False
    return result


@portable
async def stop_process_group(pid, exited=None, *, timeout=1.0):
    """Stop an owned process group; retain an optional independent exit observer."""
    import asyncio
    import os
    import signal

    try:
        os.killpg(pid, signal.SIGTERM)
        if exited is None:
            await asyncio.sleep(timeout)
        else:
            deadline = asyncio.get_running_loop().time() + timeout
            done, _ = await asyncio.wait((exited,), timeout=timeout)
            if done:
                # The leader may exit before its descendants. Preserve the
                # grace period unless the entire group has disappeared.
                os.killpg(pid, 0)
                await asyncio.sleep(max(0, deadline - asyncio.get_running_loop().time()))
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if exited is not None:
        await exited


@portable
async def start_piped_process(argv, *, cwd, stdin, exited, merge_stderr=False, limit=65536):
    """Start an owned child and signal native exit independently of pipe EOF."""
    import asyncio

    loop = asyncio.get_running_loop()

    class ExitProtocol(asyncio.subprocess.SubprocessStreamProtocol):
        def process_exited(self):
            super().process_exited()
            if not exited.done():
                exited.set_result(None)

    transport, protocol = await loop.subprocess_exec(
        lambda: ExitProtocol(limit=limit, loop=loop),
        *argv, cwd=cwd, stdin=stdin, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT if merge_stderr else asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    return asyncio.subprocess.Process(transport, protocol, loop)
