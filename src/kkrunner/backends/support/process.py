"""Shared backend operations and stdlib-level process/MPI support."""
from __future__ import annotations

from kkrunner.backends.support.messages import process_exit_reply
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
def select_payload(request):
    """Select the requested command and stdin policy before host-specific MPI resolution."""
    mpi = request.get("mpi") or {}
    parallel = request.get("mpi_argv")
    if parallel is not None and (mpi.get("required") or mpi.get("autodetect") or mpi.get("launcher")):
        return parallel, request.get("mpi_uses_stdin", True), mpi
    return request["argv"], True, None


@portable
@depends_on(validate_executable, mpi_launcher_arguments, select_payload)
def prepare_mpi(request):
    """Return argv, whether to use stdin, and an optional warning on the execution host."""
    import errno
    import os
    import shutil

    argv, use_stdin, mpi = select_payload(request)
    mpi = mpi or {}
    warning = None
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
            warning = "MPI autodetection did not find an MPI launcher; the calculation will run without MPI."
        argv = request["argv"]
        validate_executable(argv[0], directory=request.get("directory"))
        return argv, True, warning
    # MPI can hide an exec failure behind launcher-specific diagnostics.
    # Validate the selected payload before handing it to the launcher.
    validate_executable(launcher[0], directory=request.get("directory"))
    validate_executable(argv[0], directory=request.get("directory"))
    launcher = mpi_launcher_arguments(launcher, mpi.get("process_count"))
    return [*launcher, *argv], use_stdin, warning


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
async def finish_owned_task(task):
    """Retrieve an owned cleanup task even after repeated caller interruption."""
    import asyncio

    while not task.done():
        try:
            await asyncio.wait((task,))
        except asyncio.CancelledError:
            pass
    return task.result()


@portable
@depends_on(stop_process_group, finish_owned_task)
async def start_piped_process(argv, *, cwd, stdin, merge_stderr=False, limit=65536):
    """Return an owned child and its native exit future, independent of pipe EOF."""
    import asyncio

    loop = asyncio.get_running_loop()
    exited = loop.create_future()

    class ExitProtocol(asyncio.subprocess.SubprocessStreamProtocol):
        def process_exited(self):
            super().process_exited()
            if not exited.done():
                exited.set_result(None)

    launch = asyncio.create_task(loop.subprocess_exec(
        lambda: ExitProtocol(limit=limit, loop=loop),
        *argv, cwd=cwd, stdin=stdin, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT if merge_stderr else asyncio.subprocess.PIPE,
        start_new_session=True,
    ))
    try:
        transport, protocol = await asyncio.shield(launch)
    except asyncio.CancelledError:
        # A successfully spawned process still belongs to this operation
        # until the transport and exit observer can be handed to the caller.
        try:
            transport, _ = await finish_owned_task(launch)
        except Exception as exc:
            raise asyncio.CancelledError() from exc
        try:
            await finish_owned_task(asyncio.create_task(
                stop_process_group(transport.get_pid(), exited),
            ))
        finally:
            transport.close()
        raise
    return asyncio.subprocess.Process(transport, protocol, loop), exited


@portable
@depends_on(stop_process_group, finish_owned_task, process_exit_reply)
async def collect_piped_process(process, exited, stop_requested, emit, *,
                                on_started=None, on_exit=None, chunk_size=65536):
    """Own the two pipe readers, native exit and at most one group stop.

    The caller owns the control channel. Notify acceptance under this ownership
    before starting the pipe readers, so a failed notification cannot orphan
    the child or send output before acceptance. The stop future's boolean result
    distinguishes cancellation from other reasons to terminate the group.
    Classify native exit once and notify on_exit with the facts before
    draining descendants' remaining output. Return those facts after drainage.
    A failed producer pipe or sink requests group termination and records a
    separate file diagnostic. It never replaces a confirmed native exit.
    Producer output failure takes precedence over cancellation before exit.
    """
    import asyncio
    import inspect

    file_error = None

    def report_error(exc):
        nonlocal file_error
        if file_error is None:
            file_error = f"Failed to write process output: {exc}"
            if not stop_requested.done():
                stop_requested.set_result(False)

    async def pump(source, kind):
        discard = False
        while True:
            try:
                data = await source.read(chunk_size)
            except (Exception, asyncio.CancelledError) as exc:
                report_error(exc)
                return
            if not data:
                return
            if not discard:
                try:
                    await emit(kind, data)
                except (Exception, asyncio.CancelledError) as exc:
                    report_error(exc)
                    if isinstance(exc, asyncio.CancelledError):
                        return
                    discard = True

    pumps = []
    stopping = None
    try:
        if on_started is not None:
            notification = on_started()
            if inspect.isawaitable(notification):
                await notification
        for kind, source in (("out", process.stdout), ("err", process.stderr)):
            if source is not None:
                pumps.append(asyncio.create_task(pump(source, kind)))
        pending = {exited, stop_requested, *pumps}
        while pending - {stop_requested}:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            if exited in done:
                exited.result()
                result = process_exit_reply(
                    process.returncode,
                    cancelled=stopping is not None and stop_requested.result() and file_error is None,
                )
                if on_exit is not None:
                    on_exit(result)
            for task in pumps:
                if task in done:
                    task.result()
            if stop_requested in done and pending:
                stop_requested.result()
                stopping = asyncio.create_task(stop_process_group(process.pid, exited))
                pending.add(stopping)
            if stopping in done:
                stopping.result()
        return result if file_error is None else dict(result, file_error=file_error)
    except BaseException:
        # Normal completion has already retrieved every pump result.
        # Keep draining during termination, then retire the remaining readers.
        try:
            if stopping is None and (not exited.done() or not pumps or any(not task.done() for task in pumps)):
                stopping = asyncio.create_task(stop_process_group(process.pid, exited))
            if stopping is not None:
                await finish_owned_task(stopping)
        finally:
            for task in pumps:
                if not task.done():
                    task.cancel()
            if pumps:
                await finish_owned_task(asyncio.gather(*pumps, return_exceptions=True))
        raise
