"""One portable process implementation, called locally or delivered over SSH."""

from __future__ import annotations

from typing import TYPE_CHECKING

from kkrunner.backends.contracts import Backend
from kkrunner.backends.support.messages import collect_statuses, process_exit_reply, status_reply, validate_request
from kkrunner.backends.support.process import collect_piped_process, finish_owned_task, prepare_mpi, start_piped_process, stop_process_group
from kkrunner.files.availability import prepare_target_outputs
from kkrunner.files.streams import deliver_output, open_new_output
from kkrunner.support.decorators import depends_on, portable
from kkrunner.support.growing_file_tail import controlled_named_files

from .process import direct_process_identity, direct_status, observe_linux_process, parse_cancel_identity, wait_detached_process

if TYPE_CHECKING:
    from typing import Awaitable, BinaryIO, Callable, Mapping, Optional, Union
    from kkrunner.backends.contracts import ControlReader
    from kkrunner.backends.support.messages import ExecutionRequest


@portable
@depends_on(validate_request, prepare_mpi, prepare_target_outputs, open_new_output)
def prepare_direct_launch(request, files, stdin, resources):
    """Prepare launch arguments and owned file descriptors once."""
    import os
    from subprocess import DEVNULL

    validate_request(request)
    argv, use_stdin, warning = prepare_mpi(request)
    if not use_stdin:
        stdin = None
    outputs = dict(files or {})
    paths = {"out": request.get("output_file"), "err": request.get("error_file")}
    if request["detached"]:
        for kind, stream in outputs.items():
            try:
                if paths[kind] is None:
                    raise ValueError("Unnamed output")
                os.fstat(stream.fileno())
            except (AttributeError, OSError, ValueError, TypeError) as exc:
                raise ValueError("Detached output requires a named file with a file descriptor") from exc
        if stdin is not None:
            try:
                os.fstat(stdin if isinstance(stdin, int) else stdin.fileno())
            except (AttributeError, OSError, ValueError, TypeError) as exc:
                raise ValueError("Detached stdin requires a file descriptor") from exc
    prepare_target_outputs(request)
    stdin_path = request.get("stdin") if use_stdin else None
    input_stream = stdin if stdin is not None else (
        resources.enter_context(open(stdin_path, "rb")) if stdin_path else DEVNULL
    )
    opened = {path: outputs[kind] for kind, path in paths.items()
              if path is not None and kind in outputs}
    for kind, path in paths.items():
        if kind not in outputs and path is not None:
            if path not in opened:
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                opened[path] = resources.enter_context(open_new_output(path, buffering=0))
            outputs[kind] = opened[path]
    return argv, input_stream, outputs, warning


@portable
@depends_on(prepare_direct_launch, direct_process_identity, status_reply)
def launch_detached(request, *, files=None, stdin=None):
    """Launch a detached child without opening an observation."""
    from contextlib import ExitStack
    from subprocess import Popen, DEVNULL
    from uuid import uuid4

    child = identity = warning = None
    try:
        if request.get("detached") is not True:
            raise ValueError("Attached direct execution requires a live invocation")
        with ExitStack() as resources:
            argv, input_stream, outputs, warning = prepare_direct_launch(request, files, stdin, resources)
            session_id = "direct:session:" + uuid4().hex
            child = Popen(argv, cwd=request["directory"], stdin=input_stream,
                          stdout=outputs.get("out", DEVNULL), stderr=outputs.get("err", DEVNULL),
                          start_new_session=True)
            identity = session_id
            identity = direct_process_identity(child.pid, session_id)
        facts = status_reply("running")
    except Exception as exc:
        facts = (status_reply("failed", failure_phase="launch", error=str(exc))
                 if identity is None else status_reply("unknown", error=str(exc)))
    facts["remote_id"] = identity
    if warning is not None:
        facts["mpi_warning"] = warning
    return child, facts


class DirectBackend(Backend):
    """Session-owned execution without a supervisor or durable outcome receipt."""

    name = "direct"

    flexible_detachment = True
    accepts_local_io = True
    stream_accepts_cancel = True

    @staticmethod
    @portable
    @depends_on(direct_status, collect_statuses)
    def status(remote_ids):
        return collect_statuses(direct_status, remote_ids)

    @staticmethod
    @portable
    @depends_on(direct_status, controlled_named_files)
    async def follow(
        remote_id, *, emit,
        stdout_offset=0, stderr_offset=0, poll_interval=0.2,
        stdout_path=None, stderr_path=None, output=True, control=None,
    ):
        """Observe saved direct output without owning or restarting the job.

        The operation is source-portable to SSH hosts without kkrunner. A
        legacy opaque ID cannot prove liveness and returns UNKNOWN.
        Cancelling this observer never signals the calculation.
        """
        if type(poll_interval) not in (int, float) or not 0.05 <= poll_interval <= 10:
            raise ValueError("Invalid follow interval")
        import asyncio

        async def completion():
            while True:
                facts = direct_status(remote_id)
                if facts["state"] != "running":
                    return facts
                await asyncio.sleep(poll_interval)

        facts = await controlled_named_files(
            completion(), emit, stdout_path=stdout_path, stderr_path=stderr_path,
            stdout_offset=stdout_offset, stderr_offset=stderr_offset,
            poll_interval=poll_interval, output=output, control=control,
        )
        await emit("terminal", facts)

    @classmethod
    def reattach_unavailable_reason(cls, stream_paths):
        if not any(stream_paths):
            return "Direct execution has no saved output or error file to monitor."
        return None

    @classmethod
    def cancel_unavailable_reason(cls, backend_id):
        try:
            parse_cancel_identity(backend_id)
        except NotImplementedError:
            return "This direct run has no verified PID/start-time identity."
        except ValueError as exc:
            return str(exc)
        return None

    @staticmethod
    @portable
    @depends_on(observe_linux_process, parse_cancel_identity, status_reply)
    def cancel(remote_id: str, *, timeout: float = 1.0):
        """Signal the original direct process group using a verified Linux identity.

        This operation is source-portable: it requires only the target's Python
        standard library, not a target-side KKRunner installation. A legacy
        random session ID cannot prove a PID and must not be used for killing.
        """
        import os
        import signal
        import time
        pid, start, boot = parse_cancel_identity(remote_id)
        if type(timeout) not in (int, float) or not 0 <= timeout <= 30:
            raise ValueError("Cancellation timeout must be between 0 and 30 seconds")

        current, error = observe_linux_process(pid, start, boot)
        if current == "finished":
            return status_reply("finished", error="The original process is no longer running; exit status unavailable", output_pending=None)
        if current != "running":
            return status_reply("unknown", error=error)

        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            return status_reply("finished", error="Process exited before cancellation; exit status unavailable", output_pending=None)

        def wait_for_exit(duration):
            deadline = time.monotonic() + duration
            while True:
                current, error = observe_linux_process(pid, start, boot)
                remaining = deadline - time.monotonic()
                if current != "running" or remaining <= 0:
                    return current, error
                time.sleep(min(0.05, remaining))

        current, error = wait_for_exit(timeout)

        if current == "running":
            # Observation also verifies surviving descendants after leader exit.
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                current = "finished"
            else:
                # SIGKILL delivery is asynchronous too. Confirm termination
                # before persisting cancellation, with a bounded extra wait.
                current, error = wait_for_exit(min(1.0, max(0.1, timeout)))

        if current == "finished":
            return status_reply("cancelled", output_pending=None)
        return status_reply(
            "running" if current == "running" else "unknown",
            error="Cancellation signal sent; termination not yet verified"
            if current == "running" else error,
        )

    @staticmethod
    @portable
    @depends_on(launch_detached)
    def submit(request: ExecutionRequest, *, files=None, stdin=None):
        """Start a detached calculation; its later observation is independent."""
        _, facts = launch_detached(request, files=files, stdin=stdin)
        return facts

    @staticmethod
    @portable
    @depends_on(launch_detached, controlled_named_files, wait_detached_process, prepare_direct_launch, direct_process_identity, status_reply, start_piped_process, stop_process_group, deliver_output, process_exit_reply, collect_piped_process, finish_owned_task)
    async def stream(
        request: ExecutionRequest, *,
        emit: Callable[..., Awaitable[None]],
        control: ControlReader,
        files: Optional[Mapping[str, BinaryIO]] = None,
        stdin: Optional[BinaryIO] = None,
        output: bool = True,
    ) -> None:
        """Run a process with streams and control supplied by its caller.

        The operation owns the child, its pipe readers and group termination.
        The emitter carries invocation messages. The control reader supplies lines: ``cancel`` terminates the process group;
        EOF terminates the child only for attached execution. For a detached
        execution it ends observation. "follow" and "unfollow" control output
        delivery without changing process lifetime. Attached output is live-only;
        detached observation reads named files. Calculation stdin is separate.
        Acceptance and completion carry a session identity and native status.
        On Linux, the identity includes PID/start ticks/boot ID for safe later
        cancellation; elsewhere it stays opaque and cannot be used to kill.
        """
        import asyncio
        import inspect
        from uuid import uuid4
        from contextlib import ExitStack

        identity = facts = output_error = mpi_warning = None
        detached = False

        def outcome(facts):
            facts = dict(facts, remote_id=identity)
            if mpi_warning is not None:
                facts["mpi_warning"] = mpi_warning
            return facts

        try:
            detached = request.get("detached") is True
            if detached:
                child, reply = launch_detached(request, files=files, stdin=stdin)
                identity, mpi_warning = reply["remote_id"], reply.get("mpi_warning")
                if reply["state"] != "running":
                    await emit("terminal", reply)
                    return
            stopping = None
            tasks = []
            with ExitStack() as resources:
                forwarded_input = None
                if not detached:
                    argv, input_stream, outputs, mpi_warning = prepare_direct_launch(request, files, stdin, resources)
                    if hasattr(input_stream, "read"):
                        try:
                            input_stream.fileno()
                        except (AttributeError, OSError, ValueError):
                            forwarded_input, input_stream = input_stream, asyncio.subprocess.PIPE

                async def read_control():
                    nonlocal output
                    try:
                        while line := await control.readline():
                            command = line.strip()
                            if command == b"cancel":
                                if not stop_requested.done():
                                    stop_requested.set_result(True)
                                return
                            if command in (b"follow", b"unfollow"):
                                output = command == b"follow"
                    finally:
                        if not stop_requested.done():
                            stop_requested.set_result(False)

                def native_exit(result):
                    nonlocal facts
                    facts = dict(result, output_pending=True)

                async def deliver(kind, data):
                    nonlocal output_error
                    target = outputs.get(kind)
                    if target is not None:
                        await deliver_output(target, data)
                    if output and output_error is None:
                        try:
                            await emit(kind, data)
                        except Exception as exc:
                            output_error = str(exc) or type(exc).__name__

                async def feed_input():
                    # Only attached execution can depend on the caller's feeder.
                    try:
                        while True:
                            data = forwarded_input.read(65536)
                            if inspect.isawaitable(data):
                                data = await data
                            if not data:
                                break
                            child.stdin.write(data)
                            await child.stdin.drain()
                    except (BrokenPipeError, ConnectionResetError):
                        pass  # A calculation may finish without consuming all stdin.
                    finally:
                        child.stdin.close()

                async def accept():
                    nonlocal identity
                    identity = "direct:session:" + uuid4().hex
                    identity = direct_process_identity(child.pid, identity)
                    if input_stream is not stdin and hasattr(input_stream, "close"):
                        input_stream.close()
                    await emit("started", outcome(status_reply("running")))
                    if forwarded_input is not None:
                        tasks.append(asyncio.create_task(feed_input()))
                    tasks.append(asyncio.create_task(read_control()))

                try:
                    if detached:
                        async def stop_group():
                            try:
                                await stop_process_group(child.pid)
                            except (Exception, asyncio.CancelledError) as error:
                                if child.returncode is None:
                                    native.cancel()
                                return error

                        def stop():
                            nonlocal stopping
                            if stopping is None and not native.done():
                                stopping = asyncio.create_task(stop_group())

                        async def wait_native():
                            nonlocal facts
                            try:
                                await wait_detached_process(child)
                            finally:
                                error = await stopping if stopping is not None else None
                                if child.returncode is not None:
                                    facts = process_exit_reply(child.returncode, cancelled=stopping is not None and error is None)
                                if error is not None:
                                    raise error
                            return facts

                        await emit("started", reply)
                        native = asyncio.create_task(wait_native())
                        tasks.append(native)
                        facts = await controlled_named_files(
                            asyncio.shield(native), emit,
                            stdout_path=request.get("output_file"), stderr_path=request.get("error_file"),
                            control=control, output=output, cancel=stop,
                        )
                        tasks.clear()  # A completed reply already settled both tasks.
                    else:
                        stop_requested = asyncio.get_running_loop().create_future()
                        child, exited = await start_piped_process(
                            argv, cwd=request["directory"], stdin=input_stream,
                        )
                        facts = dict(await collect_piped_process(
                            child, exited, stop_requested, deliver, on_started=accept, on_exit=native_exit,
                        ), output_drained=True)
                        for task in reversed(tasks):
                            if task.done():
                                task.result()
                finally:
                    if stopping is not None:
                        retirement = native
                    elif tasks:
                        for task in tasks:
                            task.cancel()
                        retirement = asyncio.gather(*tasks, return_exceptions=True)
                    else:
                        retirement = None
                    if retirement is not None:
                        try:
                            await asyncio.shield(retirement)
                        except asyncio.CancelledError:
                            await finish_owned_task(retirement)
                            raise

            if output_error is not None:
                facts = dict(facts, output_error=output_error)
        except (Exception, asyncio.CancelledError) as exc:
            if facts is not None:
                message = str(exc) or "Output observation interrupted"
                if facts.get("output_pending"):
                    # The attached pipe owner retired without confirming all
                    # producer bytes. Preserve the exit, not a successful publication.
                    facts = dict(facts, output_pending=False, file_error=message)
                facts = dict(facts, output_error=output_error or facts.get("output_error") or message)
            elif isinstance(exc, asyncio.CancelledError):
                raise
            elif identity is not None and detached:
                facts = status_reply("unknown", error=str(exc))
            else:
                facts = status_reply("failed", failure_phase="launch" if identity is None else "execution", error=str(exc))
        await emit("terminal", outcome(facts))
