"""One portable process implementation, called locally or delivered over SSH."""

from __future__ import annotations

from typing import TYPE_CHECKING

from kkrunner.backends.contracts import Backend
from kkrunner.backends.support.messages import collect_statuses, process_exit_reply, status_reply
from kkrunner.backends.support.process import collect_piped_process, finish_owned_task, prepare_mpi, start_piped_process, stop_process_group
from kkrunner.files.availability import prepare_target_outputs
from kkrunner.files.streams import deliver_output, open_new_output
from kkrunner.support.decorators import depends_on, portable
from kkrunner.support.growing_file_tail import controlled_named_files

from kkrunner.support.procfs import read_boot_id, read_proc_stat

from .process import direct_status, observe_linux_process, parse_cancel_identity, wait_detached_process

if TYPE_CHECKING:
    from typing import Awaitable, BinaryIO, Callable, Mapping, Optional, Union
    from kkrunner.backends.contracts import AsyncByteSink, ByteSink, ControlReader
    from kkrunner.backends.support.messages import ExecutionRequest, ExecutionReply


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
        remote_id, stdout, stderr, *,
        stdout_offset=0, stderr_offset=0, poll_interval=0.2,
        stdout_path=None, stderr_path=None, started=None, output=True, control=None,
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

        return await controlled_named_files(
            completion(), stdout, stderr, stdout_path=stdout_path, stderr_path=stderr_path,
            stdout_offset=stdout_offset, stderr_offset=stderr_offset,
            poll_interval=poll_interval, output=output, control=control,
        )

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
    @depends_on(controlled_named_files, open_new_output, wait_detached_process, prepare_target_outputs, prepare_mpi, read_proc_stat, read_boot_id, status_reply, start_piped_process, stop_process_group, deliver_output, process_exit_reply, collect_piped_process, finish_owned_task)
    async def stream(
        request: ExecutionRequest, *,
        stdout: Union[ByteSink, AsyncByteSink],
        stderr: Union[ByteSink, AsyncByteSink],
        control: ControlReader,
        files: Optional[Mapping[str, BinaryIO]] = None,
        started: Optional[Callable[[ExecutionReply], Union[None, Awaitable[None]]]] = None,
        stdin: Optional[BinaryIO] = None,
        output: bool = True,
    ) -> ExecutionReply:
        """Run a process with streams and control supplied by its caller.

        The operation owns the child, its pipe readers and group termination.
        Borrowed sinks may implement synchronous or asynchronous write(). The
        control reader supplies lines: ``cancel`` terminates the process group;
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
        import os
        import subprocess
        import sys
        from uuid import uuid4
        from contextlib import ExitStack

        detached = bool(request.get("detached", False))
        identity = facts = output_error = None
        mpi_warning = None

        def outcome(facts):
            facts = dict(facts, remote_id=identity)
            if mpi_warning is not None:
                facts["mpi_warning"] = mpi_warning
            return facts

        try:
            # Resolve the selected command on its execution host before touching outputs.
            prepared = prepare_mpi(request)
            request = prepared["request"]
            mpi_warning = prepared["warning"]
            if not prepared["use_stdin"]:
                stdin = None
            outputs = dict(files or {})
            paths = {"out": request.get("output_file"), "err": request.get("error_file")}
            if detached:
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
            stopping = None
            tasks = []
            with ExitStack() as resources, ExitStack() as launch_resources:
                stdin_path = request.get("stdin")
                input_stream = stdin if stdin is not None else (
                    launch_resources.enter_context(open(stdin_path, "rb")) if stdin_path else asyncio.subprocess.DEVNULL
                )
                forwarded_input = None
                if not detached and hasattr(input_stream, "read"):
                    try:
                        input_stream.fileno()
                    except (AttributeError, OSError, ValueError):
                        forwarded_input, input_stream = input_stream, asyncio.subprocess.PIPE
                # An explicit borrowed handle already materializes its named
                # path. Reuse it for the other role rather than replacing its inode.
                opened = {path: outputs[kind] for kind, path in paths.items()
                          if path is not None and kind in outputs}
                for kind, path in paths.items():
                    if kind not in outputs and path is not None:
                        if path not in opened:
                            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                            owner = launch_resources if detached else resources
                            opened[path] = owner.enter_context(open_new_output(path, buffering=0))
                        outputs[kind] = opened[path]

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

                async def emit(kind, data):
                    nonlocal output_error
                    target = outputs.get(kind)
                    if target is not None:
                        await deliver_output(target, data)
                    if output and output_error is None:
                        try:
                            await deliver_output(stdout if kind == "out" else stderr, data)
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

                session_id = "direct:session:" + uuid4().hex

                async def accept():
                    nonlocal identity
                    identity = session_id
                    # A verified Linux process-group leader can be cancelled
                    # after the original SSH/client session has disappeared.
                    # Do not require KKRunner or psutil on the target host.
                    try:
                        fields = read_proc_stat(f"/proc/{child.pid}/stat")
                        boot_id = read_boot_id()
                        if int(fields[2]) == child.pid and int(fields[3]) == child.pid:
                            identity = f"direct:linux:{child.pid}:{int(fields[19])}:{boot_id}"
                    except (OSError, IndexError, ValueError):
                        pass  # Retain an opaque live-session reference.
                    if identity == session_id and sys.platform == "darwin":
                        # There is no /proc on macOS. This start-time identity
                        # permits observation, not cancellation by an old client.
                        try:
                            probe = subprocess.run(
                                ("ps", "-p", str(child.pid), "-o", "lstart=", "-o", "pgid="),
                                capture_output=True, text=True, check=True,
                                env={**os.environ, "LC_ALL": "C"},
                            )
                            fields = probe.stdout.split()
                            if len(fields) >= 6 and int(fields[-1]) == child.pid:
                                started_at = "_".join(fields[:-1]).replace(":", "-")
                                identity = f"direct:ps:{child.pid}:{started_at}:{child.pid}"
                        except (OSError, ValueError, subprocess.CalledProcessError):
                            pass
                    launch_resources.close()
                    if started is not None:
                        notification = started(outcome(status_reply("running")))
                        if inspect.isawaitable(notification):
                            await notification
                    if not detached:
                        if forwarded_input is not None:
                            tasks.append(asyncio.create_task(feed_input()))
                        tasks.append(asyncio.create_task(read_control()))

                try:
                    if detached:
                        # Popen does not kill a running child when the caller
                        # discards its handle or shuts down its event loop.
                        child = subprocess.Popen(
                            request["argv"], cwd=request["directory"], stdin=input_stream,
                            stdout=outputs.get("out", subprocess.DEVNULL),
                            stderr=outputs.get("err", subprocess.DEVNULL),
                            start_new_session=True,
                        )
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

                        await accept()
                        native = asyncio.create_task(wait_native())
                        tasks.append(native)
                        facts = await controlled_named_files(
                            asyncio.shield(native), stdout, stderr,
                            stdout_path=paths["out"], stderr_path=paths["err"],
                            control=control, output=output, cancel=stop,
                        )
                        tasks.clear()  # A completed reply already settled both tasks.
                    else:
                        stop_requested = asyncio.get_running_loop().create_future()
                        child, exited = await start_piped_process(
                            request["argv"], cwd=request["directory"], stdin=input_stream,
                        )
                        facts = dict(await collect_piped_process(
                            child, exited, stop_requested, emit, on_started=accept, on_exit=native_exit,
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
            return outcome(facts)
        except (Exception, asyncio.CancelledError) as exc:
            if facts is not None:
                message = str(exc) or "Output observation interrupted"
                if facts.get("output_pending"):
                    # The attached pipe owner retired without confirming all
                    # producer bytes. Preserve the exit, not a successful publication.
                    facts = dict(facts, output_pending=False, file_error=message)
                return outcome(dict(facts, output_error=output_error or facts.get("output_error") or message))
            if isinstance(exc, asyncio.CancelledError):
                raise
            if identity is not None and detached:
                return outcome(status_reply("unknown", error=str(exc)))
            return outcome(status_reply("failed", failure_phase="launch" if identity is None else "execution", error=str(exc)))
