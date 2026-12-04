"""One portable process implementation, called locally or delivered over SSH."""

from __future__ import annotations

from typing import TYPE_CHECKING

from kkrunner.backends.contracts import Backend
from kkrunner.backends.support.messages import collect_statuses, process_exit_reply, status_reply, validate_request
from kkrunner.backends.support.process import collect_piped_process, finish_owned_task, prepare_mpi, start_piped_process, stop_process_group
from kkrunner.files.streams import deliver_output, open_new_output
from kkrunner.files.queries import clear_target_outputs
from kkrunner.support.decorators import depends_on, portable
from kkrunner.support.growing_file_tail import controlled_named_files
from kkrunner.support.procfs import read_boot_id

from .process import cancel_process, cancel_unavailable_reason, direct_identity, direct_status, observe_process, wait_detached_process

if TYPE_CHECKING:
    from typing import Awaitable, BinaryIO, Callable, Mapping, Optional, Union
    from kkrunner.backends.contracts import ControlReader
    from kkrunner.backends.support.messages import ExecutionRequest


class DirectBackend(Backend):
    """Session-owned execution without a supervisor or durable outcome receipt."""

    name = "direct"

    flexible_detachment = True
    accepts_local_io = True
    stream_accepts_cancel = True

    @staticmethod
    @portable
    @depends_on(direct_status, observe_process, collect_statuses, read_boot_id)
    def status(remote_ids):
        from functools import cache

        read_boot = cache(read_boot_id)
        return collect_statuses(lambda identity: direct_status(*next(observe_process(identity, read_boot))), remote_ids)

    @staticmethod
    @portable
    @depends_on(direct_status, observe_process, controlled_named_files, read_boot_id)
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
            for state, error in observe_process(remote_id, read_boot_id):
                if state != "running":
                    return direct_status(state, error)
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

    cancel_unavailable_reason = staticmethod(cancel_unavailable_reason)
    cancel = staticmethod(cancel_process)

    @staticmethod
    @portable
    @depends_on(controlled_named_files, open_new_output, wait_detached_process, validate_request, prepare_mpi, clear_target_outputs, direct_identity, status_reply, start_piped_process, stop_process_group, deliver_output, process_exit_reply, collect_piped_process, finish_owned_task)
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
        Acceptance carries the session identity; completion carries native status.
        A final reply includes acceptance metadata only if acceptance was not sent.
        On Linux, the identity includes PID/start ticks/boot ID for safe later
        cancellation; elsewhere it stays opaque and cannot be used to kill.
        """
        import asyncio
        import inspect
        import os
        import subprocess
        from contextlib import ExitStack

        child = facts = output_error = None
        acceptance = {"remote_id": None}

        try:
            # Resolve the selected command on its execution host before touching outputs.
            validate_request(request)
            detached = request["detached"]
            argv, use_stdin, mpi_warning = prepare_mpi(request)
            if mpi_warning is not None:
                acceptance["mpi_warning"] = mpi_warning
            if not use_stdin:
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
            stopping = None
            tasks = []
            with ExitStack() as resources, ExitStack() as launch_resources:
                stdin_path = request.get("stdin") if use_stdin else None
                input_stream = stdin if stdin is not None else (
                    launch_resources.enter_context(open(stdin_path, "rb")) if stdin_path else asyncio.subprocess.DEVNULL
                )
                forwarded_input = None
                if not detached and hasattr(input_stream, "read"):
                    try:
                        input_stream.fileno()
                    except (AttributeError, OSError, ValueError):
                        forwarded_input, input_stream = input_stream, asyncio.subprocess.PIPE
                if cleanup := request.get("output_cleanup"):
                    clear_target_outputs(cleanup)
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
                    command = None
                    try:
                        while line := await control.readline():
                            command = line.strip()
                            if command == b"cancel":
                                break
                            if command in (b"follow", b"unfollow"):
                                output = command == b"follow"
                    finally:
                        if not stop_requested.done():
                            stop_requested.set_result(command == b"cancel")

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
                        except OSError as exc:
                            # Only failure of the transport write belongs here.
                            # The receiving invocation owns callback errors.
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
                    acceptance["remote_id"] = direct_identity(child.pid)
                    launch_resources.close()
                    await emit("started", dict(status_reply("running"), **acceptance))
                    acceptance.clear()
                    if not detached:
                        if forwarded_input is not None:
                            tasks.append(asyncio.create_task(feed_input()))
                        tasks.append(asyncio.create_task(read_control()))

                try:
                    if detached:
                        # Popen does not kill a running child when the caller
                        # discards its handle or shuts down its event loop.
                        child = subprocess.Popen(
                            argv, cwd=request["directory"], stdin=input_stream,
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
                            asyncio.shield(native), emit,
                            stdout_path=paths["out"], stderr_path=paths["err"],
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
                    if tasks:
                        if stopping is not None:
                            retirement = native
                        else:
                            for task in tasks:
                                task.cancel()
                            retirement = asyncio.gather(*tasks, return_exceptions=True)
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
            elif child is not None and detached:
                facts = status_reply("unknown", error=str(exc))
            else:
                facts = status_reply("failed", failure_phase="launch" if child is None else "execution", error=str(exc))
        await emit("terminal", dict(facts, **acceptance) if acceptance else facts)
