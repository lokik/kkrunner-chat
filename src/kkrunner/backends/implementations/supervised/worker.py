"""Supervisor child execution lifecycle."""

import asyncio
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

from kkrunner.backends.implementations.supervised.streams import SupervisorStreams, _CHUNK
from kkrunner.backends.implementations.supervised.mailbox import publish_outcome, publish_submission
from kkrunner.remote.handles import encode_handle
from kkrunner.support.process_identity import ProcessIdentity
from kkrunner.execution import FailurePhase, RunState
from kkrunner.backends.support.messages import status_reply

_SPEC_ENV = "KKRunner_REMOTE_PROCESS_SPEC"
_LAUNCH_FAILURE_RETURN_CODE = 127


def _exception_message(exc):
    """Include explicitly chained failures in the persisted run outcome."""
    message = str(exc)
    if exc.__cause__ is not None:
        message += f"; secondary error: {exc.__cause__}"
    return message


async def _start_process(spec, stdin, streams, exited):
    """Observe process exit independently of subprocess pipe closure."""
    loop = asyncio.get_running_loop()

    class ExitProtocol(asyncio.subprocess.SubprocessStreamProtocol):
        def process_exited(self):
            super().process_exited()
            exited.set_result(None)

    transport, protocol = await loop.subprocess_exec(
        lambda: ExitProtocol(limit=_CHUNK, loop=loop),
        *spec["argv"],
        cwd=spec["directory"],
        stdin=stdin,
        stdout=asyncio.subprocess.PIPE,
        stderr=(asyncio.subprocess.PIPE if "err" in streams.channels else asyncio.subprocess.STDOUT),
        start_new_session=True,
    )
    return asyncio.subprocess.Process(transport, protocol, loop)


async def _stop_process_group(pid, exited, *, timeout=1.0):
    """Stop the producer's group without cancelling its existing exit observer."""
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        await exited
        return

    deadline = asyncio.get_running_loop().time() + timeout
    done, _ = await asyncio.wait((exited,), timeout=timeout)
    if done:
        # The group may outlive its leader. Give surviving children the
        # remaining grace period before sending SIGKILL.
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(max(0, deadline - asyncio.get_running_loop().time()))

    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    await exited


def _set_active_state(active, facts):
    """Publish encoded transient facts without a gap in status queries."""
    temporary = active.with_suffix(".next")
    temporary.write_text(json.dumps(facts))
    temporary.replace(active)


def _send_submission(response, facts, remote_id):
    """Send the native submission reply and close its one-shot channel."""
    with response:
        json.dump(dict(facts, remote_id=remote_id), response)


async def _run(spec, remote_id):
    streams = SupervisorStreams(spec["channels"])
    detached = spec["detached"]
    outcome = None
    file_error = None
    process = None
    initial_socket = None
    active = None
    exited = asyncio.get_running_loop().create_future()
    response = os.fdopen(spec["handshake_fd"], "w", encoding="utf-8")
    try:
        if "initial_follower_fd" in spec:
            initial_socket = socket.socket(fileno=spec["initial_follower_fd"])
        elif not detached:
            raise ValueError("Attached supervisor requires an initial observer")
        await streams.start(spec["socket_path"])
        active = Path(streams.socket_path).with_name("active")
        _set_active_state(active, status_reply(RunState.RUNNING))
        if initial_socket is not None:
            await streams.attach_initial(
                initial_socket, owner=not detached, output=spec.get("initial_output", True),
            )
            initial_socket = None  # The asyncio stream now owns the socket.
        try:
            _send_submission(response, status_reply(RunState.RUNNING), remote_id)
        except (BrokenPipeError, ConnectionResetError):
            if not detached:
                raise
            # A detached calculation does not depend on the launcher
            # receiving its acknowledgement.
        if streams.stop_requested.done():
            outcome = status_reply(RunState.CANCELLED, -signal.SIGTERM)
            return outcome["return_code"]
        stdin = subprocess.DEVNULL
        if spec.get("stdin"):
            stdin = open(spec["stdin"], "rb")
        try:
            process = await _start_process(spec, stdin, streams, exited)
        finally:
            # The child has its own stdin descriptor after spawn. The
            # supervisor no longer needs its copy, even on launch failure.
            if stdin != subprocess.DEVNULL:
                try:
                    stdin.close()
                except OSError as exc:
                    file_error = f"Failed to close process input: {exc}"
        cancelled = False
        output_error = None

        def report_output_error(exc):
            nonlocal output_error
            if output_error is None:
                output_error = exc
                streams.request_stop()

        async def pump(source, kind):
            discard = False
            try:
                while data := await source.read(_CHUNK):
                    if discard:
                        continue
                    try:
                        await streams.publish(kind, data)
                    except Exception as exc:
                        report_output_error(exc)
                        # Keep draining this pipe while the process group stops.
                        discard = True
            except (Exception, asyncio.CancelledError) as exc:
                # A failed read cannot be drained by retrying the same reader.
                report_output_error(exc)
                if isinstance(exc, asyncio.CancelledError):
                    raise

        pumps = [asyncio.create_task(pump(process.stdout, "out"))]
        if process.stderr is not None:
            pumps.append(asyncio.create_task(pump(process.stderr, "err")))
        async def finish_output():
            await exited
            code = process.returncode
            native = (RunState.CANCELLED if cancelled else
                      RunState.FINISHED if code == 0 else RunState.FAILED)
            facts = status_reply(native, code,
                                 failure_phase=FailurePhase.EXECUTION if native == RunState.FAILED else None)
            _set_active_state(active, dict(facts, output_pending=True))
            await asyncio.gather(*pumps, return_exceptions=True)
            return facts

        completion = asyncio.create_task(finish_output())
        try:
            done, _ = await asyncio.wait(
                [completion, streams.stop_requested], return_when=asyncio.FIRST_COMPLETED,
            )
            if completion not in done:
                # Native termination is independent of draining the pipes.
                # Attached live-only output can finish draining afterwards.
                if not exited.done() and output_error is None:
                    cancelled = True
                await _stop_process_group(process.pid, exited)
            outcome = await completion
            if output_error is not None:
                file_error = f"Failed to write process output: {output_error}"
        finally:
            tasks = [completion, *pumps]
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    except Exception as exc:
        if process is not None and process.returncode is None:
            await _stop_process_group(process.pid, exited)
        outcome = status_reply(
            RunState.FAILED, process.returncode if process is not None else _LAUNCH_FAILURE_RETURN_CODE,
            failure_phase=FailurePhase.LAUNCH if process is None else FailurePhase.EXECUTION,
            error=_exception_message(exc),
        )
    finally:
        if initial_socket is not None:
            initial_socket.close()
        if active is not None:
            try:
                streams.sync()
            except OSError as exc:
                if file_error is None:
                    file_error = f"Failed to sync process output: {exc}"
        return_code = None if outcome is None else outcome["return_code"]
        try:
            # An interrupted worker has no confirmed terminal outcome to publish.
            if outcome is not None:
                if file_error is not None:
                    outcome["file_error"] = file_error
                publish_outcome(spec["receipt_id"], outcome)
        except OSError as exc:
            # No durable terminal receipt exists. The client must preserve its
            # active run and retry recovery, never commit FINISHED from a socket.
            outcome = status_reply(RunState.UNKNOWN, error=f"Unable to persist terminal receipt: {exc}")
        finally:
            try:
                # A failed startup has not sent acceptance yet. Return the
                # same confirmed facts as the receipt, never a fabricated RUNNING.
                if not response.closed:
                    if outcome is not None:
                        _send_submission(response, outcome, remote_id)
                    else:
                        response.close()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                # start() already attempted cleanup if startup failed.
                if active is not None:
                    active.unlink(missing_ok=True)
                    await streams.finish(outcome)
    return return_code if return_code is not None else _LAUNCH_FAILURE_RETURN_CODE


def main():
    raw = os.environ.pop(_SPEC_ENV, None)
    if raw is None:
        raise RuntimeError(f"Missing {_SPEC_ENV}")
    spec = json.loads(raw)
    fd = spec["handshake_fd"]
    socket_dir = None
    try:
        try:
            identity = ProcessIdentity.read(os.getpid())
            if identity is None:
                raise RuntimeError("Unable to verify the started remote process identity")
            socket_dir = tempfile.mkdtemp(prefix="kkrunner-follow-")
            spec["socket_path"] = os.path.join(socket_dir, "socket")
            spec["receipt_id"] = uuid4().hex
            remote_id = encode_handle({
                "kind": "kkrunner",
                "identity": identity.to_dict(),
                "receipt_id": spec["receipt_id"],
                "socket_path": spec["socket_path"],
            })
            if spec["submission_key"] is not None:
                publish_submission(spec["submission_key"], remote_id)
        except BaseException as exc:
            # No producer could have started.
            if isinstance(exc, Exception):
                _send_submission(os.fdopen(fd, "w", encoding="utf-8"),
                                 status_reply(RunState.FAILED, failure_phase=FailurePhase.SUBMISSION,
                                              error=str(exc)), None)
            else:
                os.close(fd)
            raise
        return asyncio.run(_run(spec, remote_id))
    finally:
        if socket_dir is not None:
            shutil.rmtree(socket_dir, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(main())
