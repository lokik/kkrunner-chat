"""Supervisor child execution lifecycle."""

import asyncio
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from uuid import uuid4

from kkrunner.backends.implementations.supervised.streams import SupervisorStreams, _CHUNK
from kkrunner.backends.implementations.supervised.mailbox import publish_state, publish_submission
from kkrunner.remote.handles import encode_handle
from kkrunner.support.process_identity import ProcessIdentity
from kkrunner.execution import FailurePhase, RunState
from kkrunner.backends.support.messages import status_reply
from kkrunner.backends.support.process import collect_piped_process, start_piped_process

_SPEC_ENV = "KKRunner_REMOTE_PROCESS_SPEC"
_LAUNCH_FAILURE_RETURN_CODE = 127


def _exception_message(exc):
    """Include explicitly chained failures in the persisted run outcome."""
    message = str(exc)
    if exc.__cause__ is not None:
        message += f"; secondary error: {exc.__cause__}"
    return message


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
    receipt_id = spec["receipt_id"]
    response = os.fdopen(spec["handshake_fd"], "w", encoding="utf-8")
    try:
        if "initial_follower_fd" in spec:
            initial_socket = socket.socket(fileno=spec["initial_follower_fd"])
        elif not detached:
            raise ValueError("Attached supervisor requires an initial observer")
        await streams.start(spec["socket_path"])
        # Prove that the receipt can be written before allowing the producer
        # to start. An accepted supervisor is not yet a running calculation.
        publish_state(receipt_id, status_reply(RunState.QUEUED))
        if initial_socket is not None:
            await streams.attach_initial(
                initial_socket, owner=not detached, output=spec.get("initial_output", True),
            )
            initial_socket = None  # The asyncio stream now owns the socket.
        if streams.stop_requested.done():
            outcome = status_reply(RunState.CANCELLED, -signal.SIGTERM)
            return outcome["return_code"]
        def native_exit(facts):
            nonlocal outcome
            outcome = facts
            try:
                publish_state(receipt_id, dict(facts, output_pending=True))
            except OSError:
                # The final receipt can still confirm this exit. A failed
                # intermediate publication must not interrupt pipe drainage.
                pass

        with ExitStack() as launch_resources:
            stdin = subprocess.DEVNULL
            if spec.get("stdin"):
                stdin = open(spec["stdin"], "rb")

                def close_input():
                    nonlocal file_error
                    try:
                        stdin.close()
                    except OSError as exc:
                        file_error = f"Failed to close process input: {exc}"

                launch_resources.callback(close_input)

            def accept():
                launch_resources.close()
                running = status_reply(RunState.RUNNING)
                try:
                    publish_state(receipt_id, running)
                except OSError:
                    # The prelaunch receipt still identifies the accepted job.
                    # A temporary publication failure is not a producer failure.
                    logging.getLogger(__name__).warning("Unable to publish running supervisor state", exc_info=True)
                try:
                    _send_submission(response, running, remote_id)
                except OSError:
                    # The initial socket alone owns attached lifetime.
                    logging.getLogger(__name__).warning("Unable to deliver supervisor acceptance", exc_info=True)

            process, exited = await start_piped_process(
                spec["argv"], cwd=spec["directory"], stdin=stdin,
                merge_stderr="err" not in streams.channels, limit=_CHUNK,
            )
            outcome = await collect_piped_process(
                process, exited, streams.stop_requested, streams.publish,
                on_started=accept, on_exit=native_exit, chunk_size=_CHUNK,
            )
        file_error = outcome.get("file_error", file_error)
    except Exception as exc:
        if outcome is None:
            outcome = status_reply(
                RunState.FAILED, process.returncode if process is not None else _LAUNCH_FAILURE_RETURN_CODE,
                failure_phase=FailurePhase.LAUNCH if process is None else FailurePhase.EXECUTION,
                error=_exception_message(exc),
            )
        elif file_error is None:
            file_error = _exception_message(exc)
    except BaseException:
        # Interruption leaves any already published native exit pending.
        # It does not confirm that all producer output has been settled.
        outcome = None
        raise
    finally:
        if initial_socket is not None:
            initial_socket.close()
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
                publish_state(receipt_id, outcome)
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
            except OSError:
                logging.getLogger(__name__).warning("Unable to deliver final supervisor acceptance", exc_info=True)
            finally:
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
