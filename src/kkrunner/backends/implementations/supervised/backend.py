"""Installed supervisor target operations."""

from __future__ import annotations

import inspect
import json
import os
import re
import socket
import subprocess
import sys
import warnings
from pathlib import Path
from uuid import uuid4

from kkrunner.backends.contracts import (
    Backend,
    SubmissionNotStarted,
)
from kkrunner.backends.implementations.supervised import mailbox
from kkrunner.backends.implementations.supervised.streams import (
    CANCEL_ACK,
    SupervisorConnectionError,
    follow_socket,
)
from kkrunner.backends.implementations.supervised.worker import _SPEC_ENV
from kkrunner.backends.support.messages import (
    collect_statuses,
    ExecutionRequest,
    RecoveryReply,
    StatusReply,
    SubmissionReply,
    normalize_request,
    status_reply,
)
from kkrunner.execution import FailurePhase, MpiNotFoundWarning, RunState
from kkrunner.files.availability import prepare_target_outputs
from kkrunner.files.streams import select_stream_paths, validate_offsets
from kkrunner.remote.handles import decode_handle
from kkrunner.support.process_identity import ProcessIdentity


def decode_supervised_handle(value):
    data = decode_handle(value, "kkrunner")
    try:
        data["identity"] = ProcessIdentity.from_dict(data.get("identity"))
    except ValueError as exc:
        raise ValueError("Invalid remote execution id") from exc
    if not (isinstance(data.get("receipt_id"), str)
            and re.fullmatch(r"[0-9a-f]{32}", data["receipt_id"])
            and isinstance(data.get("socket_path"), str) and data["socket_path"]):
        raise ValueError("Invalid remote execution id")
    return data


class SupervisedBackend(Backend):
    """Native target operations, independent of endpoints and transport."""

    name = "kkrunner"
    default_detached = True
    flexible_detachment = True

    @staticmethod
    def acknowledge_submission(run_id: str) -> bool:
        return mailbox.acknowledge_submission(run_id)

    @staticmethod
    def submit(request: ExecutionRequest) -> SubmissionReply:
        """Launch a detached calculation without an initial observer."""
        reply, _ = _submit(request)
        return reply

    @staticmethod
    async def stream(request, *, stdout, stderr, started, output=True, control=None):
        """Launch with an inherited FOLLOW connection; no later attach is needed."""
        try:
            client, supervisor = socket.socketpair()
        except OSError as exc:
            return dict(status_reply(RunState.FAILED, failure_phase=FailurePhase.SUBMISSION,
                                     error=str(exc)), remote_id=None)
        with client, supervisor:
            try:
                # The supervisor already owns a FOLLOW endpoint before the
                # calculation can begin.
                reply, paths = _submit(request, initial_follower=supervisor, initial_output=output)
            except SubmissionNotStarted as exc:
                return dict(status_reply(RunState.FAILED, failure_phase=FailurePhase.SUBMISSION,
                                         error=str(exc)), remote_id=None)
            notification = started(reply)
            if inspect.isawaitable(notification):
                await notification
            if reply["state"] != RunState.RUNNING.value:
                return reply
            offsets = dict.fromkeys(paths, 0)
            return await follow_socket(
                None, offsets, stdout, stderr, paths=paths,
                connection=client, output=output, control=control,
            )

    @staticmethod
    def status(remote_ids):
        return collect_statuses(_status_for_identity, remote_ids)

    @staticmethod
    def cancel(remote_id: str, timeout: float = 1.0) -> StatusReply:
        handle = decode_supervised_handle(remote_id)
        status = _status(handle)
        if RunState(status["state"]).is_terminal:
            # Native termination precedes output publication. There is
            # nothing left to cancel even if the receipt is not yet ready.
            return status
        error = None
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                conn.settimeout(timeout)
                conn.connect(handle["socket_path"])
                conn.sendall(b'{"command":"cancel"}\n')
                with conn.makefile("rb") as response:
                    if response.readline(len(CANCEL_ACK) + 1) != CANCEL_ACK:
                        error = RuntimeError("Supervisor rejected cancellation")
        except (FileNotFoundError, ConnectionRefusedError):
            pass
        except (ConnectionResetError, BrokenPipeError) as exc:
            error = exc
        # The worker may retire during dispatch. All handled outcomes share
        # one fresh observation; do not mask failures of a live worker.
        status = _status(handle)
        if error is not None and not RunState(status["state"]).is_terminal:
            raise error
        return status

    @staticmethod
    def acknowledge(remote_id: str) -> bool:
        handle = decode_supervised_handle(remote_id)
        facts = _status(handle)
        if RunState(facts["state"]).is_terminal and not facts.get("output_pending"):
            return mailbox.remove_state(handle["receipt_id"])
        return False

    @staticmethod
    def recover(
        run_id: str, backend_options: dict, *, submitted_at: str | None = None,
    ) -> RecoveryReply:
        receipt = mailbox.recover_submission(run_id)
        if receipt is not None:
            decode_supervised_handle(receipt.get("remote_id") if isinstance(receipt, dict) else None)
        return receipt

    @staticmethod
    async def follow(
        remote_id,
        stdout,
        stderr,
        *,
        stdout_offset=0,
        stderr_offset=0,
        poll_interval=0.1,
        stdout_path=None,
        stderr_path=None,
        output=True,
        control=None,
        recover=False,
    ):
        """Follow a supervisor, or recover from a lost producer stream."""
        handle = decode_supervised_handle(remote_id)
        paths = select_stream_paths(
            {"out": stdout_path, "err": stderr_path}, include_unnamed=True,
        )
        offsets = {kind: offset for kind, offset in (("out", stdout_offset), ("err", stderr_offset))
                   if kind in paths}

        path = handle["socket_path"]

        validate_offsets(paths, offsets)
        loss = None
        if not recover:
            try:
                return await follow_socket(path, offsets, stdout, stderr, paths=paths,
                                           output=output, control=control)
            except SupervisorConnectionError as exc:
                loss = exc
        # A completed supervisor has removed its transient socket. Replay
        # declared spools once, without the historical polling lifecycle.
        facts = _status(handle)
        if not RunState(facts["state"]).is_terminal or facts.get("output_pending"):
            raise loss or SupervisorConnectionError("Supervisor observation lost before completion")
        if not output:
            return facts
        # A launch failure has no calculation output to recover. A
        # positive cursor for a producer that never started is invalid.
        if (facts["state"] == RunState.FAILED.value
                and facts.get("failure_phase") == FailurePhase.LAUNCH.value):
            if any(offset not in (None, 0) for offset in offsets.values()):
                return dict(facts, output_error="Offset is beyond the spool of a calculation that never started")
            return facts
        # Availability is an observation fact, not a native failure.
        # Do not throw away the receipt and force the caller to query it again.
        if any(paths[kind] is None and offset is not None for kind, offset in offsets.items()):
            return dict(facts, output_error="Live-only output cannot be recovered after observation was lost")
        if not any(path is not None for path in paths.values()):
            return dict(facts, output_error="Output was live-only and cannot be reattached")
        from kkrunner.support.growing_file_tail import controlled_named_files

        return await controlled_named_files(
            facts, stdout, stderr, stdout_path=paths["out"], stderr_path=paths.get("err"),
            stdout_offset=offsets["out"], stderr_offset=offsets.get("err"),
            poll_interval=poll_interval, output=output, control=control, required=True,
        )


def _status_for_identity(remote_id):
    return _status(decode_supervised_handle(remote_id))


def _status(handle) -> StatusReply:
    """Observe an already validated supervisor handle."""
    # Probe first: a confirmed dead worker cannot publish a later state.
    # An alive worker may advance during the read; either snapshot is valid.
    running = handle["identity"].is_running()
    facts = mailbox.read_state(handle["receipt_id"])
    error = "Supervisor exited without an available output receipt" if running is False else None
    if facts is not None:
        if RunState(facts["state"]).is_terminal:
            if error is not None and facts.get("output_pending"):
                return dict(facts, output_pending=False, file_error=error)
            return facts
        if running is True:
            return facts
    # The receipt may already have been acknowledged.
    return status_reply(RunState.UNKNOWN, file_error=error)


def _submit(request: ExecutionRequest, *, initial_follower=None, initial_output=True) -> tuple[SubmissionReply, dict[str, str | None]]:
    """Submit one process job and receive the supervisor's native reply."""
    if os.name != "posix":
        raise SubmissionNotStarted("Managed local execution requires POSIX process groups and Unix sockets")
    from kkrunner.backends.support.process import prepare_mpi

    # Everything here happens before launching a supervisor. A failed local
    # filesystem setup proves that submission never started, unlike a lost
    # reply after Popen.
    try:
        SupervisedBackend.validate_options(**dict(request.get("backend_options") or {}))
        request = normalize_request(request)
        if not request["detached"] and initial_follower is None:
            raise ValueError("Attached supervisor requires an initial observer")
        prepared = prepare_mpi(request)
        if prepared["warning"] is not None:
            warnings.warn(prepared["warning"], MpiNotFoundWarning, stacklevel=2)
        execution = prepared["request"]
        directory = Path(request["directory"])
        directory.mkdir(parents=True, exist_ok=True)

        output_path = request["output_file"]
        error_path = request["error_file"]
        channels = select_stream_paths(
            {"out": output_path, "err": error_path}, include_unnamed=True,
        )
        prepare_target_outputs(request)
        # Clearing a declared directory output may also remove stream parents.
        for parent in dict.fromkeys(Path(path).parent for path in channels.values() if path is not None):
            parent.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        # Pre-launch validation and filesystem failures are known non-submissions.
        raise SubmissionNotStarted(str(exc)) from exc

    submission_key = request.get("submission_key")
    worker_spec = {
        "argv": execution["argv"],
        "directory": os.fspath(directory),
        "stdin": execution["stdin"],
        "channels": channels,
        "detached": request["detached"],
        "submission_key": submission_key,
    }
    if initial_follower is not None:
        worker_spec["initial_follower_fd"] = initial_follower.fileno()
        worker_spec["initial_output"] = initial_output
    env = os.environ.copy()
    env["KKRunner_RUN_ID"] = str(submission_key or uuid4().hex)
    try:
        read_fd, write_fd = os.pipe()
    except OSError as exc:
        raise SubmissionNotStarted(str(exc)) from exc

    try:
        try:
            worker_spec["handshake_fd"] = write_fd
            env[_SPEC_ENV] = json.dumps(worker_spec, separators=(",", ":"))
            subprocess.Popen(
                [sys.executable, "-m", "kkrunner.backends.implementations.supervised.worker"],
                cwd=directory,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                start_new_session=True,
                close_fds=True,
                pass_fds=(write_fd,) + (() if initial_follower is None else (initial_follower.fileno(),)),
            )
        except OSError as exc:
            raise SubmissionNotStarted(str(exc)) from exc
        finally:
            os.close(write_fd)

        # Popen transferred ownership. Only an explicit rejection proves
        # non-submission; losing the reply is indeterminate.
        if initial_follower is not None:
            initial_follower.close()
        with os.fdopen(read_fd, "rb", closefd=False) as response:
            try:
                reply = json.load(response)
            except ValueError as exc:
                raise RuntimeError("Missing or incomplete supervisor submission reply") from exc
        if not isinstance(reply, dict):
            raise RuntimeError("Invalid supervisor submission reply")
        remote_id = reply.get("remote_id")
        if remote_id is None and reply.get("state") == "failed" and reply.get("failure_phase") == "submission":
            raise SubmissionNotStarted(reply.get("error") or "Supervisor rejected submission")
        if not isinstance(remote_id, str) or not remote_id:
            raise RuntimeError("Invalid supervisor submission identity")
    finally:
        os.close(read_fd)

    return reply, channels
