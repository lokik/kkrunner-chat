"""Installed supervisor target operations."""

from __future__ import annotations

import inspect
import json
import os
import socket
import subprocess
import sys
import warnings
from pathlib import Path
from uuid import uuid4

from kkrunner.backends.contracts import (
    Backend,
    BackendCapability,
    SubmissionNotStarted,
)
from kkrunner.backends.implementations.supervised import mailbox
from kkrunner.backends.implementations.supervised.streams import (
    CANCEL_ACK,
    SupervisorConnectionError,
    follow_socket,
    stream_paths,
    validate_offsets,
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
from kkrunner.remote.handles import decode_handle
from kkrunner.support.process_identity import ProcessIdentity


class SupervisedBackend(Backend):
    """Native target operations, independent of endpoints and transport."""

    name = "kkrunner"
    execution_mode = "managed"
    default_detached = True
    supports = frozenset({
        BackendCapability.REATTACH, BackendCapability.STATUS, BackendCapability.RECOVER,
        BackendCapability.INDEPENDENT_OUTCOME,
        BackendCapability.CANCEL, BackendCapability.SUBMIT_AND_FOLLOW, BackendCapability.ACKNOWLEDGE,
        BackendCapability.FLEXIBLE_DETACHMENT,
    })

    @staticmethod
    def acknowledge_submission(run_id: str) -> bool:
        return mailbox.acknowledge_submission(run_id)

    @staticmethod
    def submit(request: ExecutionRequest) -> SubmissionReply:
        """Launch a detached calculation without an initial observer."""
        reply, _ = _submit(request)
        return reply

    @staticmethod
    async def submit_and_follow(request, *, stdout, stderr, started, output=True, control=None):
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
            live_only = tuple(kind for kind, path in paths.items() if path is None) if control is not None else ()
            return await follow_socket(
                None, offsets, stdout, stderr, live_only=live_only,
                connection=client, output=output, control=control,
            )

    @staticmethod
    def status(remote_ids):
        return collect_statuses(_status_for_identity, remote_ids)

    @staticmethod
    def cancel(remote_id: str, timeout: float = 1.0) -> StatusReply:
        handle = decode_handle(remote_id, expected_kind="kkrunner")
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
        handle = decode_handle(remote_id, expected_kind="kkrunner")
        return mailbox.acknowledge_outcome(
            handle["receipt_id"], active_path=Path(handle["socket_path"]).with_name("active"),
        )

    @staticmethod
    def recover(
        run_id: str, backend_options: dict, *, submitted_at: str | None = None,
    ) -> RecoveryReply:
        return mailbox.recover_submission(run_id)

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
    ):
        """Wait for a supervisor; request output only when explicitly selected."""
        handle = decode_handle(remote_id, expected_kind="kkrunner")
        paths = stream_paths(stdout_path, stderr_path)
        offsets = {kind: offset for kind, offset in (("out", stdout_offset), ("err", stderr_offset))
                   if kind in paths}

        path = handle["socket_path"]

        live_only = tuple(kind for kind, path in paths.items() if path is None) if control is not None else ()

        validate_offsets(paths, offsets)
        requires_live_replay = any(paths[kind] is None and offset is not None
                                   for kind, offset in offsets.items())
        try:
            return await follow_socket(path, offsets, stdout, stderr, live_only=live_only,
                                       output=output, control=control)
        except SupervisorConnectionError:
            # A completed supervisor has removed its transient socket. Replay
            # declared spools once, without the historical polling lifecycle.
            facts = _status(handle)
            if not RunState(facts["state"]).is_terminal or facts.get("output_pending"):
                raise
            if not output:
                return facts
            # A launch failure has no calculation output to recover.
            if (facts["state"] == RunState.FAILED.value
                    and facts.get("failure_phase") == FailurePhase.LAUNCH.value
                    and all(offset is None or (type(offset) is int and offset == 0)
                            for offset in offsets.values())):
                return facts
            # A numeric cursor requests exact delivery. A disconnected live-only
            # stream cannot be reconstructed, even if the other channel has a spool.
            if requires_live_replay:
                raise ValueError("Live-only output cannot be recovered after observation was lost")
            if not any(path is not None for path in paths.values()):
                raise ValueError("Output was live-only and cannot be reattached")
            from kkrunner.support.growing_file_tail import controlled_named_files

            # A completed named spool must exist; unlike a growing file it
            # cannot still be awaiting creation by the calculation.
            for path in set(paths.values()) - {None}:
                os.stat(path)
            return await controlled_named_files(
                facts, stdout, stderr, stdout_path=paths["out"], stderr_path=paths.get("err"),
                stdout_offset=offsets["out"], stderr_offset=offsets.get("err"),
                poll_interval=poll_interval, output=output, control=control,
            )


def _status_for_identity(remote_id):
    return _status(decode_handle(remote_id, expected_kind="kkrunner"))


def _status(handle) -> StatusReply:
    """Observe an already validated supervisor handle."""
    outcome = mailbox.read_outcome(handle["receipt_id"])
    if outcome is None:
        active = Path(handle["socket_path"]).with_name("active")
        try:
            facts = json.loads(active.read_text())
        except FileNotFoundError:
            facts = None
        running = ProcessIdentity.from_dict(handle["identity"]).is_running()
        if facts is not None and running:
            return facts
        # Completion may have been published while checking liveness.
        outcome = mailbox.read_outcome(handle["receipt_id"])
        if outcome is None:
            if running:
                return status_reply(RunState.UNKNOWN)
            error = "Supervisor exited without an available output receipt"
            if facts is not None and facts.get("output_pending"):
                return dict(facts, output_pending=False, file_error=error)
            # The receipt may already have been acknowledged. Only a
            # client awaiting publication can interpret its absence.
            return status_reply(RunState.UNKNOWN, file_error=error)
    return outcome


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
        channels = stream_paths(output_path, error_path)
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
        "submission_key": submission_key if request["detached"] else None,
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
