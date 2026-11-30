"""Installed supervisor target operations."""

from __future__ import annotations

import inspect
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import warnings
from contextlib import ExitStack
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
    output_callback,
    stream_paths,
    validate_offsets,
)
from kkrunner.backends.implementations.supervised.worker import _SPEC_ENV
from kkrunner.backends.support.messages import (
    ExecutionRequest,
    RecoveryReply,
    RecoveryRequest,
    StatusReply,
    SubmissionReply,
    normalize_request,
    status_reply,
)
from kkrunner.execution import FailurePhase, MpiNotFoundWarning, RunState
from kkrunner.files.availability import prepare_target_outputs
from kkrunner.remote.handles import decode_handle, encode_handle
from kkrunner.support.process_identity import ProcessIdentity


class SupervisedBackend(Backend):
    """Native target operations, independent of endpoints and transport."""

    name = "kkrunner"
    execution_mode = "managed"
    default_detached = True
    _supports = frozenset({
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
                # The launch handshake is bounded by the lifetime of the child
                # pipe, not by a deadline. The supervisor already owns a socket
                # endpoint before the program can begin.
                reply, paths = _submit(request, initial_follower=supervisor, initial_output=output)
            except SubmissionNotStarted as exc:
                return dict(status_reply(RunState.FAILED, failure_phase=FailurePhase.SUBMISSION,
                                         error=str(exc)), remote_id=None)
            notification = started(reply)
            if inspect.isawaitable(notification):
                await notification
            offsets = dict.fromkeys(paths, 0)
            live_only = tuple(kind for kind, path in paths.items() if path is None) if control is not None else ()
            return await follow_socket(
                None, offsets, output_callback(stdout, stderr, offsets, live_only=live_only),
                connection=client, output=output, control=control,
            )

    @staticmethod
    def status(remote_id: str) -> StatusReply:
        handle = decode_handle(remote_id, expected_kind="kkrunner")
        return _status(handle)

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
        run_id: str, request: RecoveryRequest, *, submitted_at: str | None = None,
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

        on_chunk = output_callback(
            stdout, stderr, offsets,
            live_only=tuple(kind for kind, path in paths.items() if path is None) if control is not None else (),
        )

        validate_offsets(paths, offsets)
        requires_live_replay = any(paths[kind] is None and offset is not None
                                   for kind, offset in offsets.items())
        try:
            return await follow_socket(path, offsets, on_chunk, output=output, control=control)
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
    """Submit one process job, preserving the atomic release barrier."""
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
    run_id = str(submission_key or uuid4().hex)
    receipt_id = uuid4().hex
    socket_dir = None
    process = None
    committed = False
    with ExitStack() as parent_fds:
        try:
            # IPC creation belongs inside the launch cleanup boundary.
            socket_dir = tempfile.mkdtemp(prefix="kkrunner-follow-")
            socket_path = os.path.join(socket_dir, "socket")
            worker_spec = {
                "argv": execution["argv"],
                "directory": os.fspath(directory),
                "stdin": execution["stdin"],
                "channels": channels,
                "receipt_id": receipt_id,
                "socket_path": socket_path,
                "detached": request["detached"],
            }
            if initial_follower is not None:
                worker_spec["initial_follower_fd"] = initial_follower.fileno()
                worker_spec["initial_output"] = initial_output
            env = os.environ.copy()
            env["KKRunner_RUN_ID"] = run_id

            with ExitStack() as inherited_fds:
                if initial_follower is not None:
                    inherited_fds.callback(initial_follower.close)
                start_fd, release_fd = os.pipe()
                inherited_fds.callback(os.close, start_fd)
                parent_fds.callback(os.close, release_fd)
                ready_read_fd, ready_write_fd = os.pipe()
                parent_fds.callback(os.close, ready_read_fd)
                inherited_fds.callback(os.close, ready_write_fd)
                worker_spec.update(start_fd=start_fd, ready_fd=ready_write_fd)
                env[_SPEC_ENV] = json.dumps(worker_spec, separators=(",", ":"))
                process = subprocess.Popen(
                    [sys.executable, "-m", "kkrunner.backends.implementations.supervised.worker"],
                    cwd=directory,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=env,
                    start_new_session=True,
                    close_fds=True,
                    pass_fds=(start_fd, ready_write_fd) + (() if initial_follower is None else (initial_follower.fileno(),)),
                )
            # The child owns its inherited endpoints; only the parent ends
            # remain open for the release/readiness handshake.

            identity = ProcessIdentity.read(process.pid)
            if identity is None:
                raise SubmissionNotStarted("Unable to verify the started remote process identity")
            remote_id = encode_handle(
                {
                    "kind": "kkrunner",
                    "identity": identity.to_dict(),
                    "receipt_id": receipt_id,
                    "socket_path": socket_path,
                }
            )

            # Only a caller with a submission key can recover a lost acceptance
            # reply. The backend handle and outcome receipt do not depend on it.
            if request.get("detached") and submission_key is not None:
                mailbox.publish_submission(run_id, {
                    "remote_id": remote_id,
                    "directory": os.fspath(directory),
                    "output_file": output_path,
                    "error_file": error_path,
                })
                committed = True

            os.write(release_fd, b"1")
            committed = True
            if os.read(ready_read_fd, 1) != b"1":
                raise RuntimeError("Remote supervisor did not create its follow socket")
        except BaseException as exc:
            if not committed and process is not None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if not committed and socket_dir is not None:
                shutil.rmtree(socket_dir, ignore_errors=True)
            if isinstance(exc, OSError) and not committed:
                raise SubmissionNotStarted(str(exc)) from exc
            raise

    return {**status_reply(RunState.RUNNING), "remote_id": remote_id}, channels
