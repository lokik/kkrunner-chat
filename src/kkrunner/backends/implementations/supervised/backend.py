"""Installed supervisor target operations."""

from __future__ import annotations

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
    ObservationUnavailable,
    SubmissionNotStarted,
    decode_job_status,
)
from kkrunner.backends.implementations.supervised import mailbox
from kkrunner.backends.implementations.supervised.streams import (
    CANCEL_ACK,
    relay_observation,
)
from kkrunner.backends.implementations.supervised.worker import _SPEC_ENV
from kkrunner.backends.support.messages import (
    collect_statuses,
    ExecutionRequest,
    RecoveryReply,
    StatusReply,
    SubmissionReply,
    validate_request,
    status_reply,
)
from kkrunner.execution import FailurePhase, MpiNotFoundWarning, RunState
from kkrunner.files.availability import prepare_target_outputs
from kkrunner.files.streams import select_stream_paths, validate_offsets
from kkrunner.remote.handles import decode_handle
from kkrunner.remote.stream import FrameDecoder, MAX_CHUNK, message_writer
from kkrunner.targets.contracts import framed_operation
from kkrunner.support.process_identity import ProcessIdentity


def decode_supervised_handle(value):
    data = decode_handle(value, "kkrunner")
    try:
        data["identity"] = ProcessIdentity.from_dict(data.get("identity"))
    except ValueError as exc:
        raise ValueError("Invalid remote execution id") from exc
    if not (mailbox.valid_receipt_id(data.get("receipt_id"))
            and isinstance(data.get("socket_path"), str) and data["socket_path"]):
        raise ValueError("Invalid remote execution id")
    return data


class SupervisedBackend(Backend):
    """Native target operations, independent of endpoints and transport."""

    name = "kkrunner"
    default_detached = True
    flexible_detachment = True

    @staticmethod
    def submit(request: ExecutionRequest) -> SubmissionReply:
        """Launch a detached calculation; read only its acceptance."""
        with _launch(request, observe=False) as connection:
            return _read_submission(connection)

    @staticmethod
    @framed_operation
    async def stream(request, *, write, output=True, control=None):
        """Relay the supervisor's single acceptance and observation stream."""
        try:
            connection = _launch(request, output=output)
        except SubmissionNotStarted as exc:
            send = await message_writer(write)
            await send("terminal", dict(status_reply(RunState.FAILED, failure_phase=FailurePhase.SUBMISSION,
                                                     error=str(exc)), remote_id=None))
            return
        with connection:
            await relay_observation(None, None, write, connection=connection, control=control)

    @staticmethod
    def status(remote_ids):
        return collect_statuses(_status_for_identity, remote_ids)

    @staticmethod
    def cancel(remote_id: str, timeout: float = 1.0) -> StatusReply:
        handle = decode_supervised_handle(remote_id)
        status = _status(handle, remote_id)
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
        status = _status(handle, remote_id)
        if error is not None and not RunState(status["state"]).is_terminal:
            raise error
        return status

    @staticmethod
    def acknowledge(remote_id: str) -> bool:
        handle = decode_supervised_handle(remote_id)
        facts = _status(handle, remote_id)
        if RunState(facts["state"]).is_terminal and not facts.get("output_pending"):
            return mailbox.remove_state(handle["receipt_id"])
        return False

    @staticmethod
    def recover(
        run_id: str, backend_options: dict, *, submitted_at: str | None = None,
    ) -> RecoveryReply:
        receipt_id = mailbox.receipt_id_for_submission(run_id)
        receipt = mailbox.read_receipt(receipt_id)
        if receipt is None:
            return None
        remote_id = receipt["remote_id"]
        if decode_supervised_handle(remote_id)["receipt_id"] != receipt_id:
            raise ValueError("Invalid remote execution id")
        return {"remote_id": remote_id}

    @staticmethod
    @framed_operation
    async def follow(
        remote_id,
        *,
        write,
        stdout_offset=0,
        stderr_offset=0,
        stdout_path=None,
        stderr_path=None,
        output=True,
        control=None,
    ):
        """Wait for a supervisor; request output only when explicitly selected."""
        handle = decode_supervised_handle(remote_id)
        paths = select_stream_paths(
            {"out": stdout_path, "err": stderr_path}, include_unnamed=True,
        )
        offsets = {kind: offset for kind, offset in (("out", stdout_offset), ("err", stderr_offset))
                   if kind in paths}

        path = handle["socket_path"]

        validate_offsets(paths, offsets)
        await relay_observation(path, offsets, write, output=output, control=control)


def _status_for_identity(remote_id):
    return _status(decode_supervised_handle(remote_id), remote_id)


def _status(handle, remote_id) -> StatusReply:
    """Observe an already validated supervisor handle."""
    # Probe first: a confirmed dead worker cannot publish a later state.
    # An alive worker may advance during the read; either snapshot is valid.
    running = handle["identity"].is_running()
    error = "Supervisor exited without an available output receipt" if running is False else None
    try:
        receipt = mailbox.read_receipt(handle["receipt_id"])
        if receipt is not None and receipt["remote_id"] == remote_id:
            facts = receipt.get("status")
            status = decode_job_status(facts)
            if status.state in (RunState.NEW, RunState.UNKNOWN) or status.output_pending is None:
                raise ValueError("Unconfirmed native state or publication")
            if status.state.is_terminal:
                if error is not None and status.output_pending:
                    return dict(facts, output_pending=False, file_error=error)
                return facts
            if running is True:
                return facts
    except (TypeError, ValueError) as exc:
        raise OSError(f"Invalid supervisor state: {exc}") from exc
    # The receipt may already have been acknowledged.
    return status_reply(RunState.UNKNOWN, file_error=error)


def _launch(request: ExecutionRequest, *, observe=True, output=True):
    """Launch once and transfer one connection to the invoking caller."""
    if os.name != "posix":
        raise SubmissionNotStarted("Managed local execution requires POSIX process groups and Unix sockets")
    from kkrunner.backends.support.process import prepare_mpi

    # Everything here happens before launching a supervisor. A failed local
    # filesystem setup proves that submission never started, unlike a lost
    # reply after Popen.
    try:
        SupervisedBackend.validate_options(**(request.get("backend_options") or {}))
        validate_request(request)
        submission_key = request.get("submission_key")
        receipt_id = uuid4().hex if submission_key is None else mailbox.receipt_id_for_submission(submission_key)
        if submission_key is not None and "\x00" in submission_key:
            raise ValueError("Invalid submission key")
        if not request["detached"] and not observe:
            raise ValueError("Attached supervisor requires an initial observer")
        argv, use_stdin, warning = prepare_mpi(request)
        if warning is not None:
            warnings.warn(warning, MpiNotFoundWarning, stacklevel=2)
        directory = Path(request["directory"])
        directory.mkdir(parents=True, exist_ok=True)

        output_path = request.get("output_file")
        error_path = request.get("error_file")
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

    worker_spec = {
        "argv": argv,
        "directory": os.fspath(directory),
        "stdin": request.get("stdin") if use_stdin else None,
        "channels": channels,
        "detached": request["detached"],
        "receipt_id": receipt_id,
        "initial_output": observe and output,
    }
    env = os.environ.copy()
    env["KKRunner_RUN_ID"] = submission_key or receipt_id
    try:
        client, supervisor = socket.socketpair()
    except OSError as exc:
        raise SubmissionNotStarted(str(exc)) from exc

    try:
        with supervisor:
            worker_spec["initial_follower_fd"] = supervisor.fileno()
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
                pass_fds=(supervisor.fileno(),),
            )
    except BaseException as exc:
        client.close()
        if isinstance(exc, OSError):
            raise SubmissionNotStarted(str(exc)) from exc
        raise
    return client


def _read_submission(connection):
    """Consume only the acceptance from the shared framed protocol."""
    decoder = FrameDecoder(None)
    while chunk := connection.recv(MAX_CHUNK):
        for kind, _, reply in decoder.feed(chunk):
            if kind in ("started", "terminal"):
                return reply
            raise ObservationUnavailable("Output preceded supervisor acceptance")
    raise ObservationUnavailable("Missing or incomplete supervisor submission reply")
