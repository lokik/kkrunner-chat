import base64
import io
import json
import sys
from types import SimpleNamespace

from tests._helpers import capture_stream

import pytest
from kkrunner.backends.contracts import ObservationUnavailable

from tests._helpers import follow_backend
from kkrunner.runs import FailurePhase
from kkrunner import RunState
from kkrunner.remote.handles import decode_handle, encode_handle
from kkrunner.remote.stream import STREAM_MAGIC, StreamProtocolError, encode_frame
from kkrunner.backends.implementations.supervised import mailbox as remote_mailbox
from kkrunner.backends.implementations.supervised import backend as process_operations
from kkrunner.backends.implementations.supervised import streams as supervisor
from kkrunner.backends.implementations.supervised import worker as remote_process_worker
from kkrunner.backends.implementations.psij import backend as scheduler_operations
from kkrunner.backends.support import messages
from kkrunner.backends.contracts import SubmissionNotStarted
import asyncio


@pytest.fixture
def worker_socket_path():
    import os
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(prefix="kkrunner-test-", dir="/tmp") as directory:
        yield os.path.join(directory, "socket")


def _process_handle(tmp_path):
    outcome = tmp_path / "remote-outcomes" / ("a" * 32 + ".json")
    handle = {
        "identity": {"pid": 123, "start_time": 456, "time_basis": "linux-ticks", "boot_id": "12345678-1234-4234-8234-123456789abc"},
        "receipt_id": "a" * 32,
        "socket_path": "/tmp/test-supervisor.sock",
    }
    return (handle, encode_handle("kkrunner", handle), outcome)


def _psij_handle(tmp_path, *, executor_name="slurm"):
    handle = {"executor_name": executor_name, "url": None, "native_id": "42"}
    return (handle, encode_handle("psij", handle))


def _write_outcome(path, state, return_code, failure_phase=None):
    from kkrunner.backends.implementations.supervised import mailbox as remote_mailbox

    return remote_mailbox.publish_state("a" * 32, messages.status_reply(state, return_code, failure_phase=failure_phase))


def test_remote_id_is_opaque_backend_handle_without_lifecycle_state(tmp_path):
    handle, remote_id, _ = _process_handle(tmp_path)
    assert remote_id != str(handle)
    decoded = process_operations.decode_supervised_handle(remote_id)
    assert remote_id.startswith("kkrunner:")
    assert decoded["identity"].pid == 123
    assert set(decoded) == {"identity", "receipt_id", "socket_path"}


@pytest.mark.parametrize(
    "state, return_code, phase, error",
    [
        (RunState.UNKNOWN, None, None, None),
        (RunState.RUNNING, None, None, None),
        (RunState.FINISHED, 0, None, None),
        (RunState.CANCELLED, -15, None, None),
        (RunState.FAILED, 7, FailurePhase.EXECUTION, "job failed"),
    ],
)
def test_remote_status_wire_reply_is_shared_between_process_and_psij(
    monkeypatch, tmp_path, state, return_code, phase, error
):
    handle, _, _ = _process_handle(tmp_path)
    handle["socket_path"] = str(tmp_path / "socket")
    process_id = encode_handle("kkrunner", handle)
    _, psij_id = _psij_handle(tmp_path)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path))
    native_state = {
        RunState.UNKNOWN: "NEW", RunState.RUNNING: "ACTIVE",
        RunState.FINISHED: "COMPLETED", RunState.CANCELLED: "CANCELED",
        RunState.FAILED: "FAILED",
    }[state]

    def attach(identity):
        assert scheduler_operations.decode_psij_handle(identity)["native_id"] == "42"
        return SimpleNamespace(status=SimpleNamespace(
            state=SimpleNamespace(name=native_state), exit_code=return_code, message=error,
        ))

    monkeypatch.setattr(scheduler_operations, "_attach_job", attach)
    expected = {
        "state": state.value,
        "return_code": return_code,
        "error": error,
        "failure_phase": None if phase is None else phase.value,
    }
    if state.is_terminal:
        remote_mailbox.publish_state(handle["receipt_id"], expected)
    else:
        monkeypatch.setattr(process_operations.ProcessIdentity, "is_running", lambda self: True)
        if state == RunState.RUNNING:
            remote_mailbox.publish_state(handle["receipt_id"], expected)
    assert process_operations.SupervisedBackend.status([process_id])[0] == expected
    assert scheduler_operations.PsijBackend.status([psij_id])[0] == expected


@pytest.mark.parametrize("payload", [
    "!",
    "%%%invalid",
    base64.urlsafe_b64encode(b"not JSON").decode(),
    base64.urlsafe_b64encode(b"\xff").decode(),
    base64.urlsafe_b64encode(b"[]").decode(),
])
def test_malformed_remote_id_is_rejected_at_decode_boundary(payload):
    with pytest.raises(ValueError, match="Invalid remote execution id"):
        decode_handle("kkrunner:" + payload, "kkrunner")
    with pytest.raises(ValueError, match="Invalid remote execution id"):
        decode_handle(payload, "kkrunner")


def test_handle_envelope_is_independent_of_payload():
    from kkrunner.backends import backend_for_handle

    payload = {"opaque": [1, 2]}
    handle = encode_handle("slurm", payload)
    assert backend_for_handle(handle).name == "slurm"
    assert backend_for_handle("slurm:not-json").name == "slurm"
    assert decode_handle(handle, "slurm") == payload
    with pytest.raises(ValueError):
        decode_handle(handle, "psij")
    with pytest.raises(ValueError):
        backend_for_handle("unknown:payload")


@pytest.mark.parametrize("kind", ["psij", "kkrunner"])
def test_backend_rejects_other_backend_handle_before_native_io(tmp_path, kind):
    _, supervisor_id, _ = _process_handle(tmp_path)
    psij_handle, psij_id = _psij_handle(tmp_path)
    assert scheduler_operations.decode_psij_handle(psij_id) == psij_handle
    backend, wrong_id = (
        (scheduler_operations.PsijBackend, supervisor_id) if kind == "psij"
        else (process_operations.SupervisedBackend, psij_id)
    )
    with pytest.raises(ValueError, match=f"Invalid remote execution id for {kind} backend"):
        backend.status([wrong_id])
    with pytest.raises(ValueError, match=f"Invalid remote execution id for {kind} backend"):
        backend.cancel(wrong_id)
    with pytest.raises(ValueError, match=f"Invalid remote execution id for {kind} backend"):
        asyncio.run(follow_backend(backend, wrong_id, None, None))
    if kind == "kkrunner":
        with pytest.raises(ValueError, match="Invalid remote execution id for kkrunner backend"):
            backend.acknowledge(wrong_id)


@pytest.mark.parametrize("decode,kind,data", [
    (process_operations.decode_supervised_handle, "kkrunner", {
        "identity": {"pid": True, "start_time": 10, "time_basis": "linux-ticks",
                     "boot_id": "12345678-1234-4234-8234-123456789abc"},
        "receipt_id": "a" * 32, "socket_path": "/tmp/socket",
    }),
    (process_operations.decode_supervised_handle, "kkrunner", {
        "identity": {"pid": 11, "start_time": 10, "time_basis": "linux-ticks",
                     "boot_id": "12345678-1234-4234-8234-123456789abc"},
        "receipt_id": "../bad", "socket_path": "/tmp/socket",
    }),
    (scheduler_operations.decode_psij_handle, "psij", {"executor_name": "", "native_id": "10"}),
    (scheduler_operations.decode_psij_handle, "psij", {"executor_name": "slurm", "native_id": None}),
])
def test_remote_id_rejects_wrong_field_types(decode, kind, data):
    with pytest.raises(ValueError, match="Invalid remote execution id"):
        decode(encode_handle(kind, data))


@pytest.mark.parametrize("running", [None, False, True])
@pytest.mark.parametrize("exited", [False, True])
def test_supervisor_liveness_preserves_confirmed_native_facts(tmp_path, monkeypatch, running, exited):
    handle, _, _ = _process_handle(tmp_path)
    handle["socket_path"] = str(tmp_path / "socket")
    remote_id = encode_handle("kkrunner", handle)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(process_operations.ProcessIdentity, "is_running", lambda self: running)
    facts = (messages.status_reply(RunState.FINISHED, 0, output_pending=True)
             if exited else messages.status_reply(RunState.RUNNING))
    remote_mailbox.publish_state(handle["receipt_id"], facts)
    reply = process_operations.SupervisedBackend.status([remote_id])[0]
    if running is False:
        assert reply["state"] == ("finished" if exited else "unknown")
        assert reply["return_code"] == (0 if exited else None)
        assert not reply.get("output_pending")
        assert reply["file_error"]
    elif running is None and not exited:
        assert reply == messages.status_reply(RunState.UNKNOWN)
    else:
        assert reply == facts

    # A completed receipt remains authoritative even if liveness is unknown.
    _write_outcome(tmp_path / "unused", RunState.FINISHED, 0)
    assert process_operations.SupervisedBackend.status([remote_id])[0] == messages.status_reply(RunState.FINISHED, 0)


def test_mailbox_receipt_survives_until_client_ack(tmp_path, monkeypatch):
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path))
    _, remote_id, outcome = _process_handle(tmp_path)
    monkeypatch.setattr(process_operations.ProcessIdentity, "is_running", lambda self: False)
    assert process_operations.SupervisedBackend.status([remote_id])[0]["state"] == RunState.UNKNOWN.value
    _write_outcome(outcome, RunState.FINISHED, 0)
    assert process_operations.SupervisedBackend.status([remote_id])[0]["state"] == RunState.FINISHED.value
    assert process_operations.SupervisedBackend.status([remote_id])[0]["state"] == RunState.FINISHED.value
    assert process_operations.SupervisedBackend.acknowledge(remote_id) is True
    assert process_operations.SupervisedBackend.acknowledge(remote_id) is False
    assert not outcome.exists()


def test_status_distinguishes_launch_and_execution_failure(tmp_path, monkeypatch):
    _, remote_id, outcome = _process_handle(tmp_path)
    monkeypatch.setattr(process_operations.ProcessIdentity, "is_running", lambda self: False)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path))
    _write_outcome(outcome, RunState.FAILED, 127, FailurePhase.LAUNCH)
    launch = process_operations.SupervisedBackend.status([remote_id])[0]
    assert launch["state"] == RunState.FAILED.value
    assert launch["failure_phase"] == FailurePhase.LAUNCH.value
    process_operations.SupervisedBackend.acknowledge(remote_id)
    _write_outcome(outcome, RunState.FAILED, 3, FailurePhase.EXECUTION)
    execution = process_operations.SupervisedBackend.status([remote_id])[0]
    assert execution["state"] == RunState.FAILED.value
    assert execution["return_code"] == 3
    assert execution["failure_phase"] == FailurePhase.EXECUTION.value


def _stub_terminal_psij_job(monkeypatch, state, return_code, observed):
    from types import SimpleNamespace

    class Job:
        status = SimpleNamespace(state=SimpleNamespace(name=state), exit_code=return_code, message=None)

        def set_job_status_callback(self, callback):
            self.callback = callback

        def wait(self):
            observed.append("wait")
            return self.status

    def attach(identity):
        observed.append(("attach", scheduler_operations.decode_psij_handle(identity)["native_id"]))
        return Job()

    monkeypatch.setattr(scheduler_operations, "_attach_job", attach)


@pytest.mark.parametrize(
    "native_state, return_code, expected_state, expected_phase",
    [
        ("COMPLETED", 0, RunState.FINISHED, None),
        ("FAILED", 7, RunState.FAILED, FailurePhase.EXECUTION),
        ("COMPLETED", 7, RunState.FAILED, FailurePhase.EXECUTION),
    ],
)
def test_non_slurm_follow_uses_psij_terminal_without_slurm_queries(
    tmp_path, monkeypatch, native_state, return_code, expected_state, expected_phase,
):
    _, remote_id = _psij_handle(tmp_path, executor_name="pbs")
    observed = []
    _stub_terminal_psij_job(monkeypatch, native_state, return_code, observed)
    from kkrunner.backends.implementations.slurm import scheduler
    monkeypatch.setattr(scheduler, "_scheduler_output",
                        lambda *args: pytest.fail("PBS must not query Slurm"))
    outcome = asyncio.run(capture_stream(scheduler_operations.PsijBackend.follow, remote_id, io.BytesIO(), io.BytesIO()))
    assert outcome == {
        "state": expected_state.value,
        "return_code": return_code,
        "failure_phase": None if expected_phase is None else expected_phase.value,
        "error": None,
    }
    assert observed == [("attach", "42")]


def test_cancel_requests_supervisor_without_inventing_terminal_state(tmp_path, monkeypatch):
    handle, _, outcome = _process_handle(tmp_path)
    handle["socket_path"] = str(tmp_path / "socket")
    remote_id = encode_handle("kkrunner", handle)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path))
    remote_mailbox.publish_state(handle["receipt_id"], messages.status_reply(RunState.RUNNING))
    monkeypatch.setattr(process_operations.ProcessIdentity, "is_running", lambda self: True)
    sent = []

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def settimeout(self, timeout):
            pass

        def connect(self, path):
            assert path == handle["socket_path"]

        def sendall(self, data):
            sent.append(data)

        def makefile(self, mode):
            assert mode == "rb"
            return io.BytesIO(supervisor.CANCEL_ACK)

    monkeypatch.setattr(process_operations.socket, "socket", lambda *args: Connection())
    status = process_operations.SupervisedBackend.cancel(remote_id)
    assert sent == [b'{"command":"cancel"}\n']
    assert status["state"] == RunState.RUNNING.value
    assert remote_mailbox.read_state(handle["receipt_id"]) == status
    assert not process_operations.SupervisedBackend.acknowledge(remote_id)


def test_cancel_after_natural_completion_keeps_backend_outcome(tmp_path, monkeypatch):
    _, remote_id, _ = _process_handle(tmp_path)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path))
    _write_outcome(None, RunState.FINISHED, 0)

    def forbidden(*args):
        raise AssertionError("Terminal process must not receive cancellation")

    monkeypatch.setattr(process_operations.socket, "socket", forbidden)
    status = process_operations.SupervisedBackend.cancel(remote_id)
    assert status["state"] == RunState.FINISHED.value
    assert status["return_code"] == 0


@pytest.mark.parametrize("tracked", [False, True])
def test_supervisor_creates_its_own_submission_identity(tmp_path, monkeypatch, tracked):
    import os
    from pathlib import Path

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    rd, wr = os.pipe()
    key = "launch-key" if tracked else None
    spec = {"handshake_fd": wr, "submission_key": key}
    captured = []

    async def run(received, remote_id):
        handle = process_operations.decode_supervised_handle(remote_id)
        assert handle["identity"] == process_operations.ProcessIdentity.read(os.getpid())
        assert handle["receipt_id"] == received["receipt_id"]
        assert handle["socket_path"] == received["socket_path"]
        directory = Path(handle["socket_path"]).parent
        assert directory.is_dir()
        captured.append(remote_id)
        if tracked:
            assert remote_mailbox.recover_submission(key) == {"remote_id": remote_id}
        else:
            assert not list((tmp_path / "state").rglob("*.json"))
        remote_process_worker._send_submission(
            os.fdopen(wr, "w", encoding="utf-8"), messages.status_reply(RunState.RUNNING), remote_id,
        )
        return 42

    monkeypatch.setattr(remote_process_worker, "_run", run)
    monkeypatch.setenv(remote_process_worker._SPEC_ENV, json.dumps(spec))
    with os.fdopen(rd, "rb") as response:
        assert remote_process_worker.main() == 42
        assert json.load(response) == dict(messages.status_reply(RunState.RUNNING), remote_id=captured[0])
    assert not Path(process_operations.decode_supervised_handle(captured[0])["socket_path"]).parent.exists()


@pytest.mark.parametrize("detached", [False, True])
def test_supervisor_recovers_result_after_launcher_loss(tmp_path, monkeypatch, detached):
    import os
    from pathlib import Path

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    rd, wr = os.pipe()
    os.close(rd)
    spec = {
        "argv": [sys.executable, "-c", "from pathlib import Path; Path('completed').touch()"],
        "directory": str(tmp_path),
        "channels": {"out": None, "err": None},
        "submission_key": "released-run",
        "handshake_fd": wr,
        "detached": detached,
    }
    if not detached:
        import socket
        client, supervisor = socket.socketpair()
        spec["initial_follower_fd"] = supervisor.detach()
        client.close()
    monkeypatch.setenv(remote_process_worker._SPEC_ENV, json.dumps(spec))
    assert (remote_process_worker.main() == 0) == detached
    assert (tmp_path / "completed").exists() == detached
    recovered = remote_mailbox.recover_submission("released-run")
    handle = process_operations.decode_supervised_handle(recovered["remote_id"])
    facts = remote_mailbox.read_state(handle["receipt_id"])
    assert facts["state"] == ("finished" if detached else "cancelled")
    assert facts["error"] is None
    assert not Path(handle["socket_path"]).parent.exists()
    with pytest.raises(OSError):
        os.fstat(wr)


@pytest.mark.parametrize("failure", ["identity", "directory"])
def test_supervisor_rejects_submission_before_start(tmp_path, monkeypatch, failure):
    import os

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    rd, wr = os.pipe()
    monkeypatch.setenv(remote_process_worker._SPEC_ENV, json.dumps({
        "handshake_fd": wr, "submission_key": "never-started",
    }))
    monkeypatch.setattr(remote_process_worker, "_run", lambda *_: pytest.fail("worker must not start"))
    if failure == "identity":
        monkeypatch.setattr(remote_process_worker.ProcessIdentity, "read", classmethod(lambda cls, pid: None))
        error, message = RuntimeError, "Unable to verify"
    else:
        def fail_directory(**kwargs):
            raise OSError("cannot allocate socket directory")
        monkeypatch.setattr(remote_process_worker.tempfile, "mkdtemp", fail_directory)
        error, message = OSError, "cannot allocate"
    with os.fdopen(rd, "rb") as response:
        with pytest.raises(error, match=message):
            remote_process_worker.main()
        reply = json.load(response)
        assert reply["state"] == "failed"
        assert reply["failure_phase"] == "submission"
        assert reply["remote_id"] is None
        assert message in reply["error"]
    with pytest.raises(OSError):
        os.fstat(wr)
    assert remote_mailbox.recover_submission("never-started") is None


def test_direct_follow_uses_shared_socket_protocol(tmp_path, monkeypatch, worker_socket_path):
    """The target command and the supervisor must agree on frames and offsets."""
    import asyncio
    import os
    import sys

    async def exercise():
        monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
        rd, wr = os.pipe()
        spec = {
            "argv": [
                sys.executable,
                "-c",
                "import sys,time; print('stdout', flush=True); print('stderr', file=sys.stderr, flush=True); time.sleep(.1)",
            ],
            "directory": str(tmp_path),
            "channels": {"out": str(tmp_path / "stdout"), "err": str(tmp_path / "stderr")},
            "receipt_id": "a" * 32,
            "handshake_fd": wr,
            "socket_path": worker_socket_path,
            "detached": True,
        }
        worker = asyncio.create_task(remote_process_worker._run(spec, "test-identity"))
        with os.fdopen(rd, "rb") as source:
            assert await asyncio.to_thread(json.load, source) == dict(messages.status_reply(RunState.RUNNING), remote_id="test-identity")
            socket_path = worker_socket_path
        remote_id = encode_handle("kkrunner", {
            "socket_path": socket_path,
            "identity": process_operations.ProcessIdentity.read(os.getpid()).to_dict(),
            "receipt_id": "a" * 32,
        })
        out, err = (io.BytesIO(), io.BytesIO())
        terminal = await follow_backend(process_operations.SupervisedBackend,
            remote_id,
            out,
            err,
            stdout_path=spec["channels"]["out"],
            stderr_path=spec["channels"]["err"],
        )
        assert terminal["state"] == "finished"
        assert out.getvalue() == b"stdout\n"
        assert err.getvalue() == b"stderr\n"
        assert await worker == 0

    asyncio.run(exercise())


def test_ssh_psij_cleanup_removes_declared_outputs_before_submit(tmp_path, monkeypatch):
    """The PSI/J target must protect caches and clear stale outputs before submit."""
    from types import SimpleNamespace

    output = tmp_path / "previous.dat"
    kept = tmp_path / "cache.pot"
    output.write_bytes(b"stale")
    kept.write_bytes(b"restart")

    job = SimpleNamespace(
        native_id="native-123",
        status=SimpleNamespace(state=SimpleNamespace(name="ACTIVE"), exit_code=None, message=None),
    )
    submitted = []

    class Executor:
        def submit(self, candidate):
            assert candidate is job
            assert not output.exists()
            assert kept.read_bytes() == b"restart"
            submitted.append(candidate)

    def job_spec(**kwargs):
        assert kwargs["directory"] == str(tmp_path)
        assert kwargs["executable"] == "true"
        return kwargs

    def create_job(spec):
        assert spec["arguments"] == []
        return job

    psij = SimpleNamespace(JobSpec=job_spec, Job=create_job)
    monkeypatch.setattr(scheduler_operations, "_create_executor", lambda options: (psij, Executor()))
    request = {
        "submission_key": "d" * 32,
        "backend": "psij",
        "directory": str(tmp_path),
        "argv": ["true"],
        "detached": True,
        "output_declarations": [[str(output), "file"]],
        "protected_declarations": [[str(kept), "file"]],
    }
    response = scheduler_operations.PsijBackend.submit(request)
    assert response["remote_id"]
    assert submitted == [job]


def test_scheduler_request_protects_remote_cache_wildcards(tmp_path):
    """PSI/J cleanup must see cache globs, not just locally staged cache files."""
    request = {
        "directory": str(tmp_path),
        "argv": ["program"],
        "detached": True,
        "protected_declarations": [[str(tmp_path / name), "file"] for name in ("case.inp", "known-restart.pot", "external-cache.pot")]
        + [[str(tmp_path / "restart-*.pot"), "pattern"]],
        "output_file": str(tmp_path / "case.out"),
        "output_declarations": [[str(tmp_path / "*.pot"), "pattern"], [str(tmp_path / "case.out"), "file"]],
    }
    from kkrunner.backends.support.messages import validate_request
    from kkrunner.files.availability import prepare_target_outputs

    for name in ("known-restart.pot", "external-cache.pot", "restart-new.pot", "stale.pot"):
        (tmp_path / name).touch()
    validate_request(request)
    prepare_target_outputs(request)
    assert not (tmp_path / "stale.pot").exists()
    assert all((tmp_path / name).exists() for name in ("known-restart.pot", "external-cache.pot", "restart-new.pot"))


@pytest.mark.skipif(__import__("os").name != "posix", reason="Supervisor needs POSIX process groups and Unix sockets")
def test_failed_submission_ticket_cannot_leave_calculation_running(tmp_path, monkeypatch):
    """A ticket write failure cannot release the producer."""
    from kkrunner.runs.base import SubmissionNotStarted

    marker = tmp_path / "must-not-run"
    request = {
        "submission_key": "a" * 32,
        "backend": "kkrunner",
        "detached": True,
        "directory": str(tmp_path),
        "argv": [
            __import__("sys").executable,
            "-c",
            "from pathlib import Path; Path('must-not-run').write_text('bad')",
        ],
        "output_file": str(tmp_path / "run.out"),
        "error_file": None,
    }

    # The supervisor publishes its own identity. A real filesystem error
    # must reach the launcher as rejection.
    blocked = tmp_path / "blocked-state"
    blocked.write_text("not a directory")
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(blocked))
    with pytest.raises(SubmissionNotStarted, match="blocked-state"):
        process_operations.SupervisedBackend.submit(request)
    assert not marker.exists()


def test_remote_cleanup_preserves_cache_matches_while_removing_stale_outputs(tmp_path):
    from kkrunner.runs.base import ExecutionSpec

    work = tmp_path / "calculation"
    work.mkdir()
    cache = work / "restart.out"
    stale = work / "obsolete.out"
    stdout = work / "run.log"
    input_file = work / "main.inp"
    for file in (cache, stale, stdout, input_file):
        file.write_text(file.name)
    spec = ExecutionSpec.from_declarations(
        argv=("unused",),
        directory=str(work),
        input_file="main.inp",
        output_file="run.log",
        output_files=("*.out",),
        cache_files=("restart.out",),
    )
    from kkrunner.files.availability import prepare_target_outputs

    request = {
        "directory": str(work), "argv": ["true"],
        "output_file": str(work / "run.log"), "output_declarations": [[str(work / "*.out"), "pattern"]],
        "protected_declarations": [[str(work / "main.inp"), "file"], [str(work / "restart.out"), "file"]],
    }
    prepare_target_outputs(request)
    assert cache.read_text() == "restart.out"
    assert input_file.read_text() == "main.inp"
    assert not stale.exists()
    # The worker, not pre-submission cleanup, owns truncating stdout.
    assert stdout.read_text() == "run.log"


def test_remote_cleanup_checks_collisions_before_deleting_any_output(tmp_path):
    from kkrunner.runs.base import ExecutionSpec

    work = tmp_path / "calculation"
    work.mkdir()
    cache = work / "restart.dat"
    stale = work / "old.dat"
    cache.write_text("restart")
    stale.write_text("old")
    spec = ExecutionSpec.from_declarations(
        argv=("unused",),
        directory=str(work),
        input_file=None,
        output_file=None,
        output_files=("old.dat", "restart.dat"),
        cache_files=("restart.dat",),
    )
    from kkrunner.files.availability import prepare_target_outputs

    request = {
        "directory": str(work), "argv": ["true"],
        "output_declarations": [[str(stale), "file"], [str(cache), "file"]], "protected_declarations": [[str(cache), "file"]],
    }
    with pytest.raises(ValueError, match="Explicit output conflicts with input/cache"):
        prepare_target_outputs(request)
    assert stale.read_text() == "old"
    assert cache.read_text() == "restart"


@pytest.mark.parametrize("failure", ("stream_start", "active_state", "startup_cleanup"))
def test_supervisor_prelaunch_failure_publishes_durable_receipt_and_closes_fd(tmp_path, monkeypatch, failure, worker_socket_path):
    import asyncio
    import os

    from kkrunner.backends.implementations.supervised import mailbox as remote_mailbox

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    read_fd, write_fd = os.pipe()
    receipt = "c" * 32
    spec = {
        "argv": ["this-command-must-not-launch"],
        "directory": str(tmp_path),
        "channels": {"out": None, "err": None},
        "receipt_id": receipt,
        "handshake_fd": write_fd,
        "socket_path": worker_socket_path,
        "detached": True,
    }
    finished = []
    original_finish = remote_process_worker.SupervisorStreams.finish

    async def finish(self, outcome=None):
        finished.append(outcome)
        await original_finish(self, outcome)
        if failure == "startup_cleanup":
            raise OSError("cleanup failed")

    monkeypatch.setattr(remote_process_worker.SupervisorStreams, "finish", finish)
    if failure == "stream_start":

        async def broken_start(_self, socket_path):
            raise OSError("failed to initialize socket")

        monkeypatch.setattr(remote_process_worker.SupervisorStreams, "start", broken_start)
    elif failure == "active_state":
        original = remote_process_worker.publish_state

        def fail_active(receipt_id, facts):
            if facts["state"] == "queued":
                raise OSError("socket active state publication failed")
            original(receipt_id, facts)

        monkeypatch.setattr(remote_process_worker, "publish_state", fail_active)
    elif failure == "startup_cleanup":
        async def fail_socket_bind(*args, **kwargs):
            raise OSError("socket bind failed")

        monkeypatch.setattr(asyncio, "start_unix_server", fail_socket_bind)
    try:
        if failure == "startup_cleanup":
            with pytest.raises(OSError, match="cleanup failed"):
                asyncio.run(remote_process_worker._run(spec, "test-identity"))
        else:
            assert asyncio.run(remote_process_worker._run(spec, "test-identity")) == 127
        with os.fdopen(read_fd, "rb") as reader:
            raw = reader.read()
        read_fd = None
        with pytest.raises(OSError):
            os.fstat(write_fd)
        outcome = remote_mailbox.read_state(receipt)
        assert finished == [outcome]
        assert json.loads(raw) == dict(outcome, remote_id="test-identity")
        assert outcome["state"] == RunState.FAILED.value
        assert outcome["failure_phase"] == FailurePhase.LAUNCH.value
        assert outcome["return_code"] == 127
        assert "socket" in outcome["error"].lower() or "pipe" in outcome["error"].lower()
        assert os.path.isdir(os.path.dirname(worker_socket_path))
        assert not os.path.exists(worker_socket_path)
        if failure == "active_state":
            assert "active state publication failed" in outcome["error"]
        if failure == "startup_cleanup":
            assert "socket bind failed" in outcome["error"]
            # Endpoint retirement is after the immutable native receipt.
            assert "cleanup failed" not in outcome["error"]
    finally:
        if read_fd is not None:
            os.close(read_fd)


@pytest.mark.parametrize("launch_failure,close_error", [
    (True, OSError), (False, OSError), (False, RuntimeError),
])
def test_supervisor_stdin_close_failure_preserves_terminal_receipt(
    tmp_path, monkeypatch, launch_failure, worker_socket_path, close_error,
):
    """A failing close() cannot suppress a previous launch error or receipt."""
    import asyncio
    import os
    import sys

    from kkrunner.backends.implementations.supervised import mailbox as remote_mailbox

    original_input = tmp_path / "input"
    original_input.write_bytes(b"input")
    from builtins import open as builtin_open

    class FailingInput:
        def __init__(self):
            self.stream = builtin_open(original_input, "rb")

        def fileno(self):
            return self.stream.fileno()

        def close(self):
            self.stream.close()
            raise close_error("stdin close failed")

    opened = []

    def open_input(path, mode):
        assert path == str(original_input)
        assert mode == "rb"
        obj = FailingInput()
        opened.append(obj)
        return obj

    monkeypatch.setattr(remote_process_worker, "open", open_input, raising=False)
    children = []
    start_process = remote_process_worker.start_piped_process

    async def record_spawn(*args, **kwargs):
        process, exited = await start_process(*args, **kwargs)
        children.append(process)
        return process, exited

    if close_error is RuntimeError:
        monkeypatch.setattr(remote_process_worker, "start_piped_process", record_spawn)
    if launch_failure:

        async def broken_spawn(*args, **kwargs):
            raise FileNotFoundError("calculation executable missing")

        monkeypatch.setattr(remote_process_worker, "start_piped_process", broken_spawn)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    reader, writer = os.pipe()
    receipt_id = "d" * 32 if launch_failure else "e" * 32
    spec = {
        "argv": [sys.executable, "-c", "import time; time.sleep(30)" if close_error is RuntimeError else "pass"],
        "directory": str(tmp_path),
        "stdin": str(original_input),
        "channels": {"out": None, "err": None},
        "receipt_id": receipt_id,
        "handshake_fd": writer,
        "socket_path": worker_socket_path,
        "detached": True,
    }
    try:
        return_code = asyncio.run(asyncio.wait_for(remote_process_worker._run(spec, "test-identity"), 5))
    finally:
        with os.fdopen(reader, "rb") as pipe:
            reply = json.load(pipe)
    receipt = remote_mailbox.read_state(receipt_id)
    expected = receipt if launch_failure or close_error is RuntimeError else messages.status_reply(RunState.RUNNING)
    assert reply == dict(expected, remote_id="test-identity")
    assert opened and opened[0].stream.closed
    if close_error is RuntimeError:
        process, = children
        assert process.returncode is not None
        assert receipt["state"] == RunState.FAILED.value
        assert receipt["return_code"] == process.returncode == return_code
        assert receipt["failure_phase"] == FailurePhase.EXECUTION.value
        assert receipt["error"] == "stdin close failed"
        return
    assert "stdin close failed" in receipt["file_error"]
    if launch_failure:
        assert receipt["state"] == RunState.FAILED.value
        assert return_code == 127
        assert receipt["failure_phase"] == FailurePhase.LAUNCH.value
        assert "calculation executable missing" in receipt["error"]
        assert "stdin close failed" not in receipt["error"]
    else:
        assert return_code == 0
        assert receipt["state"] == RunState.FINISHED.value
        assert receipt["return_code"] == 0
        assert receipt["failure_phase"] is None
        assert receipt["error"] is None


@pytest.mark.parametrize("failure_point", ("pipe", "popen"))
def test_remote_submit_ipc_setup_failure_closes_every_fd(tmp_path, monkeypatch, failure_point):
    """No supervisor can have started; all owned prelaunch IPC must be released."""
    import os

    created = []
    real_pipe = os.pipe

    def pipe():
        if failure_point == "pipe":
            raise OSError("cannot allocate handshake pipe")
        pair = real_pipe()
        created.extend(pair)
        return pair

    monkeypatch.setattr(process_operations.os, "pipe", pipe)

    def fail_popen(*args, **kwargs):
        assert failure_point == "popen"
        assert set(kwargs["pass_fds"]) == {created[1]}
        for fd in created:
            os.fstat(fd)
        raise OSError("cannot allocate process")

    monkeypatch.setattr(process_operations.subprocess, "Popen", fail_popen)
    with pytest.raises(SubmissionNotStarted, match="cannot allocate"):
        process_operations.SupervisedBackend.submit({"argv": (sys.executable,), "directory": str(tmp_path), "detached": True})
    assert len(created) == (0 if failure_point == "pipe" else 2)
    for fd in created:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_supervisor_stream_directory_failure_precedes_submission(tmp_path, monkeypatch):
    from kkrunner.backends.contracts import SubmissionNotStarted

    (tmp_path / "blocked").write_text("not a directory")
    monkeypatch.setattr(
        process_operations.subprocess, "Popen",
        lambda *args, **kwargs: pytest.fail("supervisor must not start"),
    )
    with pytest.raises(SubmissionNotStarted):
        process_operations.SupervisedBackend.submit({
            "directory": str(tmp_path), "argv": [sys.executable, "-c", "pass"],
            "output_file": str(tmp_path / "blocked/stdout"), "detached": True,
        })


def test_remote_submit_json_setup_failure_closes_handshake(tmp_path, monkeypatch):
    """Even a non-I/O failure before Popen cannot strand handshake endpoints."""
    import os

    real_pipe = os.pipe
    created = []

    def pipe():
        pair = real_pipe()
        created.extend(pair)
        return pair

    def broken_json(*args, **kwargs):
        raise TypeError("invalid worker specification")

    monkeypatch.setattr(process_operations.os, "pipe", pipe)
    monkeypatch.setattr(process_operations, "json", SimpleNamespace(dumps=broken_json))
    monkeypatch.setattr(
        process_operations.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("supervisor must not start")
    )
    with pytest.raises(TypeError, match="invalid worker specification"):
        process_operations.SupervisedBackend.submit({"argv": (sys.executable,), "directory": str(tmp_path), "detached": True})
    assert len(created) == 2
    for fd in created:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_legacy_flat_tick_identity_is_rejected():
    handle = {
        "pid": 42,
        "start_time": "123456",
        "receipt_id": "a" * 32,
        "socket_path": "/missing/socket",
    }
    with pytest.raises(ValueError, match="Invalid remote execution id"):
        process_operations.decode_supervised_handle(encode_handle("kkrunner", handle))


def test_legacy_seconds_identity_is_not_reinterpreted_as_ticks():
    handle = {
        "identity": {"pid": 42, "start_time": 123.0, "time_basis": "linux-boot",
                     "boot_id": "12345678-1234-4234-8234-123456789abc"},
        "receipt_id": "a" * 32,
        "socket_path": "/missing/socket",
    }
    with pytest.raises(ValueError, match="Invalid remote execution id"):
        process_operations.decode_supervised_handle(encode_handle("kkrunner", handle))


@pytest.mark.parametrize("attached", [False, True])
@pytest.mark.parametrize("reply_kind", ["rejected", "empty", "partial", "accepted"])
def test_launcher_preserves_submission_certainty(tmp_path, monkeypatch, attached, reply_kind):
    import os

    rejected = dict(messages.status_reply(
        RunState.FAILED, failure_phase=FailurePhase.SUBMISSION, error="Unable to verify",
    ), remote_id=None)
    accepted = dict(messages.status_reply(
        RunState.FAILED, 127, failure_phase=FailurePhase.LAUNCH, error="socket initialization failed",
    ), remote_id="accepted")
    wire = {
        "rejected": json.dumps(rejected).encode(),
        "empty": b"",
        "partial": b'{"state":"running","remote_id":"partial',
        "accepted": json.dumps(accepted).encode(),
    }[reply_kind]
    inherited, started = [], []

    def popen(*args, **kwargs):
        inherited.extend(kwargs["pass_fds"])
        assert len(inherited) == (2 if attached else 1)
        spec = json.loads(kwargs["env"][remote_process_worker._SPEC_ENV])
        assert spec["submission_key"] == "launch-key"
        assert kwargs["start_new_session"] is True
        os.write(inherited[0], wire)

    monkeypatch.setattr(process_operations.subprocess, "Popen", popen)
    monkeypatch.setattr(process_operations, "relay_observation",
                        lambda *args, **kwargs: pytest.fail("No observer was started"))
    request = {"directory": str(tmp_path), "argv": [sys.executable, "-c", "pass"],
               "detached": not attached, "submission_key": "launch-key"}
    if attached:
        operation = lambda: asyncio.run(capture_stream(process_operations.SupervisedBackend.stream,
            request, stdout=io.BytesIO(), stderr=io.BytesIO(), started=started.append,
        ))
    else:
        operation = lambda: process_operations.SupervisedBackend.submit(request)
    if reply_kind == "accepted":
        assert operation() == accepted
    elif reply_kind == "rejected":
        if attached:
            result = operation()
            assert result["failure_phase"] == "submission"
            assert result["error"] == "Unable to verify"
            assert result["remote_id"] is None
        else:
            with pytest.raises(SubmissionNotStarted, match="Unable to verify"):
                operation()
    else:
        with pytest.raises(RuntimeError, match="incomplete supervisor submission reply") as error:
            operation()
        assert not isinstance(error.value, SubmissionNotStarted)
    assert started == ([accepted] if attached and reply_kind == "accepted" else [])
    for fd in inherited:
        with pytest.raises(OSError):
            os.fstat(fd)


@pytest.mark.parametrize(
    "wire, state, phase, expected_error",
    [
        (b"", RunState.FAILED, FailurePhase.LAUNCH, None),
        (b"", RunState.FAILED, FailurePhase.EXECUTION, "unavailable"),
        (b"", RunState.RUNNING, None, ObservationUnavailable),
        (b"", RunState.UNKNOWN, None, ObservationUnavailable),
        (b"", RunState.FINISHED, None, "unavailable"),
        (STREAM_MAGIC[:3], RunState.FAILED, FailurePhase.LAUNCH, None),
        (STREAM_MAGIC, RunState.FAILED, FailurePhase.LAUNCH, None),
        (STREAM_MAGIC + encode_frame("out", b"x")[:2], RunState.FAILED, FailurePhase.LAUNCH, None),
        (STREAM_MAGIC + encode_frame("out", b"x")[:-1], RunState.FAILED, FailurePhase.LAUNCH, None),
        (b"BADMAGIC", RunState.FAILED, FailurePhase.LAUNCH, StreamProtocolError),
    ],
)
def test_follow_uses_confirmed_launch_failure_after_connection_loss(
    tmp_path, monkeypatch, wire, state, phase, expected_error, worker_socket_path
):
    from pathlib import Path

    handle, _, _ = _process_handle(tmp_path)
    handle["socket_path"] = worker_socket_path
    remote_id = encode_handle("kkrunner", handle)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path))
    facts = messages.status_reply(state, 127, failure_phase=phase)
    if state.is_terminal:
        remote_mailbox.publish_state(handle["receipt_id"], facts)
    else:
        monkeypatch.setattr(process_operations.ProcessIdentity, "is_running", lambda self: True)
        if state == RunState.RUNNING:
            remote_mailbox.publish_state(handle["receipt_id"], facts)

    server = None

    async def close_connection(reader, writer):
        try:
            await reader.readline()
            writer.write(wire)
            await writer.drain()
        finally:
            server.close()
            Path(handle["socket_path"]).unlink(missing_ok=True)
            writer.close()
            await writer.wait_closed()

    async def check():
        nonlocal server
        async with await asyncio.start_unix_server(close_connection, handle["socket_path"]) as server:
            out = io.BytesIO()
            following = follow_backend(process_operations.SupervisedBackend, remote_id, out, io.BytesIO())
            if expected_error is None:
                assert await asyncio.wait_for(following, 2) == facts
            elif expected_error == "unavailable":
                assert await asyncio.wait_for(following, 2) == dict(
                    facts, output_error="Live-only output cannot be recovered after observation was lost",
                )
            else:
                message = "Remote stream has an unknown protocol header" if wire == b"BADMAGIC" else None
                with pytest.raises(expected_error, match=message):
                    await asyncio.wait_for(following, 2)
            assert out.getvalue() == b""

    asyncio.run(check())


@pytest.mark.parametrize("offset, message", [
    (-1, "Invalid out output offset"),
    (False, "Invalid out output offset"),
    (1, "Offset is beyond the spool of a calculation that never started"),
])
def test_launch_failure_receipt_does_not_mask_rejected_follow_offset(tmp_path, monkeypatch, offset, message, worker_socket_path):
    handle, _, _ = _process_handle(tmp_path)
    handle["socket_path"] = worker_socket_path
    remote_id = encode_handle("kkrunner", handle)
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path))
    remote_mailbox.publish_state(handle["receipt_id"], messages.status_reply(
        RunState.FAILED, 127, failure_phase=FailurePhase.LAUNCH,
    ))
    observation = follow_backend(process_operations.SupervisedBackend,
                                 remote_id, io.BytesIO(), io.BytesIO(), stdout_offset=offset)
    if type(offset) is int and offset > 0:
        assert asyncio.run(observation)["output_error"] == message
    else:
        with pytest.raises(ValueError, match=message):
            asyncio.run(observation)


def test_standalone_supervisor_submit_rejects_attached_without_observer(tmp_path):
    import sys
    from kkrunner.backends.contracts import SubmissionNotStarted

    with pytest.raises(SubmissionNotStarted, match="requires an initial observer"):
        process_operations.SupervisedBackend.submit({
            "argv": [sys.executable, "-c", "raise AssertionError('must not launch')"],
            "directory": str(tmp_path),
            "detached": False,
        })


@pytest.mark.parametrize("receipt", ["old-handle", "kkrunner:invalid", "psij:payload"])
def test_supervised_recovery_rejects_invalid_handle_without_consuming_ticket(tmp_path, monkeypatch, receipt):
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path))
    remote_mailbox.publish_submission("run-key", receipt)
    with pytest.raises(ValueError, match="Invalid remote execution id"):
        process_operations.SupervisedBackend.recover("run-key", {})
    assert remote_mailbox.recover_submission("run-key") == {"remote_id": receipt}
