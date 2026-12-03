import os
from pathlib import Path
import base64
import json
import socket
import sys
from types import SimpleNamespace

from tests._helpers import submission_pair

import pytest

from tests._helpers import follow_backend
from kkrunner.remote.handles import encode_handle
from kkrunner.backends.implementations.supervised import mailbox as remote_mailbox
from kkrunner.backends.implementations.supervised import backend as process_operations
from kkrunner.backends.implementations.supervised import streams as supervisor
from kkrunner.backends.implementations.supervised import worker as remote_process_worker
from kkrunner.backends.implementations.psij import backend as scheduler_operations
from kkrunner.backends.contracts import SubmissionNotStarted
import asyncio


@pytest.mark.parametrize("kind, invalid", [
    *(("kkrunner", value) for value in ("other", "!", "%%%invalid", "untyped")),
    ("psij", "other"), ("psij", "!"),
    ("kkrunner", {"identity": {"pid": True, "start_time": 10, "time_basis": "epoch"}}),
    ("kkrunner", {"receipt_id": "../bad"}),
    ("kkrunner", {"identity": {"pid": 42, "start_time": 123.0, "time_basis": "linux-boot"}}),
    ("kkrunner", {"identity": None, "pid": 42, "start_time": "123456"}),
    ("psij", {"executor_name": ""}), ("psij", {"native_id": None}),
    *(("kkrunner", base64.urlsafe_b64encode(value).decode()) for value in (b"not JSON", b"\xff", b"[]")),
])
def test_backend_rejects_invalid_handle_before_native_io(tmp_path, kind, invalid):
    valid = {
        "kkrunner": {"identity": {"pid": 123, "start_time": 456, "time_basis": "epoch"},
                     "receipt_id": "a" * 32, "socket_path": str(tmp_path / "socket")},
        "psij": {"executor_name": "slurm", "url": None, "native_id": "42"},
    }
    backend = process_operations.SupervisedBackend if kind == "kkrunner" else scheduler_operations.PsijBackend
    if isinstance(invalid, dict):
        wrong_id = encode_handle(kind, valid[kind] | invalid)
    elif invalid == "other":
        other = "psij" if kind == "kkrunner" else "kkrunner"
        wrong_id = encode_handle(other, valid[other])
    else:
        wrong_id = invalid if invalid == "untyped" else kind + ":" + invalid
    with pytest.raises(ValueError, match="Invalid remote execution id"):
        backend.status([wrong_id])
    # All operations use the same decoder. Check the wiring with a handle of
    # another backend and a malformed handle with the correct backend prefix.
    if invalid == "other" or isinstance(invalid, dict) and (
            "receipt_id" in invalid or "native_id" in invalid):
        for operation in (lambda: backend.cancel(wrong_id),
                          lambda: asyncio.run(follow_backend(backend, wrong_id, None, None)),
                          *((lambda: backend.acknowledge(wrong_id),) if kind == "kkrunner" else ())):
            with pytest.raises(ValueError, match="Invalid remote execution id"):
                operation()


@pytest.mark.parametrize("startup, launch_failure, close_error, diagnostic", [
    *((failure, False, None, None) for failure in ("identity", "directory", "open", "stream_start", "chmod", "startup_cleanup")),
    *((None, launch, close, None) for launch, close in (
        (False, OSError), ("missing", OSError), (False, RuntimeError),
        (False, None), ("missing", None), ("unexpected", None))),
    *((None, False, None, failure) for failure in ("sync", "publish_and_native_receipt", "publish_and_sync",
         "terminal_receipt", "progress_oserror", "native_runtimeerror")),
])
def test_supervisor_launch_releases_resources_and_preserves_receipt(
    tmp_path, monkeypatch, supervisor_spec, startup, launch_failure, close_error, diagnostic,
):
    from builtins import open as builtin_open
    from unittest.mock import Mock, AsyncMock

    rd, wr = submission_pair()
    spec = supervisor_spec(wr, receipt_id=remote_mailbox.receipt_id_for_submission("launch"))
    out, err = (Path(spec["channels"][kind]) for kind in ("out", "err"))
    opened, paths, children = [], [], []
    original_open, original_start = supervisor.open_new_output, supervisor.SupervisorStreams.start

    def track_open(*args, **kwargs):
        spool = original_open(*args, **kwargs)
        opened.append(spool)
        return spool

    async def track_start(self, path):
        paths.append(Path(path))
        await original_start(self, path)

    monkeypatch.setattr(supervisor, "open_new_output", track_open)
    monkeypatch.setattr(supervisor.SupervisorStreams, "start", track_start)
    if startup:
        monkeypatch.setenv(remote_process_worker._SPEC_ENV, json.dumps(spec))
        monkeypatch.setattr(remote_process_worker, "start_piped_process", lambda *_a, **_kw: pytest.fail("producer must not start"))
        if startup == "identity":
            monkeypatch.setattr(remote_process_worker.ProcessIdentity, "read", classmethod(lambda cls, pid: None))
            message = "Unable to verify"
        elif startup == "directory":
            monkeypatch.setattr(remote_process_worker.tempfile, "mkdtemp", Mock(side_effect=OSError("cannot allocate socket directory")))
            message = "cannot allocate"
        elif startup == "open":
            err.mkdir()
            message = str(err)
        elif startup == "chmod":
            original_chmod = os.chmod
            def fail_chmod(path, mode):
                if Path(path).name == "socket":
                    raise OSError("socket permissions unavailable")
                return original_chmod(path, mode)
            monkeypatch.setattr(os, "chmod", fail_chmod)
            message = "socket permissions unavailable"
        else:
            monkeypatch.setattr(asyncio, "start_unix_server", AsyncMock(side_effect=OSError("socket bind failed")))
            message = "socket bind failed"
            if startup == "startup_cleanup":
                original_finish = supervisor.SupervisorStreams.finish
                async def fail_cleanup(self, outcome=None):
                    await original_finish(self, outcome)
                    raise OSError("cleanup failed")
                monkeypatch.setattr(supervisor.SupervisorStreams, "finish", fail_cleanup)
    elif diagnostic:
        observed = []
        original_publish, original_finish = remote_process_worker.publish_state, supervisor.SupervisorStreams.finish

        async def record_finish(self, outcome=None):
            observed.append(outcome)
            await original_finish(self, outcome)

        def publish_state(receipt_id, facts, remote_id):
            if (diagnostic == "progress_oserror" and facts["state"] == "running"
                    or facts.get("output_pending") and diagnostic in ("publish_and_native_receipt", "progress_oserror", "native_runtimeerror")):
                error = RuntimeError if diagnostic == "native_runtimeerror" else OSError
                raise error("cannot publish native state")
            if diagnostic == "terminal_receipt" and facts["state"] in ("finished", "failed", "cancelled") and not facts.get("output_pending"):
                raise OSError("mailbox fsync failed")
            original_publish(receipt_id, facts, remote_id)

        monkeypatch.setattr(remote_process_worker, "publish_state", publish_state)
        monkeypatch.setattr(supervisor.SupervisorStreams, "finish", record_finish)
        if diagnostic in ("sync", "publish_and_sync"):
            monkeypatch.setattr(supervisor.SupervisorStreams, "sync", Mock(side_effect=OSError("cannot fsync output")))
        if diagnostic.startswith("publish"):
            monkeypatch.setattr(supervisor.SupervisorStreams, "publish", AsyncMock(side_effect=OSError("disk full during output")))
        spec["argv"] = [sys.executable, "-c",
            "raise SystemExit(7)" if diagnostic in ("progress_oserror", "native_runtimeerror") else
            "import time; print('payload', flush=True); time.sleep(20)" if diagnostic.startswith("publish") else
            "print('payload', flush=True)"]
    else:
        source = tmp_path / "input"
        source.write_bytes(b"input")
        out.write_bytes(b"previous")
        spec["channels"]["err"] = None
        spec["stdin"] = str(source)
        spec["argv"] = ([str(tmp_path / "missing-command")] if launch_failure == "missing" else
            [sys.executable, "-c", "import time; time.sleep(30)" if close_error is RuntimeError else
             "from pathlib import Path; import sys, time\n"
             "while not Path('input-closed').exists(): time.sleep(.01)\n"
             "sys.stdout.buffer.write(sys.stdin.buffer.read())" if close_error is None else "pass"])

        class Input:
            def __init__(self):
                self.stream = builtin_open(source, "rb")
                opened.append(self.stream)

            def fileno(self):
                return self.stream.fileno()

            def close(self):
                self.stream.close()
                if close_error is not None:
                    raise close_error("stdin close failed")
                (tmp_path / "input-closed").touch()

        spawn = remote_process_worker.start_piped_process

        async def start(*args, **kwargs):
            if launch_failure == "unexpected":
                raise RuntimeError("failed to prepare child subprocess")
            process, exited = await spawn(*args, **kwargs)
            children.append(process)
            return process, exited

        monkeypatch.setattr(remote_process_worker, "open", lambda *args: Input(), raising=False)
        monkeypatch.setattr(remote_process_worker, "start_piped_process", start)

    with socket.socket(fileno=rd) as response:
        if startup == "startup_cleanup":
            with pytest.raises(OSError, match="cleanup failed"):
                remote_process_worker.main()
        elif startup:
            assert remote_process_worker.main() == 127
        else:
            code = asyncio.run(asyncio.wait_for(remote_process_worker._run(spec), 5))
        reply = process_operations._read_submission(response)
    with pytest.raises(OSError):
        os.fstat(wr)
    assert all(spool.closed for spool in opened)
    assert all(not path.parent.exists() for path in paths)
    if startup:
        assert len(opened) == (0 if startup in ("identity", "directory") else 1 if startup == "open" else 2)
        assert reply["state"] == "failed" and reply["failure_phase"] == "launch"
        assert reply.get("remote_id") is None and message in reply["error"]
        assert process_operations.SupervisedBackend.recover("launch", {}) is None
        return

    saved = remote_mailbox.read_receipt(spec["receipt_id"])
    receipt = saved["status"]
    assert reply["remote_id"] == saved["remote_id"] and len(opened) == 2
    assert not Path(process_operations.decode_supervised_handle(saved["remote_id"])["socket_path"]).exists()
    if diagnostic == "terminal_receipt":
        assert code == 0
        assert observed == [{"state": "unknown", "return_code": None, "failure_phase": None,
                             "error": "Unable to persist terminal receipt: mailbox fsync failed"}]
        assert out.read_bytes() == b"payload\n"
        return
    assert receipt["return_code"] == code
    if diagnostic:
        assert not receipt.get("output_pending")
        if diagnostic == "sync":
            assert receipt["state"] == "finished" and code == 0
            assert receipt["failure_phase"] is receipt["error"] is None
            assert receipt["file_error"] == "Failed to sync process output: cannot fsync output"
            assert out.read_bytes() == b"payload\n"
        else:
            assert receipt["state"] == "failed" and code != 0
            assert receipt["failure_phase"] == "execution" and receipt["error"] == f"Process exited with status {code}"
            if diagnostic.startswith("publish"):
                assert receipt["file_error"] == "Failed to write process output: disk full during output"
            else:
                assert code == 7
                assert receipt.get("file_error") == ("cannot publish native state" if diagnostic == "native_runtimeerror" else None)
        return
    if launch_failure:
        assert receipt["state"] == "failed" and code == 127
        assert receipt["failure_phase"] == "launch"
        assert (str(tmp_path / "missing-command") if launch_failure == "missing" else
                "failed to prepare child subprocess") in receipt["error"]
        assert reply.pop("remote_id") == saved["remote_id"]
        assert reply.pop("output_drained") is False
        assert reply == receipt
        assert out.read_bytes() == b"" and "stdin close failed" not in receipt["error"]
    elif close_error is RuntimeError:
        assert children[0].returncode == code and receipt["state"] == "failed"
        assert receipt["failure_phase"] == "execution" and receipt["error"] == "stdin close failed"
    else:
        assert receipt["state"] == "finished" and code == 0
        assert receipt["failure_phase"] is receipt["error"] is None
    if close_error is OSError:
        assert "stdin close failed" in receipt["file_error"]
    elif close_error is None:
        assert "file_error" not in receipt
        if not launch_failure:
            assert out.read_bytes() == b"input"
    assert not list(tmp_path.glob(".*kkrunner-*"))


@pytest.mark.parametrize("failure_point, key", [
    ("socketpair", "never-launched"), ("popen", "never-launched"), ("json", "never-launched"),
    ("attached", "never-launched"), ("receipt", "never-launched"),
    *(("key", key) for key in ("", 42, "run\x00key")),
    *((kind, "never-launched") for kind in ("launcher", "permission")),
])
def test_remote_submission_failure_does_not_leave_a_worker_or_receipt(tmp_path, monkeypatch, failure_point, key):
    receipt_failure = failure_point == "receipt"
    if receipt_failure and os.name != "posix":
        pytest.skip("Supervisor requires POSIX")
    state = tmp_path / "state"
    if receipt_failure:
        state.write_text("not a directory")
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(state))
    created = []
    real_pair = socket.socketpair

    def pair():
        if failure_point == "socketpair":
            raise OSError("cannot allocate socketpair")
        connections = real_pair()
        created.extend(connection.fileno() for connection in connections)
        return connections

    def fail_popen(*args, **kwargs):
        assert failure_point == "popen"
        assert kwargs["pass_fds"] == (created[1],)
        raise OSError("cannot allocate process")

    def fail_json(*args, **kwargs):
        raise TypeError("invalid worker specification")

    monkeypatch.setattr(process_operations.socket, "socketpair", pair)
    if not receipt_failure:
        monkeypatch.setattr(process_operations.subprocess, "Popen", fail_popen)
    if failure_point == "json":
        monkeypatch.setattr(process_operations, "json", SimpleNamespace(dumps=fail_json))
    output = tmp_path / "existing.out"
    output.touch()
    executable_failure = failure_point in ("launcher", "permission")
    error = {"attached": "requires an initial observer", "key": "Invalid submission key",
             "receipt": str(state)}.get(failure_point)
    request = {
        "argv": (sys.executable, "-c", "from pathlib import Path; Path('must-not-run').touch()"),
        "directory": str(tmp_path), "detached": failure_point != "attached", "submission_key": key,
        "output_declarations": [[str(output), "file"]],
    }
    if executable_failure:
        if os.name != "posix":
            pytest.skip("POSIX supervisor and executable permissions")
        missing, argv = tmp_path / "missing", [sys.executable]
        request.update(argv=argv, mpi_argv=[str(missing)], mpi_uses_stdin=True,
                       mpi={"required": True, "launcher": argv})
        if failure_point == "launcher":
            request.update(mpi_argv=argv, mpi={"required": True, "launcher": [str(missing)]})
        else:
            missing.write_text("not executable")
            missing.chmod(0o644)
        error = "not runnable" if failure_point == "permission" else "Executable not found"
    from kkrunner.backends.contracts import confirm_submission
    with pytest.raises(TypeError if failure_point == "json" else SubmissionNotStarted, match=error) as caught:
        confirm_submission(process_operations.SupervisedBackend.submit(request))
    if executable_failure:
        cause = caught.value.__cause__
        assert isinstance(cause, PermissionError if failure_point == "permission" else FileNotFoundError)
        assert cause.filename == str(missing) and str(tmp_path) in str(caught.value)
    if error is not None and not receipt_failure:
        assert output.exists()
    assert not (tmp_path / "must-not-run").exists()
    if not receipt_failure:
        assert process_operations.SupervisedBackend.recover("never-launched", {}) is None
    assert len(created) == (2 if failure_point in ("popen", "json", "receipt") else 0)
    for fd in created:
        with pytest.raises(OSError):
            os.fstat(fd)
