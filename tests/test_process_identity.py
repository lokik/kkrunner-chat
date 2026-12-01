"""Identity must survive client restarts without trusting a recycled PID."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import psutil
import pytest

from kkrunner.support import process_identity as identity_module
from kkrunner.support.process_identity import ProcessIdentity
from kkrunner.support.procfs import read_proc_stat


def fake_process(monkeypatch, *, created=1_700_001_234.56, status=psutil.STATUS_RUNNING, running=True):
    monkeypatch.setattr(identity_module, "sys", SimpleNamespace(platform="darwin"))
    instances = []

    class Process:
        def __init__(self, pid):
            self.pid = pid
            instances.append(self)

        def create_time(self):
            return created() if callable(created) else created

        def status(self):
            return status() if callable(status) else status

        def is_running(self):
            return running() if callable(running) else running

    monkeypatch.setattr(psutil, "Process", Process)
    return instances


def test_epoch_recycled_pid_is_rejected(monkeypatch):
    created = SimpleNamespace(value=1_700_001_234.56)
    fake_process(monkeypatch, created=lambda: created.value)
    identity = ProcessIdentity.read(42)
    assert identity.time_basis == "epoch"
    created.value += 0.001
    assert identity.is_running() is False


def test_pid_reuse_during_read_is_rejected(monkeypatch):
    fake_process(monkeypatch, running=False)
    assert ProcessIdentity.read(42) is None


@pytest.mark.parametrize("error", [psutil.NoSuchProcess(42), psutil.AccessDenied(42), psutil.ZombieProcess(42)])
@pytest.mark.parametrize("operation", ["Process", "create_time", "status", "is_running"])
def test_failed_read_never_confirms_identity(monkeypatch, error, operation):
    fake_process(monkeypatch)

    def fail(*args):
        raise error

    if operation == "Process":
        monkeypatch.setattr(psutil, operation, fail)
    else:
        monkeypatch.setattr(psutil.Process, operation, fail)
    identity = ProcessIdentity(42, 1_700_001_234.56, "epoch")
    if isinstance(error, psutil.NoSuchProcess):
        assert identity.is_running() is False
    else:
        assert identity.is_running() is None


@pytest.mark.parametrize("status", [psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD])
def test_dead_process_is_not_running(monkeypatch, status):
    fake_process(monkeypatch, status=status)
    assert ProcessIdentity.read(42) is None


def test_other_platforms_use_epoch_and_never_read_boot_time(monkeypatch):
    monkeypatch.setattr(psutil, "boot_time", lambda: pytest.fail("Only Linux normalizes against boot time"))
    fake_process(monkeypatch, created=1_700_000_123.456)
    assert ProcessIdentity.read(42) == ProcessIdentity(42, 1_700_000_123.456, "epoch")


def test_tolerance_only_covers_float_roundoff(monkeypatch):
    created = 1_700_000_123.456
    fake_process(monkeypatch, created=created)
    assert ProcessIdentity(42, created + 0.0000005, "epoch").is_running()
    assert ProcessIdentity(42, created + 0.00001, "epoch").is_running() is False
    assert ProcessIdentity(42, 123456, "linux-ticks", "12345678-1234-4234-8234-123456789abc").is_running() is None


@pytest.mark.parametrize("pid", [True, 0, -1, "42", None])
def test_invalid_pid_is_not_probed(monkeypatch, pid):
    monkeypatch.setattr(psutil, "Process", lambda pid: pytest.fail("Invalid PID must not reach psutil"))
    assert ProcessIdentity.read(pid) is None


@pytest.mark.parametrize(
    "value",
    [
        None,
        {},
        {"pid": 42, "start_time": 1.0},
        {"pid": 42, "start_time": 1.0, "time_basis": "epoch", "unknown": 1},
        {"pid": True, "start_time": 1.0, "time_basis": "epoch"},
        {"pid": 42, "start_time": True, "time_basis": "epoch"},
        {"pid": 42, "start_time": float("nan"), "time_basis": "epoch"},
        {"pid": 42, "start_time": float("inf"), "time_basis": "epoch"},
        {"pid": 42, "start_time": -1.0, "time_basis": "epoch"},
        {"pid": 42, "start_time": 1.0, "time_basis": "ticks"},
        {"pid": 42, "start_time": 1, "time_basis": "linux-boot", "boot_id": "12345678-1234-4234-8234-123456789abc"},
        {"pid": 42, "start_time": 1.0, "time_basis": "linux-ticks", "boot_id": "12345678-1234-4234-8234-123456789abc"},
        {"pid": 42, "start_time": 1, "time_basis": "linux-ticks"},
        {"pid": 42, "start_time": 1, "time_basis": "linux-ticks", "boot_id": "invalid"},
        {"pid": 42, "start_time": 1, "time_basis": "epoch", "boot_id": "12345678-1234-4234-8234-123456789abc"},
    ],
)
def test_malformed_persisted_identity_is_rejected(value):
    with pytest.raises(ValueError, match="Invalid process identity"):
        ProcessIdentity.from_dict(value)


def test_identity_roundtrips_in_a_new_interpreter():
    identity = ProcessIdentity.read(os.getpid())
    assert identity is not None
    payload = identity.to_dict()
    assert payload == {"pid": identity.pid, "start_time": identity.start_time,
                       "time_basis": identity.time_basis, "boot_id": identity.boot_id}
    payload["pid"] = 0
    assert identity.pid == os.getpid()
    code = """
import json, sys
from kkrunner.support.process_identity import ProcessIdentity
identity = ProcessIdentity.from_dict(json.loads(sys.argv[1]))
assert identity.is_running(), identity
"""
    subprocess.run([sys.executable, "-c", code, json.dumps(identity.to_dict())], check=True, timeout=10)


@pytest.fixture
def synthetic_linux_proc(tmp_path, monkeypatch):
    monkeypatch.setattr(identity_module, "sys", SimpleNamespace(platform="linux"))
    boot_id = "12345678-1234-4234-8234-123456789abc"
    process_dir = tmp_path / "42"
    process_dir.mkdir()
    monkeypatch.setattr(identity_module, "read_proc_stat",
                        lambda path: read_proc_stat(tmp_path / path.removeprefix("/proc/")))
    monkeypatch.setattr(identity_module, "read_boot_id", lambda: boot_id)
    monkeypatch.setattr(psutil, "Process", lambda *args: pytest.fail("Linux must use procfs"))
    monkeypatch.setattr(psutil, "boot_time", lambda: pytest.fail("Linux must not read wall clock"))

    def write(*, ticks=123456, state="S"):
        fields = ["0"] * 50
        fields[0], fields[19] = state, str(ticks)
        (process_dir / "stat").write_bytes(b"42 (synthetic\xff) " + (" ".join(fields) + "\n").encode("ascii"))

    write()
    return write, boot_id


def test_linux_identity_uses_exact_kernel_ticks(synthetic_linux_proc):
    write, boot_id = synthetic_linux_proc
    original = ProcessIdentity.read(42)
    assert original == ProcessIdentity(42, 123456, "linux-ticks", boot_id)
    assert original.is_running()
    write(ticks=123457)
    assert original.is_running() is False


def test_linux_ticks_do_not_lose_integer_precision(synthetic_linux_proc):
    write, _ = synthetic_linux_proc
    write(ticks=2**53)
    original = ProcessIdentity.read(42)
    assert ProcessIdentity.from_dict(json.loads(json.dumps(original.to_dict()))) == original
    write(ticks=2**53 + 1)
    assert original.is_running() is False


@pytest.mark.parametrize("state", ["Z", "X", "x"])
def test_linux_dead_process_is_not_running(synthetic_linux_proc, state):
    write, _ = synthetic_linux_proc
    write(state=state)
    assert ProcessIdentity.read(42) is None


@pytest.mark.parametrize("error", [OSError, ValueError, IndexError])
@pytest.mark.parametrize("operation", ["read_boot_id", "read_proc_stat"])
def test_linux_failed_read_never_confirms_identity(synthetic_linux_proc, monkeypatch, operation, error):
    original = ProcessIdentity.read(42)

    def fail(*args):
        raise error("unavailable")

    monkeypatch.setattr(identity_module, operation, fail)
    with pytest.raises(error):
        ProcessIdentity.read(42)
    assert original.is_running() is None


@pytest.mark.parametrize("exists", [True, False])
def test_missing_proc_stat_only_confirms_exit_if_pid_is_absent(synthetic_linux_proc, monkeypatch, exists):
    original = ProcessIdentity.read(42)

    def missing(*args):
        raise FileNotFoundError("stat")

    def probe(pid, sig):
        assert (pid, sig) == (42, 0)
        if not exists:
            raise ProcessLookupError(pid)

    monkeypatch.setattr(identity_module, "read_proc_stat", missing)
    monkeypatch.setattr(os, "kill", probe)
    assert original.is_running() is (None if exists else False)

    if exists:
        def denied(pid, sig):
            raise PermissionError(pid)

        monkeypatch.setattr(os, "kill", denied)
        assert original.is_running() is None


def test_missing_boot_id_is_not_confirmed_exit(synthetic_linux_proc, monkeypatch):
    original = ProcessIdentity.read(42)

    def missing():
        raise FileNotFoundError("boot_id")

    monkeypatch.setattr(identity_module, "read_boot_id", missing)
    assert original.is_running() is None


def test_linux_boot_mismatch_rejects_recycled_identity(synthetic_linux_proc, monkeypatch):
    original = ProcessIdentity.read(42)
    monkeypatch.setattr(identity_module, "read_boot_id",
                        lambda: "87654321-1234-4234-8234-123456789abc")
    assert original.is_running() is False


def test_kernel_identity_agrees_with_direct_start_ticks():
    if not sys.platform.startswith("linux"):
        pytest.skip("Linux kernel identity")
    identity = ProcessIdentity.read(os.getpid())
    fields = read_proc_stat(f"/proc/{os.getpid()}/stat")
    assert type(identity.start_time) is int
    assert identity.start_time == int(fields[19])


def test_saved_process_identity_does_not_load_process_inspection():
    code = """
import os
import sys
from kkrunner.remote.handles import decode_handle, encode_handle

scheduler = {"executor_name": "slurm", "native_id": "42"}
assert decode_handle(encode_handle("psij", scheduler), "psij") == scheduler
assert "kkrunner.support.process_identity" not in sys.modules

from kkrunner.support.process_identity import ProcessIdentity
identity = ProcessIdentity(42, 123.0, "epoch")
handle = {"receipt_id": "a" * 32,
          "socket_path": "/tmp/socket", "identity": identity.to_dict()}
from kkrunner.backends.implementations.supervised.backend import decode_supervised_handle
assert decode_supervised_handle(encode_handle("kkrunner", handle)) == dict(handle, identity=identity)
assert ProcessIdentity.read(0) is None
assert "psutil" not in sys.modules

assert ProcessIdentity.read(os.getpid()) is not None
assert ("psutil" in sys.modules) == (not sys.platform.startswith("linux"))
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=10)
