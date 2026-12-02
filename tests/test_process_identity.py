"""Identity must survive client restarts without trusting a recycled PID."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import psutil
import pytest

from kkrunner.support import process_identity as identity_module, procfs
from kkrunner.support.process_identity import ProcessIdentity
from kkrunner.support.procfs import read_proc_stat


def fake_process(monkeypatch, *, created=1_700_001_234.56, status=psutil.STATUS_RUNNING, running=True):
    monkeypatch.setattr(identity_module, "sys", SimpleNamespace(platform="darwin"))

    class Process:
        def __init__(self, pid):
            self.pid = pid

        def create_time(self):
            return created() if callable(created) else created

        def status(self):
            return status() if callable(status) else status

        def is_running(self):
            return running() if callable(running) else running

    monkeypatch.setattr(psutil, "Process", Process)


def test_epoch_identity_rejects_recycled_and_dead_processes(monkeypatch):
    created = SimpleNamespace(value=1_700_001_234.56)
    monkeypatch.setattr(psutil, "boot_time", lambda: pytest.fail("Only Linux uses boot time"))
    lifecycle = SimpleNamespace(status=psutil.STATUS_RUNNING, running=True)
    fake_process(monkeypatch, created=lambda: created.value,
                 status=lambda: lifecycle.status, running=lambda: lifecycle.running)
    identity = ProcessIdentity.read(42)
    assert identity == ProcessIdentity(42, created.value, "epoch")
    assert ProcessIdentity(42, created.value + .0000005, "epoch").is_running()
    assert ProcessIdentity(42, created.value + .00001, "epoch").is_running() is False
    assert ProcessIdentity(42, 123456, "linux-ticks", "12345678-1234-4234-8234-123456789abc").is_running() is None
    created.value += 0.001
    assert identity.is_running() is False
    assert ProcessIdentity.read(42) != identity
    for lifecycle.status, lifecycle.running in ((psutil.STATUS_RUNNING, False),
            (psutil.STATUS_ZOMBIE, True), (psutil.STATUS_DEAD, True)):
        assert ProcessIdentity.read(42) is None


@pytest.mark.parametrize("error, operation", [
    (psutil.NoSuchProcess(42), "Process"),
    (psutil.AccessDenied(42), "create_time"),
    (psutil.ZombieProcess(42), "status"),
    (psutil.NoSuchProcess(42), "is_running"),
    (psutil.AccessDenied(42), "is_running"),
])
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
    code = """
import sys
from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
from kkrunner.targets import LocalTarget, target_from_dict, require_persistable_target

ssh = "kkrunner.targets.implementations.ssh.target"
assert ssh not in sys.modules
target = LocalTarget()
execution = ExecutionMetadata(target, WorkingDirectory("."))
assert execution.submitted("local-job").target is target
assert target.to_dict() == {"kind": "local"}
assert require_persistable_target(target_from_dict(target.to_dict())) == target
old = target_from_dict({"kind": "old-transport", "host": "old"})
assert require_persistable_target(old) is old
assert ssh not in sys.modules

from kkrunner.support.process_identity import ProcessIdentity
import json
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
    monkeypatch.setattr(procfs, "read_proc_stat",
                        lambda path: read_proc_stat(tmp_path / path.removeprefix("/proc/")))
    monkeypatch.setattr(identity_module, "read_boot_id", lambda: boot_id)
    monkeypatch.setattr(psutil, "Process", lambda *args: pytest.fail("Linux must use procfs"))
    monkeypatch.setattr(psutil, "boot_time", lambda: pytest.fail("Linux must not read wall clock"))

    def write(*, ticks=123456, state="S", name=b"synthetic\xff"):
        fields = ["0"] * 50
        fields[0], fields[2], fields[3], fields[19] = state, "42", "43", str(ticks)
        (process_dir / "stat").write_bytes(b"42 (" + name + b") " + (" ".join(fields) + "\n").encode("ascii"))

    write()
    return write, boot_id


def test_linux_identity_preserves_exact_kernel_ticks_and_rejects_reuse_and_exit(synthetic_linux_proc, monkeypatch):
    write, boot_id = synthetic_linux_proc
    for ticks, name in (
        (123456, b"normal"), (123456, b"name) with (parentheses)"),
        (123456, b"invalid\xff) name"), (2**53, b"a name with spaces"),
        (2**53, "výpočet".encode("utf-8")),
    ):
        write(ticks=ticks, name=name)
        assert procfs.read_proc_stat("/proc/42/stat") == (True, 42, 43, ticks)
        original = ProcessIdentity.read(42)
        assert original == ProcessIdentity(42, ticks, "linux-ticks", boot_id)
        assert original.is_running()
        assert ProcessIdentity.from_dict(json.loads(json.dumps(original.to_dict()))) == original
    write(ticks=ticks + 1)
    assert original.is_running() is False
    for state in ("Z", "X", "x"):
        write(ticks=ticks, state=state)
        assert ProcessIdentity.read(42) is None
    write(ticks=ticks)
    monkeypatch.setattr(identity_module, "read_boot_id", lambda: "87654321-1234-4234-8234-123456789abc")
    assert original.is_running() is False


@pytest.mark.parametrize("operation, error", [
    ("read_boot_id", FileNotFoundError), ("read_boot_id", ValueError),
    ("read_process_stat", OSError), ("read_process_stat", IndexError),
])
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

    monkeypatch.setattr(procfs, "read_proc_stat", missing)
    monkeypatch.setattr(os, "kill", probe)
    assert original.is_running() is (None if exists else False)

    if exists:
        def denied(pid, sig):
            raise PermissionError(pid)

        monkeypatch.setattr(os, "kill", denied)
        assert original.is_running() is None
