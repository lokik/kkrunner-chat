"""Cancellation of direct jobs using identity persisted across client restarts."""
from kkrunner.runs.records import RunRecord
import os
import signal
import subprocess
import sys
import time

import pytest

from kkrunner.backends.implementations.direct.process import direct_identity

from ._helpers import save_snapshot

from kkrunner.backends.implementations.direct.backend import DirectBackend
from kkrunner.targets import LocalTarget
from kkrunner import RunManager, RunState, RunStore
from kkrunner.backends.config import BackendConfig
from kkrunner.targets.contracts import Operation
from .transfer_helpers import LoopbackSshTransport


pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="Direct process identity uses Linux procfs"
)


@pytest.mark.parametrize("remote, leader_already_exited", [(False, False), (True, True)])
def test_cancellation_terminates_descendant_ignoring_term(tmp_path, remote, leader_already_exited):
    """A dead leader must neither confirm cancellation nor prevent escalation."""
    descendant = (
        "import os,signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print(os.getpid(), flush=True); time.sleep(60)"
    )
    leader = subprocess.Popen(
        [sys.executable, "-c",
         ("import subprocess,sys,time; "
         "child=subprocess.Popen([sys.executable, '-c', sys.argv[1]], stdout=subprocess.PIPE); "
         "print(child.stdout.readline().decode().strip(), flush=True); time.sleep(60)"), descendant],
        start_new_session=True, stdout=subprocess.PIPE, text=True,
    )
    try:
        descendant_pid = int(leader.stdout.readline())
        identity = direct_identity(leader.pid)
        if leader_already_exited:
            leader.terminate()
            leader.wait(timeout=5)
        assert DirectBackend.status([identity])[0]["state"] == "running"
        if remote:
            outcome = LoopbackSshTransport(isolated=True).call(
                Operation.for_backend(DirectBackend, "cancel"), identity, timeout=0.05, rpc_timeout=5,
            )
        else:
            outcome = DirectBackend.cancel(identity, timeout=0.05)
        assert outcome["state"] in ("cancelled", "running")
        deadline = time.monotonic() + 5
        while DirectBackend.status([identity])[0]["state"] == "running" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert DirectBackend.status([identity])[0]["state"] == "finished"
        try:
            from kkrunner.support.procfs import read_proc_stat

            alive, _, _, _ = read_proc_stat(f"/proc/{descendant_pid}/stat")
        except FileNotFoundError:
            pass
        else:
            assert not alive
    finally:
        try:
            os.killpg(leader.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        leader.wait(timeout=5)
        leader.stdout.close()


def test_direct_cancel_does_not_signal_reused_pid(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock
    from kkrunner.backends.implementations.direct import backend, process

    boot = "00000000-0000-0000-0000-000000000000"
    identity = f"direct:linux:42:100:{boot}"
    read_boot = Mock(return_value=boot)
    monkeypatch.setattr(process, "read_boot_id", read_boot)
    monkeypatch.setattr(backend, "read_boot_id", read_boot)
    oversized, reserved = (f"direct:linux:{pid}:100:{boot}" for pid in (2**100, 1))
    other_boot = identity.replace(boot, "10000000-0000-0000-0000-000000000000")
    assert [reply["state"] for reply in DirectBackend.status([oversized, reserved, other_boot])] == [
        "unknown", "unknown", "finished",
    ]
    read_boot.assert_called_once_with()
    read_boot.reset_mock()
    read_boot.side_effect = [OSError("boot unavailable"), boot]
    monkeypatch.setattr(process, "read_process_stat", lambda pid: (True, pid, pid, 100))
    second = identity.replace(":42:", ":43:")
    assert [reply["state"] for reply in DirectBackend.status([reserved, identity, other_boot, identity, second])] == [
        "unknown", "unknown", "finished", "running", "running",
    ]
    assert read_boot.call_count == 2  # Neither failures nor previous batches are cached.
    read_boot.side_effect = None
    with pytest.raises(ValueError):
        DirectBackend.cancel(reserved)
    signals = Mock()
    monkeypatch.setattr(os, "killpg", signals)
    # Reject a reused leader both directly and after finding a group member.
    for reference, leaders, members, expected in (
        (identity.replace(":100:", ":99:"), [(True, 42, 42, 100)], (), "finished"),
        (other_boot, [], (), "finished"),
        (identity, [None], (42, 43), "finished"),
        (identity, [None, (True, 42, 42, 200)], (43, 42), "finished"),
        (identity, [FileNotFoundError("unavailable procfs")], (), "unknown"),
    ):
        monkeypatch.setattr(process, "read_process_stat", Mock(side_effect=leaders))
        # A member found first must not authorize signalling a recycled group.
        monkeypatch.setattr(process, "read_proc_stat", lambda path: (True, 42, 42, 200))
        monkeypatch.setattr(os, "scandir", lambda path: nullcontext(
            [SimpleNamespace(name=str(pid), path=f"/proc/{pid}") for pid in members]))
        assert DirectBackend.cancel(reference)["state"] == expected
    assert all(call.args[1] == 0 for call in signals.call_args_list)

    signals.side_effect = ProcessLookupError
    monkeypatch.setattr(os, "scandir", lambda path: pytest.fail("Absent group must not be scanned"))
    monkeypatch.setattr(process, "read_process_stat", lambda pid: None)
    assert DirectBackend.cancel(identity)["state"] == "finished"

    # The shared observer checks boot only once across repeated group reads.
    process.read_boot_id.reset_mock()
    monkeypatch.setattr(process, "read_process_stat", Mock(side_effect=[
        (True, 42, 42, 100), (True, 42, 42, 100), (True, 42, 42, 200)]))
    assert [state for state, _ in process.observe_process(identity, read_boot)] == ["running", "running", "finished"]
    process.read_boot_id.assert_called_once_with()


def test_restart_manager_cancels_saved_direct_job(tmp_path):
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True,
    )
    try:
        manager = RunManager(RunStore(tmp_path / "runs"))
        record = manager.store.save(RunRecord.new(store=manager.store,
            directory=tmp_path,
            target=LocalTarget(),
            backend=BackendConfig("direct"),
        ))
        record = save_snapshot(
            record,
            state=RunState.RUNNING,
            execution=record.execution.submitted(direct_identity(child.pid)),
        )
        restarted = RunManager(RunStore(tmp_path / "runs"))
        identity = record.execution.backend_id
        assert DirectBackend.status([identity])[0]["state"] == "running"
        outcome = restarted.cancel(record.id)
        assert outcome.state in (RunState.RUNNING, RunState.CANCELLED)
        child.wait(timeout=4)
        assert child.returncode in (-signal.SIGTERM, -signal.SIGKILL)
        assert DirectBackend.cancel(identity)["state"] == "finished"
        assert restarted.store.get(record.id).execution.backend_id == identity
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()

