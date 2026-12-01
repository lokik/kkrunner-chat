"""Direct execution can recover liveness without claiming an exit code."""

from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from tests._helpers import named_outputs, ordinary_outputs
from tests._helpers import execution_configuration
from kkrunner.client.backend_execution import status_executions

import subprocess
import sys

import pytest

from ._helpers import save_snapshot

from kkrunner.execution import ExecutionStatus
from kkrunner import RunFileState
from kkrunner import ExecutionOutcome, RunState, RunStore
from kkrunner.backends import DirectBackend
from kkrunner.backends.config import BackendConfig
from kkrunner.targets import SshTarget
from kkrunner.files import FileEntry, FileManifest, FileMapping, OutputFiles
from kkrunner.runs import ExecutionMetadata, WorkingDirectory
from kkrunner.runs.manager import RunManager
from kkrunner.runs.base import FailurePhase

@pytest.fixture
def ssh_loopback(monkeypatch):
    original = SshTarget._command

    def command(self, argv, cwd=None):
        if self.host == "loopback":
            assert cwd is None
            return tuple(argv)
        return original(self, argv, cwd=cwd)

    monkeypatch.setattr(SshTarget, "_command", command)
    return SshTarget("loopback", python_command=(sys.executable,))


def _linux_ref(pid):
    with open(f"/proc/{pid}/stat", encoding="ascii") as stream:
        fields = stream.read().rsplit(")", 1)[1].split()
    with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as stream:
        boot = stream.read().strip()
    return f"direct:{pid}:{fields[19]}:{boot}"


@pytest.fixture
def process():
    child = subprocess.Popen(
        (sys.executable, "-c", "import time; time.sleep(30)"),
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        yield child
    finally:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=5)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux procfs identity")
def test_direct_status_is_independent_of_live_session(process):
    ref = _linux_ref(process.pid)
    running = DirectBackend.status([ref])[0]
    assert running["state"] == "running"
    assert running["return_code"] is None
    process.terminate()
    process.wait(timeout=5)
    finished = DirectBackend.status([ref])[0]
    assert finished["state"] == "finished"
    assert finished["return_code"] is None
    assert "exit code unavailable" in finished["error"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux procfs identity")
def test_recycled_pid_does_not_make_old_direct_job_run_again(process):
    ref = _linux_ref(process.pid)
    kind, pid, tick, boot = ref.split(":")
    recycled = f"{kind}:{pid}:{int(tick) + 1}:{boot}"
    assert DirectBackend.status([recycled])[0]["state"] == "finished"
    assert DirectBackend.status(["old-session-uuid"])[0]["state"] == "unknown"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux procfs identity")
def test_ssh_status_uses_portable_operation_and_no_supervisor(process, tmp_path, ssh_loopback):
    ref = _linux_ref(process.pid)
    endpoint = execution_configuration(DirectBackend, target=ssh_loopback)
    execution = ExecutionMetadata(
        endpoint.target, WorkingDirectory(str(tmp_path), str(tmp_path)),
        ref, backend=BackendConfig("direct"),
    )
    assert status_executions(execution)[0].state == RunState.RUNNING
    process.terminate()
    process.wait(timeout=5)
    result = status_executions(execution)[0]
    assert result.state == RunState.FINISHED
    assert result.return_code is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux procfs identity")
def test_refresh_and_reservation_release_ended_unknown_code_job(process, tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    stdout = tmp_path / "missing.out"
    manifest = FileManifest(outputs=OutputFiles((FileEntry(local_path=str(stdout)),), stdout_index=0))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, backend=BackendConfig("direct"),
        files=manifest, processing_required=True,
    ))
    record = save_snapshot(
        record, state=RunState.RUNNING,
        execution=record.execution.submitted(_linux_ref(process.pid)),
    )
    assert manager.refresh((record,))[0].state == RunState.RUNNING
    process.terminate()
    process.wait(timeout=5)

    competing = RunRecord.new(store=manager.store,
        directory=tmp_path, backend=BackendConfig("direct"), files=manifest,
    )
    from kkrunner.runs import DuplicateSubmissionError
    with pytest.raises(DuplicateSubmissionError):
        reserve_submitting(manager, competing)
    assert manager.store.get(record.id).state == RunState.RUNNING
    manager.refresh((record,))
    reserved = reserve_submitting(manager, competing)
    assert reserved.state == RunState.SUBMITTING
    completed = manager.store.get(record.id)
    assert completed.state == RunState.FINISHED
    assert completed.return_code is None
    assert completed.files.outputs.stdout.availability_state == "skipped"
    assert completed.file_state == RunFileState.READY
    manager.retry_postprocessing(completed, lambda outcome: None)
    assert manager.store.get(completed.id).file_state == RunFileState.POSTPROCESSED


def test_uncertain_exit_can_be_refined_by_authoritative_outcome(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    record = save_snapshot(record, state=RunState.RUNNING)
    unknown = manager.collect_files(record.update_native(ExecutionStatus(RunState.FINISHED, return_code=None)))
    assert unknown.state == RunState.FINISHED
    confirmed = unknown.update_native(
        ExecutionStatus(RunState.FAILED, return_code=7, failure_phase=FailurePhase.EXECUTION, message="Exited with code 7"),
    )
    assert confirmed.files == unknown.files
    assert confirmed.file_state == unknown.file_state
    assert confirmed.state == RunState.FAILED
    assert confirmed.return_code == 7


def test_unverified_completion_does_not_claim_postprocessing(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True))
    record = save_snapshot(record, state=RunState.RUNNING)
    from kkrunner.execution import ExecutionStatus
    pending = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=None))
    assert pending.state == RunState.FINISHED
    assert pending.file_state == RunFileState.DISCOVERING
    assert pending.return_code is None
    finished = manager.collect_files(pending.update_native(ExecutionStatus(RunState.FINISHED)))
    assert finished.state == RunState.FINISHED
    assert finished.return_code is None


@pytest.mark.parametrize("code,expected", ((0, RunState.FINISHED), (7, RunState.FAILED)))
def test_liveness_observation_preserves_known_exit_outcome(tmp_path, code, expected):
    from kkrunner.execution import ExecutionStatus

    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True))
    record = save_snapshot(record, state=expected, file_state=RunFileState.DISCOVERING, return_code=code)
    observed = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=None))
    assert observed.return_code == code
    assert observed.state == expected


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux procfs identity")
def test_ssh_refresh_collects_available_outputs_without_exit_code(process, tmp_path, ssh_loopback):
    local = tmp_path / "local"
    remote = tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    (remote / "out.log").write_text("remote output\\n")
    (remote / "result.dat").write_text("partial result")
    endpoint = execution_configuration(DirectBackend, target=ssh_loopback)
    manager = RunManager(RunStore(tmp_path / "runs"))
    manifest = FileManifest(
        outputs=named_outputs((
            FileEntry(local_path=str(local / "result.dat"), remote_path=str(remote / "result.dat")),
            FileEntry(local_path=str(local / "optional.dat"), remote_path=str(remote / "optional.dat")),
        ), stdout=FileEntry(
            local_path=str(local / "out.log"), remote_path=str(remote / "out.log"),
        )),
        mapping=FileMapping(local_root=str(local), remote_root=str(remote)),
    )
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=str(remote), target=endpoint.target,
        backend=endpoint.backend, files=manifest, processing_required=True,
    ))
    record = save_snapshot(
        record, state=RunState.RUNNING,
        execution=record.execution.submitted(_linux_ref(process.pid)),
    )
    process.terminate()
    process.wait(timeout=5)
    pending = manager.refresh((record,))[0]
    assert pending.state == RunState.FINISHED
    assert pending.file_state == RunFileState.DISCOVERING
    assert not (local / "out.log").exists()
    assert not (local / "result.dat").exists()
    finished = manager.refresh((pending,), retrieve_ended=True)[0]
    assert finished.state == RunState.FINISHED
    assert finished.return_code is None
    assert (local / "out.log").read_text() == "remote output\\n"
    assert (local / "result.dat").read_text() == "partial result"
    assert ordinary_outputs(finished.files.outputs)[1].availability_state == "skipped"


@pytest.mark.parametrize("backend", ("direct", "kkrunner", "psij"))
def test_unreachable_status_does_not_claim_completion(tmp_path, monkeypatch, backend):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, backend=BackendConfig(backend),
    ))
    record = save_snapshot(
        record, state=RunState.RUNNING,
        execution=record.execution.submitted("direct:123:4:fake-boot"),
    )
    from kkrunner.targets import LocalTarget

    def unreachable(self, operation, *args):
        assert operation.method == "status"
        raise OSError("Host unreachable")
    monkeypatch.setattr(LocalTarget, "call", unreachable)
    refreshed = manager.refresh((record,))[0]
    assert refreshed.state == RunState.UNKNOWN
    assert "Host unreachable" in refreshed.message


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux procfs identity")
def test_live_observer_keeps_reservation_during_postprocess(process, tmp_path):
    from kkrunner.runs import DuplicateSubmissionError

    manager = RunManager(RunStore(tmp_path / "runs"))
    manifest = FileManifest(outputs=OutputFiles((FileEntry(local_path=str(tmp_path / "output.txt")),), stdout_index=0))
    original = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, backend=BackendConfig("direct"), files=manifest))
    original = save_snapshot(
        original, state=RunState.RUNNING,
        execution=original.execution.submitted(_linux_ref(process.pid)),
    )
    replacement = RunRecord.new(store=manager.store, directory=tmp_path, backend=BackendConfig("direct"), files=manifest)
    with manager.store.observation_lock(original):
        process.terminate()
        process.wait(timeout=5)
        pending = manager.refresh((original,))[0]
        assert pending.state == RunState.FINISHED
        assert pending.is_active
        assert pending.return_code is None
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(manager, replacement)
    with pytest.raises(DuplicateSubmissionError):
        reserve_submitting(manager, replacement)
    manager.refresh((pending,))
    assert reserve_submitting(manager, replacement).state == RunState.SUBMITTING
    assert manager.store.get(original.id).state == RunState.FINISHED


def test_update_only_persists_supplied_status(tmp_path, monkeypatch):
    from kkrunner.execution import ExecutionStatus

    manager = RunManager(RunStore(tmp_path / "runs"))
    local = tmp_path / "local"
    remote = tmp_path / "remote"
    manifest = FileManifest(outputs=OutputFiles((FileEntry(
        local_path=str(local / "stdout"), remote_path=str(remote / "stdout"),
    ),), stdout_index=0))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=str(remote),
        target=SshTarget("example"), backend=BackendConfig("direct"),
        files=manifest,
    ))
    record = save_snapshot(
        record, state=RunState.RUNNING,
        execution=record.execution.submitted("direct:123:4:fake-boot"),
    )

    def unexpected(*args, **kwargs):
        pytest.fail("Updating status must not use a client or inspect result files")

    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", unexpected)
    monkeypatch.setattr("kkrunner.client.file_session.discover_results", unexpected)
    monkeypatch.setattr("kkrunner.client.file_session.collect_results", unexpected)
    monkeypatch.setattr(SshTarget, "call", unexpected)
    updated = record.update_native(ExecutionStatus(RunState.FINISHED))
    assert updated.state == RunState.FINISHED
    assert updated.file_state == RunFileState.DISCOVERING
    assert updated.files == record.files
    assert manager.store.get(record.id) == updated
    assert not local.exists()


@pytest.mark.parametrize("reference", [None, ""])
def test_direct_status_requires_nonempty_native_identity(reference):
    with pytest.raises(ValueError, match="Status requires a list of nonempty native identities"):
        DirectBackend.status([reference])


@pytest.mark.parametrize("reference, message", [
    ("direct", "A verifiable direct process identity is unavailable"),
    ("direct:42:1", "A verifiable direct process identity is unavailable"),
    ("direct:42:1:invalid:extra", "A verifiable direct process identity is unavailable"),
    ("direct:42:1:invalid", "Invalid direct process identity"),
    ("direct:0:1:00000000-0000-0000-0000-000000000000", "Invalid direct process identity"),
    ("ps:0:time:0", "Invalid direct process identity"),
    ("unknown:42:1:boot", "A verifiable direct process identity is unavailable"),
])
def test_direct_status_preserves_unverifiable_identity_diagnostics(reference, message):
    assert DirectBackend.status([reference])[0] == {
        "state": "unknown", "return_code": None,
        "failure_phase": None, "error": message,
    }
