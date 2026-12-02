"""Direct execution can recover liveness without claiming an exit code."""

from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from tests._helpers import named_outputs, ordinary_outputs
from tests._helpers import execution_configuration
from kkrunner.client.backend_execution import status_executions

import subprocess
import sys

import pytest

from kkrunner.backends.implementations.direct.process import direct_identity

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


def test_update_only_persists_supplied_status(tmp_path, monkeypatch):
    manager = RunManager(RunStore(tmp_path / "runs"))
    local = tmp_path / "local"
    remote = tmp_path / "remote"
    manifest = FileManifest(outputs=OutputFiles(declarations=(FileEntry(
        local_path=str(local / "stdout"), remote_path=str(remote / "stdout"),
    ),), stdout_index=0))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=str(remote),
        target=SshTarget("example"), backend=BackendConfig("direct"),
        files=manifest,
    ))
    record = save_snapshot(
        record, state=RunState.RUNNING,
        execution=record.execution.submitted("direct:linux:123:4:fake-boot"),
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


@pytest.mark.parametrize("reference, message", [
    ("direct", "A verifiable direct process identity is unavailable"),
    ("direct:linux:42:1", "A verifiable direct process identity is unavailable"),
    ("direct:linux:42:1:invalid:extra", "A verifiable direct process identity is unavailable"),
    ("direct:linux:42:1:invalid", "Invalid direct process identity"),
    ("direct:linux:0:1:00000000-0000-0000-0000-000000000000", "Invalid direct process identity"),
    ("direct:ps:0:time:0", "Invalid direct process identity"),
    ("unknown:42:1:boot", "A verifiable direct process identity is unavailable"),
])
def test_direct_status_preserves_unverifiable_identity_diagnostics(reference, message):
    assert DirectBackend.status([reference])[0] == {
        "state": "unknown", "return_code": None,
        "failure_phase": None, "error": message,
    }


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux procfs identity")
@pytest.mark.parametrize("remote", [False, True])
def test_direct_status_recovers_liveness_and_collects_without_exit_code(process, tmp_path, ssh_loopback, remote):
    from dataclasses import replace
    from kkrunner.targets import LocalTarget
    from kkrunner.runs import DuplicateSubmissionError

    local, target_dir = (tmp_path / "local", tmp_path / "remote") if remote else (tmp_path, tmp_path)
    local.mkdir(exist_ok=True)
    target_dir.mkdir(exist_ok=True)
    (target_dir / "result.dat").write_text("partial result")
    if remote:
        (target_dir / "out.log").write_text("remote output")
    target = ssh_loopback if remote else LocalTarget()
    manager = RunManager(RunStore(tmp_path / "runs"))

    def entry(name):
        return FileEntry(local / name, target_dir / name if remote else None)

    files = FileManifest(outputs=named_outputs((entry("result.dat"), entry("optional.dat")),
        stdout=entry("out.log")), mapping=FileMapping(local, target_dir) if remote else None)
    record = manager.store.save(RunRecord.new(store=manager.store, directory=local,
        remote_directory=target_dir if remote else None, target=target, backend=BackendConfig("direct"),
        files=files, processing_required=True))
    ref = direct_identity(process.pid)
    record = save_snapshot(record, state=RunState.RUNNING, execution=record.execution.submitted(ref))
    execution = record.execution
    kind, platform, pid, tick, boot = ref.split(":")
    recycled = replace(execution, backend_id=f"{kind}:{platform}:{pid}:{int(tick) + 1}:{boot}")
    invalid = replace(execution, backend_id="old-session-uuid")
    (_, running), (_, old), (_, unverifiable) = status_executions(execution, recycled, invalid)
    assert running.state == RunState.RUNNING and running.return_code is None
    assert old.state == RunState.FINISHED and old.return_code is None
    assert unverifiable.state == RunState.UNKNOWN
    assert manager.refresh((record,))[0].state == RunState.RUNNING
    process.terminate()
    process.wait(timeout=5)
    (_, finished), = status_executions(execution)
    assert finished.state == RunState.FINISHED and finished.return_code is None
    assert finished.output_pending is None
    assert "exit code unavailable" in finished.message

    competing = RunRecord.new(store=manager.store, directory=local, files=files,
        target=target, remote_directory=target_dir if remote else None, backend=BackendConfig("direct"))
    with pytest.raises(DuplicateSubmissionError):
        reserve_submitting(manager, competing)
    with manager.store.observation_lock(record):
        pending, = manager.refresh((record,))
        assert pending.state == RunState.FINISHED and pending.is_active
        assert pending.return_code is None and pending.file_state == RunFileState.WAITING
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(manager, competing)
    if remote:
        pending, = manager.refresh((pending,))
        assert pending.file_state == RunFileState.DISCOVERING
        assert not (local / "out.log").exists() and not (local / "result.dat").exists()
    completed, = manager.refresh((pending,), retrieve_ended=True)
    assert completed == manager.store.get(record.id)
    assert completed.state == RunState.FINISHED and completed.return_code is None
    assert completed.file_state == RunFileState.READY
    assert completed.files.outputs.stdout.availability_state == ("available" if remote else "skipped")
    assert ordinary_outputs(completed.files.outputs)[1].availability_state == "skipped"
    assert (local / "result.dat").read_text() == "partial result"
    if remote:
        assert (local / "out.log").read_text() == "remote output"
    assert reserve_submitting(manager, competing).state == RunState.SUBMITTING

