from kkrunner.runs.records import RunRecord
from ._helpers import save_snapshot
from kkrunner.files import OutputFiles

from kkrunner.execution import ExecutionStatus
import kkrunner.files.availability as files_module
from kkrunner import RunFileState
from kkrunner.files import FileAvailabilityState, FileEntry, FileManifest
from kkrunner.runs import FailurePhase
from kkrunner import RunState, RunStore
from kkrunner.runs.manager import RunManager


def test_result_snapshot_sync_failure_is_artifact_failure(tmp_path, monkeypatch):
    output = tmp_path / "result.out"
    output.write_text("result")
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles((FileEntry(local_path=str(output), availability_state="pending"),), stdout_index=0)),
        metadata={"test": {"task": "SCF"}},
        processing_required=True,
    ))
    record = save_snapshot(record, state=RunState.RUNNING)

    def fail_sync(_path):
        raise OSError("cannot synchronize result snapshot")

    monkeypatch.setattr(files_module, "sync_file_data", fail_sync)
    failed = manager.collect_files(record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)))
    assert failed.state == RunState.FINISHED
    assert failed.file_state == RunFileState.FAILED
    assert failed.file_failure_phase == FailurePhase.FILES
    assert failed.return_code == 0
    assert failed.finished_at is not None
    assert failed.files.outputs.captured_at is None
    # The bytes exist, but the durable snapshot failed. Availability and
    # completion are independent; do not erase already published bytes.
    assert failed.files.outputs.availability_state == FileAvailabilityState.AVAILABLE
    assert "cannot synchronize result snapshot" in failed.file_message
