"""Collection checkpoint failures are publication failures, not file failures."""

from tests._helpers import execution_configuration, configured_run

import asyncio
import sys

import pytest

from kkrunner.client import file_session as file_session_module

from kkrunner import ExecutionSpec, FilePlan, RunFileState, RunState, RunStore
from kkrunner.backends import DirectBackend

from kkrunner.execution import ExecutionStatus
from kkrunner.files import FileEntry, FileManifest, OutputDeclarations
from kkrunner.runs import files as run_files
from kkrunner.runs import run as run_module
from kkrunner.runs.manager import RunManager
from kkrunner.runs.records import RunRecord


@pytest.mark.parametrize("historical", [False, True])
@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("error_type", [OSError, KeyboardInterrupt])
def test_interrupted_collection_checkpoint_is_not_reclassified(
    tmp_path, monkeypatch, historical, committed, error_type,
):
    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "out"
    if historical:
        output.write_text("result")
        record = manager.store.save(manager.new_record(
            directory=tmp_path, files=FileManifest(
                outputs=OutputDeclarations(stdout=FileEntry(output, availability_state="pending")),
            ),
        )).update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
        run_id = record.id
    else:
        run = configured_run(execution_configuration(DirectBackend), 
            ExecutionSpec((sys.executable, "-c", "print('result')"),
                          file_plan=FilePlan(directory=tmp_path, output_file=output)),
            tracked=manager,
        )
        run_id = run.id

    failure = error_type("partial collection checkpoint uncertain")
    original = RunRecord.update_files
    writes = []
    acknowledged = []

    def interrupted(target, files, status, **kwargs):
        progress = files.with_outputs(files.outputs.publish_results(
            availability={str(output): ("failed", "partial transfer diagnostic")},
        ))
        return progress, asyncio.CancelledError("collection interrupted")

    def publish(record, **fields):
        state = fields.get("file_state")
        assert state != RunFileState.FAILED
        if state == RunFileState.COLLECTING:
            writes.append(state)
            if len(writes) == 2:
                if committed:
                    original(record, **fields)
                raise failure
        return original(record, **fields)

    def acknowledge(*args, **kwargs):
        if kwargs.get("result"):
            acknowledged.append(args)

    monkeypatch.setattr(file_session_module, "collect_results", interrupted)
    monkeypatch.setattr(RunRecord, "update_files", publish)
    monkeypatch.setattr(run_module, "acknowledge_receipts", acknowledge)
    monkeypatch.setattr(run_files, "acknowledge_receipts", acknowledge)
    with pytest.raises(error_type) as caught:
        if historical:
            manager.collect_files(record)
        else:
            run.run()
    assert caught.value is failure
    saved = manager.store.get(run_id)
    assert saved.state == RunState.FINISHED
    assert saved.file_state == RunFileState.COLLECTING
    assert saved.files.outputs.captured_at is None
    assert (saved.files.outputs.stdout.availability_message == "partial transfer diagnostic") is committed
    assert writes == [RunFileState.COLLECTING, RunFileState.COLLECTING]
    assert not acknowledged
    if not historical:
        assert run.record == saved
    owner = manager.store.observation_lock(saved)
    assert owner.acquire(blocking=False)
    owner.release()
