"""Unsupported execution implementations do not make file history corrupt."""

from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
import json
from kkrunner.files import OutputFiles
from dataclasses import replace

import pytest

from ._helpers import save_snapshot

from kkrunner import RunManager, RunState, RunStore
from kkrunner.files import FileEntry, FileManifest
from kkrunner.runs import DuplicateSubmissionError


@pytest.mark.parametrize("component", ("backend", "transport"))
@pytest.mark.parametrize("state", (RunState.RUNNING, RunState.FINISHED))
def test_unsupported_execution_remains_browsable_and_preserves_reservations(tmp_path, component, state):
    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "old.out"
    output.write_text("old result")
    files = FileManifest(outputs=OutputFiles(declarations=(FileEntry(str(output)),), stdout_index=0))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, files=files))
    from kkrunner import RunFileState
    record = save_snapshot(record, state=state, execution=record.execution.submitted("old-id"),
                                file_state=RunFileState.DONE if state.is_terminal else RunFileState.WAITING)
    path = next(manager.store.directory.rglob("*.json"))
    data = json.loads(path.read_text())
    if component == "backend":
        settings = {"name": "old-backend", "options": [["old-option", "value"]]}
    else:
        settings = {"kind": "old-connection", "host": "old-host", "old-option": "value"}
    data["execution"][component] = settings
    path.write_text(json.dumps(data))

    loaded = manager.store.get(record.id)
    assert not loaded.execution.available
    assert manager.store.runs() == (loaded,)
    assert loaded.files.outputs.stdout.local_path == str(output)
    assert output.read_text() == "old result"
    if state.is_terminal:
        assert manager.retrieve_result_files(loaded) == loaded
        assert manager.attach(loaded).wait().state == state
    else:
        handle = manager.attach(loaded)
        with pytest.raises(ValueError, match="Unsupported"):
            handle.wait()
        owner = manager.store.observation_lock(loaded)
        assert owner.acquire(blocking=False)
        owner.release()
    assert manager.refresh((loaded,)) == (loaded,)
    manager.store.update(loaded, lambda current: replace(current, message="updated"))
    assert json.loads(path.read_text())["execution"][component] == settings
    with pytest.raises(ValueError, match="Unsupported"):
        from kkrunner.client.backend_execution import status_executions
        status_executions(loaded.execution)

    unrelated = RunRecord.new(store=manager.store, directory=tmp_path / "unrelated")
    assert reserve_submitting(manager, unrelated).state == RunState.SUBMITTING
    competing = RunRecord.new(store=manager.store, directory=tmp_path, files=files)
    if not state.is_terminal:
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(manager, competing)
    else:
        assert reserve_submitting(manager, competing).state == RunState.SUBMITTING


@pytest.mark.parametrize("direct", [False, True])
def test_wait_preserves_pending_collection_when_target_is_unavailable(tmp_path, direct):
    from kkrunner import Run, RunFileState
    from kkrunner.runs.processing import ProcessingPending
    from kkrunner.targets import target_from_dict

    manager = RunManager(RunStore(tmp_path / "runs"))
    target = target_from_dict({"kind": "retired-transport", "host": "cluster"})
    record = manager.store.save(RunRecord.new(
        store=manager.store, directory=tmp_path, target=target,
    ))
    record = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    assert record.file_state == RunFileState.DISCOVERING
    run = Run(record=record) if direct else manager.attach(record)
    with pytest.raises(ProcessingPending, match="available target"):
        run.wait()
    assert run.record == record == manager.store.get(record.id)
    owner = manager.store.observation_lock(record)
    assert owner.acquire(blocking=False)
    owner.release()
