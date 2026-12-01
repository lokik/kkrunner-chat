"""Native observations merge independently of committed file progress."""

from dataclasses import replace

import pytest

from kkrunner.execution import ExecutionStatus, FailurePhase, RunFileState, RunState
from kkrunner.runs.processing import collect_result_files
from kkrunner.runs.records import RunRecord


@pytest.mark.parametrize("changes", [
    {"state": RunState.QUEUED},
    {"return_code": 7},
    {"failure_phase": FailurePhase.EXECUTION},
    {"message": "new diagnostic"},
])
def test_stale_nonterminal_reply_preserves_each_native_fact(tmp_path, changes):
    before = RunRecord.new(directory=tmp_path).update_native(
        ExecutionStatus(RunState.RUNNING), backend_id="job",
    )
    latest = replace(before, **changes)
    assert latest.update_native(
        ExecutionStatus(RunState.UNKNOWN), before=before,
    ) is latest


def test_file_only_progress_does_not_make_native_reply_stale(tmp_path):
    before = RunRecord.new(directory=tmp_path).update_native(
        ExecutionStatus(RunState.RUNNING), backend_id="job",
    )
    latest = before.update_files(file_state=RunFileState.WAITING)
    updated = latest.update_native(ExecutionStatus(RunState.QUEUED), before=before)
    assert updated.state == RunState.QUEUED
    assert updated.file_state == RunFileState.WAITING


@pytest.mark.parametrize("file_error", [None, "publication failed"])
def test_known_producer_decision_precedes_collection(tmp_path, file_error):
    record = RunRecord.new(directory=tmp_path).update_native(
        ExecutionStatus(RunState.FAILED, failure_phase=FailurePhase.LAUNCH,
                        file_error=file_error),
    )
    _, fields, error = collect_result_files(record)
    assert error is None
    assert fields["file_state"] == (RunFileState.DONE if file_error is None else RunFileState.FAILED)
    assert fields["file_message"] == file_error
    assert fields["file_failure_phase"] == (None if file_error is None else FailurePhase.OUTPUT)


@pytest.mark.parametrize("storage", ["local", "memory", "disk"])
@pytest.mark.parametrize("file_error", ["publisher lost", ""])
def test_stale_publication_error_cannot_settle_newer_pending_exit(tmp_path, storage, file_error):
    from kkrunner import MemoryRunStore, RunStore

    record = RunRecord.new(directory=tmp_path)
    if storage != "local":
        store = MemoryRunStore() if storage == "memory" else RunStore(tmp_path / "runs")
        record = store.save(record)
    running = record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="job")
    running = running.update_files(file_state=RunFileState.WAITING)
    pending = running.update_native(ExecutionStatus(
        RunState.FINISHED, return_code=0, output_pending=True,
    ))
    error = ExecutionStatus(RunState.UNKNOWN, file_error=file_error)
    # This reply was requested against the running snapshot, before the
    # confirmed exit with pending output. Neither its native nor its file
    # facts may overwrite the newer observation.
    unchanged = pending.update_native(error, before=running)
    assert unchanged == pending
    assert unchanged.file_state == RunFileState.WAITING
    assert unchanged.file_failure_phase is None

    # A fresh observation of publisher loss can still settle pending output.
    decided = unchanged.update_native(error)
    assert decided.state == RunState.FINISHED
    assert decided.return_code == 0
    assert decided.file_state == RunFileState.DISCOVERING
    assert decided.file_failure_phase == FailurePhase.OUTPUT
    assert decided.file_message == file_error
    _, fields, _ = collect_result_files(decided)
    assert fields["file_state"] == RunFileState.FAILED
    assert fields["file_failure_phase"] == FailurePhase.OUTPUT
    if storage != "local":
        assert store.get(record.id) == decided

