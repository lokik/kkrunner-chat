from kkrunner.runs import observation as run_observation
from tests._helpers import named_outputs, ordinary_outputs
from tests._helpers import execution_configuration, configured_run

import kkrunner.client.file_session as file_session_module
from kkrunner.files import OutputFiles

from kkrunner import FilePlan
from ._helpers import use_test_native

from subprocess import CalledProcessError

from unittest.mock import AsyncMock, Mock

from tests._helpers import live_cancel

import pytest

from ._helpers import save_snapshot

from kkrunner.files.availability import capture_result_files
from kkrunner import RunFileState
from kkrunner.files import FileEntry, FileManifest
from kkrunner import RunState, RunStore
from kkrunner.execution import ExecutionStatus
from kkrunner.runs.manager import RunManager
from kkrunner.runs.records import RunRecord
from kkrunner.backends import DirectBackend, SupervisedBackend

@pytest.mark.parametrize("optional", [False, True])
def test_missing_output_respects_optionality(tmp_path, optional):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles((FileEntry(local_path=str(tmp_path / "never-created"), optional=optional),))),
    ))
    record = manager.collect_files(record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)))
    assert record.state == RunState.FINISHED
    assert record.file_state == (RunFileState.DONE if optional else RunFileState.FAILED)


@pytest.mark.parametrize("operation, terminal_state", [
    ("refresh", RunState.FINISHED),
    ("refresh", RunState.FAILED),
    ("refresh", RunState.CANCELLED),
    ("collect", RunState.FINISHED),
    ("recover", RunState.FINISHED),
])
@pytest.mark.parametrize("release_fails", [False, True])
def test_history_acknowledges_terminal_receipt_after_commit_and_release(
    tmp_path, monkeypatch, operation, terminal_state, release_fails,
):
    manager = RunManager(RunStore(tmp_path / "runs"))
    client = execution_configuration(SupervisedBackend)
    store = manager.store
    record = store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, target=client.target, backend=client.backend,
        submission_key="b" * 32,
    ))
    if operation == "recover":
        record = record.update_native(ExecutionStatus(RunState.SUBMITTING))
        record = record.update_files(file_state=RunFileState.WAITING)
    else:
        record = record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="receipt")
        record = record.update_files(file_state=RunFileState.WAITING)
    status = ExecutionStatus(terminal_state, return_code=0)
    if operation == "collect":
        record = record.update_native(status)

    calls = []
    reply = {"state": terminal_state.value, "return_code": 0}
    observation_lock = store.observation_lock
    failure = OSError("ownership release failed")

    def invoke(self, native, *args, **kwargs):
        calls.append(native.method)
        if native.method == "status":
            assert args == (["receipt"],)
            return [reply]
        if native.method == "recover":
            assert args[0] == record.execution.submission_key
            return {"remote_id": "receipt", "status": reply}
        if native.method == "acknowledge_submission":
            assert store.get(record.id).execution.backend_id == "receipt"
            return True
        assert native.method == "acknowledge"
        assert not release_fails
        saved = store.get(record.id)
        assert saved.state == terminal_state
        assert saved.file_state == RunFileState.DONE
        assert saved.files.outputs.captured_at is not None
        lock = observation_lock(record)
        assert lock.acquire(blocking=False)
        lock.release()
        assert args == ("receipt",)
        return True

    if release_fails:
        class InterruptedRelease:
            def __init__(self, run):
                self.lock = observation_lock(run)

            def acquire(self, *, blocking=True):
                return self.lock.acquire(blocking=blocking)

            def release(self):
                self.lock.release()
                raise failure

        monkeypatch.setattr(store, "observation_lock", InterruptedRelease)
    monkeypatch.setattr(type(client.target), "call", invoke)

    def complete():
        if operation == "collect":
            return manager.collect_files(record)
        return manager.refresh((record,))[0]

    if release_fails:
        with pytest.raises(OSError) as exc:
            complete()
        assert exc.value is failure
    else:
        assert complete() == store.get(record.id)
    assert store.get(record.id).state == terminal_state
    assert store.get(record.id).file_state == RunFileState.DONE
    expected = {"refresh": ["status"], "recover": ["recover", "acknowledge_submission"]}.get(operation, [])
    assert calls == expected + ([] if release_fails else ["acknowledge"])


def test_untracked_detached_completion_skips_empty_resource_handoffs(tmp_path, monkeypatch):
    from kkrunner import ExecutionSpec
    from kkrunner.runs import run as run_module

    run = configured_run(execution_configuration(SupervisedBackend), 
        ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path)),
        tracked=False, detached=True,
    )

    def submit(*args, **kwargs):
        return "native-1", ExecutionStatus(RunState.RUNNING), None

    async def observe(*args, **kwargs):
        return ExecutionStatus(RunState.FINISHED, return_code=0), None, None

    monkeypatch.setattr(run, "_submit_native", submit)
    monkeypatch.setattr(run, "_observe_native", observe)
    def unexpected():
        pytest.fail("An untracked run must not claim or release file ownership")

    close_distinct = run_module._close_distinct

    def close(handles):
        assert handles
        return close_distinct(handles)

    monkeypatch.setattr(run, "_claim_observation", unexpected)
    monkeypatch.setattr(run, "_release_observation", unexpected)
    monkeypatch.setattr(run_module, "_close_distinct", close)
    run.submit()
    assert run.wait().return_code == 0
    assert run.file_state == RunFileState.DONE


@pytest.mark.parametrize("fails", [False, True])
def test_postprocessing_completion_does_not_publish_manifest(tmp_path, monkeypatch, fails):
    from kkrunner import ExecutionSpec
    from kkrunner.runs import RunRecord

    update_files = RunRecord.update_files

    def publish(record, **fields):
        assert fields.get("files") is None
        return update_files(record, **fields)

    def process(outcome):
        assert outcome.return_code == 0
        # The captured manifest is already committed before processing starts.
        monkeypatch.setattr(RunRecord, "update_files", publish)
        if fails:
            raise ValueError("parser failed")
        return "parsed"

    manager = RunManager(RunStore(tmp_path / "runs"))
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path)),
        tracked=manager, process_result=process,
    )
    if fails:
        with pytest.raises(ValueError, match="parser failed"):
            run.run()
    else:
        assert run.run() == "parsed"
    assert run.file_state == (RunFileState.FAILED if fails else RunFileState.POSTPROCESSED)
    assert run.record.files.outputs.captured_at is not None
    assert manager.store.get(run.id).files == run.record.files


@pytest.mark.parametrize("processor", [False, True])
@pytest.mark.parametrize("file_state", [RunFileState.READY, RunFileState.POSTPROCESSING])
def test_cancelled_ready_record_finishes_without_processor(tmp_path, monkeypatch, processor, file_state):
    import asyncio
    from kkrunner.runs.run import Run

    manager = RunManager(RunStore(tmp_path / "runs"))
    processed, notified = [], []
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True))
    ready = save_snapshot(record, state=RunState.FINISHED, file_state=file_state,
                          files=capture_result_files(record.files))
    cancelled = ready.update_native(ExecutionStatus(RunState.CANCELLED))
    assert cancelled.file_state == file_state
    run = Run(manager=manager, record=cancelled,
              process_result=processed.append if processor else None, callback=notified.append)
    run._claim_observation()

    def unexpected(**kwargs):
        pytest.fail("Confirmed cancellation needs no backend observation")

    monkeypatch.setattr(run, "_execute_native", unexpected)
    from kkrunner.runs import run as run_module
    monkeypatch.setattr(run_module, "acknowledge_receipts", unexpected)
    run._finish()

    assert run.exception is None
    assert run.result.state == RunState.CANCELLED
    assert processed == []
    assert notified == [run.result]
    saved = manager.store.get(run.id)
    assert saved.file_state == RunFileState.DONE
    assert saved.files == ready.files
    owner = manager.store.observation_lock(saved)
    assert owner.acquire(blocking=False)
    owner.release()


@pytest.mark.parametrize("retry", [False, True])
def test_cancellation_confirmed_during_processing_claim_skips_callback(tmp_path, monkeypatch, retry):
    from kkrunner.runs.records import RunRecord

    manager = RunManager(RunStore(tmp_path / "runs"))
    processed = []
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True))
    ready = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.READY,
                          files=capture_result_files(record.files))
    update_files = RunRecord.update_files
    published = []

    def publish(record, **fields):
        if fields.get("file_state") == RunFileState.POSTPROCESSING:
            record = record.update_native(ExecutionStatus(RunState.CANCELLED))
        confirmed = update_files(record, **fields)
        published.append(confirmed.file_state)
        return confirmed

    monkeypatch.setattr(RunRecord, "update_files", publish)
    if retry:
        outcome = manager.retry_postprocessing(ready, processed.append)
    else:
        from kkrunner.runs.run import Run

        client = execution_configuration(DirectBackend)
        run = Run(manager=manager, record=ready,
                  process_result=processed.append)
        run._claim_observation()
        try:
            run._finish()
            outcome = run.result
        finally:
            if run._observation_lock is not None:
                run._release_observation()

    assert processed == []
    assert published == [RunFileState.DONE]
    assert outcome.state == RunState.CANCELLED
    saved = manager.store.get(ready.id)
    assert saved.state == RunState.CANCELLED
    assert saved.file_state == RunFileState.DONE
    assert saved.files.outputs.captured_at is not None


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("late_state", [RunState.CANCELLED, RunState.FAILED])
def test_claimed_processing_retains_its_snapshot_when_native_facts_refine(tmp_path, retry, late_state):
    from kkrunner.runs.run import Run

    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True))
    ready = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.READY,
                          files=capture_result_files(record.files))
    attempts = []

    def process(outcome):
        claimed = manager.store.get(record.id)
        assert claimed.file_state == RunFileState.POSTPROCESSING
        assert outcome.state == RunState.FINISHED and outcome.return_code is None
        attempts.append(outcome)
        # Another observer already has more precise native evidence.
        claimed.update_native(ExecutionStatus(late_state, return_code=7))
        return outcome

    if retry:
        result = manager.retry_postprocessing(ready, process)
    else:
        run = Run(manager=manager, record=ready, process_result=process)
        run._claim_observation()
        run._finish()
        assert run.exception is None
        result = run.result
    assert attempts == [result]
    assert result.state == RunState.FINISHED and result.return_code is None
    saved = manager.store.get(record.id)
    assert (saved.state, saved.return_code) == (late_state, 7)
    assert saved.file_state == RunFileState.POSTPROCESSED
    assert saved.files == ready.files


@pytest.mark.parametrize("processing", [False, True])
def test_unexpected_completion_failure_retains_captured_files(tmp_path, monkeypatch, processing):
    from kkrunner import ExecutionSpec
    from kkrunner.execution import FailurePhase

    error = OSError("completion interrupted")

    def fail(*args):
        raise error

    manager = RunManager(RunStore(tmp_path / "runs"))
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path)),
        tracked=manager, process_result=(lambda outcome: outcome) if processing else None,
    )
    from kkrunner.runs import processing as processing_module, run as run_module
    monkeypatch.setattr(processing_module if processing else run_module, "captured_outcome", fail)

    with pytest.raises(OSError, match="completion interrupted") as caught:
        run.run()
    assert caught.value is error
    saved = manager.store.get(run.id)
    assert saved.state == RunState.FINISHED
    assert saved.file_state == (RunFileState.FAILED if processing else RunFileState.DONE)
    assert saved.file_failure_phase == (FailurePhase.POSTPROCESSING if processing else None)
    assert saved.files.outputs.captured_at is not None


def test_completion_close_failure_prevents_collection_and_keeps_native_outcome(tmp_path, monkeypatch):

    path = tmp_path / "out"
    path.write_text("answer")
    from types import SimpleNamespace

    def fail_close():
        raise OSError("close failed")

    output = SimpleNamespace(name=str(path), flush=lambda: None, close=fail_close)
    run, manager = _tracked_test_run(tmp_path, monkeypatch, output_file=output)

    def submit(*args, **kwargs):
        return "native-1", ExecutionStatus(RunState.RUNNING), None

    async def observe(*args, **kwargs):
        assert not hasattr(run, "_file_session")
        return ExecutionStatus(RunState.FINISHED, return_code=0), None, None

    def unexpected_collection(*args, **kwargs):
        pytest.fail("Collection requires successful stream closure")

    monkeypatch.setattr(run, "_submit_native", submit)
    monkeypatch.setattr(run, "_observe_native", observe)
    monkeypatch.setattr(file_session_module, "collect_results", unexpected_collection)
    with pytest.raises(OSError, match="close failed"):
        run.run()
    saved = manager.store.get(run.id)
    assert saved.file_state == RunFileState.FAILED
    assert saved.files.outputs.captured_at is None
    assert saved.files.outputs.stdout.availability_state == "failed"
    assert saved.state == RunState.FINISHED
    assert saved.return_code == 0
    assert not hasattr(run, "_file_session")


def test_live_completion_consumes_committed_record_not_job_status(tmp_path, monkeypatch):
    run, _ = _tracked_test_run(tmp_path, monkeypatch)

    def submit(*args, **kwargs):
        return "native-1", ExecutionStatus(RunState.RUNNING), None

    async def observe(*args, **kwargs):
        return ExecutionStatus(RunState.FINISHED, return_code=0), None, None

    monkeypatch.setattr(run, "_submit_native", submit)
    monkeypatch.setattr(run, "_observe_native", observe)
    assert not hasattr(run, "status")
    result = run.run()
    assert result.state is RunState.FINISHED
    assert result.return_code == run.record.return_code == 0


def test_failed_collection_never_exposes_unverified_result_paths(tmp_path, monkeypatch):
    run, _ = _tracked_test_run(tmp_path, monkeypatch)
    notified = []
    run.callback = notified.append
    failure = OSError("collection failed")

    def submit(*args, **kwargs):
        return "native-1", ExecutionStatus(RunState.RUNNING), None

    async def observe(*args, **kwargs):
        return ExecutionStatus(RunState.FINISHED, return_code=0), None, None

    def collect(target, files, **kwargs):
        assert run.result is None
        return files, failure

    monkeypatch.setattr(run, "_submit_native", submit)
    monkeypatch.setattr(run, "_observe_native", observe)
    monkeypatch.setattr(file_session_module, "collect_results", collect)
    with pytest.raises(OSError, match="collection failed"):
        run.run()
    assert run.result is None
    assert notified == [None]


def test_completion_callback_cannot_replace_pending_result(tmp_path, monkeypatch, caplog):
    from kkrunner import ProcessingPending

    run, manager = _tracked_test_run(tmp_path, monkeypatch)
    def callback(_):
        raise ValueError("notification failed")

    run.callback = callback

    def submit(*args, **kwargs):
        return "native-1", ExecutionStatus(RunState.RUNNING), None

    async def observe(*args, **kwargs):
        return ExecutionStatus(RunState.FINISHED, return_code=0, output_pending=True), None, None

    monkeypatch.setattr(run, "_submit_native", submit)
    monkeypatch.setattr(run, "_observe_native", observe)
    with pytest.raises(ProcessingPending, match="still being published") as first:
        run.run()
    assert first.value is run.exception
    assert run.state == manager.store.get(run.id).state == RunState.FINISHED
    assert run.file_state == RunFileState.WAITING
    assert "Completion observer failed" in caplog.text


@pytest.mark.parametrize("error", [OSError("temporarily disconnected"), CalledProcessError(255, ["ssh"])])
def test_failed_ack_is_reconciled_without_changing_terminal_outcome(tmp_path, monkeypatch, error):
    manager = RunManager(RunStore(tmp_path / "runs"))
    calls = []
    client = execution_configuration(SupervisedBackend)

    def acknowledge(execution):
        calls.append(execution.backend_id)
        if len(calls) == 1:
            raise error
        return True

    monkeypatch.setattr(client, "acknowledge", acknowledge, raising=False)
    use_test_native(monkeypatch, client)
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, target=client.target, backend=client.backend,
    ))
    record = save_snapshot(record, state=RunState.RUNNING,
                                execution=record.execution.submitted("receipt"))
    record = manager.collect_files(record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)))
    assert record.state == RunState.FINISHED
    assert manager.reconcile_acknowledgements(record) is True
    assert calls == ["receipt", "receipt"]
    assert manager.store.get(record.id) == record


@pytest.mark.parametrize("change", ["overwrite", "remove"])
def test_changed_artifact_prevents_processing_success(tmp_path, change):
    # External filesystem changes can invalidate captured output during parsing.
    manager = RunManager(RunStore(tmp_path / "runs"))
    path = tmp_path / "out"
    path.write_text("answer")
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, processing_required=True, files=FileManifest(outputs=OutputFiles((FileEntry(str(path)),), stdout_index=0))
    ))
    record = save_snapshot(
        record,
        state=RunState.FINISHED,
        file_state=RunFileState.POSTPROCESSING,
        return_code=0,
        files=capture_result_files(record.files),
    )

    def process(outcome):
        if change == "overwrite":
            path.write_text("different contents")
        else:
            path.unlink()
        return 42

    with pytest.raises(RuntimeError, match="Historical files changed during postprocessing"):
        manager.retry_postprocessing(record.id, process)
    assert manager.store.get(record.id).state == RunState.FINISHED
    assert manager.store.get(record.id).file_state == RunFileState.FAILED


@pytest.mark.parametrize("when", ["before", "during"])
@pytest.mark.parametrize("change", ["remove", "replace"])
@pytest.mark.parametrize("route", ["live", "ready", "retry"])
def test_processing_uses_captured_output_directory_state(tmp_path, when, change, route):
    from kkrunner.files import FileState
    from kkrunner.execution import FailurePhase

    manager = RunManager(RunStore(tmp_path / "runs"))
    directory = tmp_path / "output-directory"
    directory.mkdir()
    manifest = capture_result_files(FileManifest(outputs=OutputFiles((FileEntry(directory, kind="tree"),))))
    assert manifest.outputs.captured_at is not None
    assert manifest.outputs.state is FileState.CURRENT
    assert tuple(manifest.outputs.versions_by_path().values()) == ()
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, processing_required=True, files=manifest,
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.READY,
        return_code=0,
    )
    calls = []

    def modify():
        directory.rmdir()
        if change == "replace":
            directory.write_text("not a directory")

    def process(outcome):
        calls.append(outcome)
        if when == "during":
            modify()
        return 42

    if route == "retry":
        record = record.update_files(file_state=RunFileState.FAILED,
                                     file_failure_phase=FailurePhase.POSTPROCESSING,
                                     file_message="earlier processing failure")
    if route == "live":
        from kkrunner.runs.run import Run

        run = Run(manager=manager, record=record, process_result=process)

        def attempt():
            run._claim_observation()
            run._finish()
            return run._result_or_raise()
    else:
        def attempt():
            return manager.retry_postprocessing(record.id, process)

    if when == "before":
        modify()
        with pytest.raises(ValueError, match="unchanged captured"):
            attempt()
        assert not calls
    else:
        with pytest.raises(RuntimeError, match="changed during postprocessing"):
            attempt()
        assert len(calls) == 1
    saved = manager.store.get(record.id)
    assert saved.file_state == RunFileState.FAILED
    assert saved.file_failure_phase == FailurePhase.POSTPROCESSING
    assert saved.state == RunState.FINISHED
    assert saved.files == manifest


def test_download_retry_retains_backend_receipt_until_success(tmp_path, monkeypatch):
    from kkrunner.runs import FailurePhase

    manager = RunManager(RunStore(tmp_path / "runs"))
    acknowledgements = []
    client = execution_configuration(SupervisedBackend)
    monkeypatch.setattr(client, "acknowledge", lambda execution: acknowledgements.append(execution.backend_id) or True, raising=False)
    use_test_native(monkeypatch, client)
    path = tmp_path / "out"
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path,
        target=client.target, backend=client.backend,
        remote_directory="/remote",
        files=FileManifest(outputs=OutputFiles((FileEntry(str(path), "/remote/out", "failed", "download interrupted"),), stdout_index=0)),
    ))
    failed = save_snapshot(
        record,
        state=RunState.FINISHED,
        return_code=0,
        file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.DOWNLOAD,
        execution=record.execution.submitted("receipt"),
    )
    assert acknowledgements == []
    assert manager.reconcile_acknowledgements(failed) is False
    path.write_text("retried output")
    completed = manager.collect_files(failed)
    assert completed.state == RunState.FINISHED
    assert acknowledgements == ["receipt"]


@pytest.mark.parametrize("state", [RunState.FINISHED, RunState.FAILED, RunState.CANCELLED])
@pytest.mark.parametrize("direct", [False, True])
def test_wait_uses_completed_history_without_native_identity(tmp_path, monkeypatch, state, direct):
    from kkrunner import Run

    manager = RunManager(RunStore(tmp_path / "runs"))
    stale = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    completed = manager.collect_files(stale.update_native(ExecutionStatus(state, return_code=0)))
    assert completed.file_state == RunFileState.DONE

    def unexpected(*args, **kwargs):
        pytest.fail("Confirmed local files need no native observation")

    monkeypatch.setattr(Run, "_execute_native", unexpected)
    run = Run(record=stale) if direct else manager.attach(stale)
    result = run.run() if direct else run.wait()
    assert result.state == state
    assert run.record == completed == manager.store.get(stale.id)


@pytest.mark.parametrize("ready", [False, True])
@pytest.mark.parametrize("direct", [False, True])
def test_wait_finishes_confirmed_files_and_ready_processing_without_backend(tmp_path, monkeypatch, ready, direct):
    from kkrunner import Run

    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(
        store=manager.store, directory=tmp_path, processing_required=True,
    ))
    record = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    if ready:
        record = manager.collect_files(record)
        assert record.file_state == RunFileState.READY
    processed = []

    def process(outcome):
        processed.append(outcome)
        return "parsed"

    def unexpected(*args, **kwargs):
        pytest.fail("Confirmed output needs no native observation")

    monkeypatch.setattr(Run, "_execute_native", unexpected)
    run = Run(record=record, process_result=process) if direct else manager.attach(record, process_result=process)
    assert run.wait() == "parsed"
    assert len(processed) == 1
    assert run.file_state == RunFileState.POSTPROCESSED
    assert run.record == manager.store.get(record.id)


@pytest.mark.parametrize("route", ["retry", "claim"])
def test_completed_durable_result_cannot_be_postprocessed_again(tmp_path, route):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True))
    record = save_snapshot(record, state=RunState.RUNNING)
    completed = save_snapshot(record, state=RunState.FINISHED, return_code=0, file_state=RunFileState.DONE)
    assert completed.state == RunState.FINISHED

    called = []
    with pytest.raises(ValueError, match="Only ready, failed or interrupted postprocessing"):
        if route == "retry":
            manager.retry_postprocessing(completed.id, lambda outcome: called.append(outcome))
        else:
            completed.update_files(file_state=RunFileState.POSTPROCESSING)
    assert called == []
    assert manager.store.get(completed.id) == completed


def _tracked_test_run(tmp_path, monkeypatch, *, process_result=None, output_file=None):
    """Use real Run/file collection, intercepting only the native submit boundary."""
    from kkrunner import ExecutionSpec
    client = execution_configuration(SupervisedBackend)
    monkeypatch.setattr(client, "acknowledge_submission", Mock(return_value=None), raising=False)
    monkeypatch.setattr(client, "acknowledge", lambda execution: None, raising=False)
    use_test_native(monkeypatch, client)
    manager = RunManager(RunStore(tmp_path / "runs"))
    run = configured_run(client, ExecutionSpec(("instant",), file_plan=FilePlan(directory=tmp_path, output_file=output_file)), tracked=manager,
        process_result=process_result,
    )
    return run, manager


@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("file_state", [RunFileState.DONE, RunFileState.FAILED, RunFileState.POSTPROCESSED])
def test_finalized_record_uses_same_completion_path(tmp_path, monkeypatch, fresh, file_state):
    import asyncio
    from kkrunner import ExecutionSpec, ProcessingPending, FilePlan
    from kkrunner.execution import FailurePhase

    notified, native_calls = [], []
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path)), callback=notified.append,
        process_result=lambda outcome: pytest.fail("Already finalized"),
    )

    def finalized():
        run._record_native(ExecutionStatus(RunState.FINISHED, return_code=0))
        fields = dict(files=capture_result_files(run.record.files), file_state=file_state)
        if file_state == RunFileState.FAILED:
            fields.update(file_failure_phase=FailurePhase.FILES, file_message="recorded failure")
        run._set_file_state(**fields)

    def observe(*, on_submitted, **kwargs):
        native_calls.append(True)
        on_submitted()
        finalized()

    def collect(*args, **kwargs):
        pytest.fail("Finalized files cannot be collected again")

    monkeypatch.setattr(run, "_execute_native", observe)
    monkeypatch.setattr(file_session_module, "collect_results", collect)
    if not fresh:
        finalized()

    run._finish(request={} if fresh else None)

    assert native_calls == ([True] if fresh else [])
    assert notified == [run.result]
    assert run.file_state == file_state
    if file_state == RunFileState.DONE:
        assert run.exception is None
        assert run.result.return_code == 0
    elif file_state == RunFileState.FAILED:
        assert str(run.exception) == "recorded failure"
        assert run.result is None
    else:
        assert isinstance(run.exception, ProcessingPending)
        assert run.result is None


def test_confirmed_identity_is_durable_before_observation(tmp_path, monkeypatch):
    from kkrunner.execution import ExecutionStatus

    run, manager = _tracked_test_run(tmp_path, monkeypatch, process_result=lambda outcome: outcome)
    job = run
    observed = []

    def submit(record, request, *, submit_only=False, follow_options=None):
        return "native-1", ExecutionStatus(RunState.FINISHED, return_code=0), None

    async def observe(record, *, follow_options=None):
        observed.append(manager.store.get(run.id))
        assert run.state == run.record.state == RunState.FINISHED
        return ExecutionStatus(RunState.FINISHED, return_code=0), None, None

    monkeypatch.setattr(job, "_submit_native", submit)
    monkeypatch.setattr(job, "_observe_native", observe)
    run.run()
    assert len(observed) == 1
    assert observed[0].state == RunState.FINISHED
    assert observed[0].file_state == RunFileState.DISCOVERING
    assert observed[0].execution.backend_id == "native-1"
    assert manager.store.get(run.id).state == RunState.FINISHED


def test_observation_interrupted_after_acceptance_is_not_submission_failure(tmp_path, monkeypatch):
    import asyncio

    run, manager = _tracked_test_run(tmp_path, monkeypatch,
                                     process_result=lambda outcome: pytest.fail("No confirmed outcome"))
    callbacks = []
    run.callback = callbacks.append

    def submit(*args, **kwargs):
        return "native-1", ExecutionStatus(RunState.RUNNING), None

    async def observe(*args, **kwargs):
        assert manager.store.get(run.id).execution.backend_id == "native-1"
        raise asyncio.CancelledError("observation interrupted")

    monkeypatch.setattr(run, "_submit_native", submit)
    monkeypatch.setattr(run, "_observe_native", observe)
    # Python 3.9 may discard the message when propagating cancellation
    # across a Task boundary. The native identity and outcome must survive.
    with pytest.raises(asyncio.CancelledError):
        run.run()
    saved = manager.store.get(run.id)
    assert saved.execution.backend_id == "native-1"
    assert saved.state == RunState.UNKNOWN
    assert saved.failure_phase is None
    assert callbacks == [None]
    owner = manager.store.observation_lock(saved)
    assert owner.acquire(blocking=False)
    owner.release()


def test_missing_submit_identity_does_not_start_observation(tmp_path, monkeypatch):
    from kkrunner.backends.contracts import ObservationUnavailable

    run, manager = _tracked_test_run(tmp_path, monkeypatch)

    def submit(record, request, *, submit_only=False, follow_options=None):
        raise ObservationUnavailable("Backend accepted no execution identity")

    async def observe(*args, **kwargs):
        pytest.fail("No identity to observe")

    monkeypatch.setattr(run, "_submit_native", submit)
    monkeypatch.setattr(run, "_observe_native", observe)
    with pytest.raises(ObservationUnavailable, match="no execution identity"):
        run.run()
    assert run.backend_id is None
    saved = manager.store.get(run.id)
    assert saved.state == RunState.SUBMITTING
    assert saved.execution.backend_id is None


def test_known_backend_identity_survives_failed_client_submission(tmp_path, monkeypatch):
    run, manager = _tracked_test_run(tmp_path, monkeypatch)

    reserved = []

    def accepted_but_reply_lost(*args, **kwargs):
        from kkrunner.backends.contracts import ObservationUnavailable
        reserved.append(manager.store.get(run.id).execution)
        # Recovery must use the committed configuration, not a new client config.
        raise ObservationUnavailable("client could not start observer", backend_id="native-1")

    monkeypatch.setattr(run, "_submit_native", accepted_but_reply_lost)
    with pytest.raises(OSError, match="could not start observer"):
        run.submit()
    saved = manager.store.get(run.id)
    assert run.record.execution == saved.execution
    assert saved.execution == reserved[0].submitted("native-1")
    assert saved.execution.directory.local == str(tmp_path)
    assert saved.execution.submission_key == run.record.execution.submission_key
    assert saved.state == RunState.UNKNOWN
    assert not saved.state.is_terminal


@pytest.mark.parametrize("operation", ["run", "submit"])
def test_submission_cleanup_failure_cannot_hide_pre_submit_error_or_skip_persistence(
    tmp_path, monkeypatch, caplog, operation,
):
    from kkrunner.runs.base import FailurePhase, SubmissionNotStarted

    from types import SimpleNamespace

    original = SubmissionNotStarted("submission never reached backend")
    close_calls = []

    def failed_cleanup():
        assert not hasattr(run, "_file_session")
        close_calls.append(True)
        raise OSError("cleanup also failed")

    output = SimpleNamespace(name=str(tmp_path / "out"), flush=lambda: None, close=failed_cleanup)
    run, manager = _tracked_test_run(tmp_path, monkeypatch, output_file=output)

    def failed_submit(*args, **kwargs):
        assert not hasattr(run, "_file_session")
        raise original

    monkeypatch.setattr(run, "_submit_native", failed_submit)
    with pytest.raises(SubmissionNotStarted) as caught:
        (run.run if operation == "run" else run.submit)()
    assert "cleanup also failed" in caplog.text
    assert caught.value is original
    assert len(close_calls) == 1
    saved = manager.store.get(run.id)
    assert saved.state == RunState.FAILED
    assert saved.failure_phase == FailurePhase.SUBMISSION
    assert "submission never reached backend" in saved.message


@pytest.mark.parametrize("operation", ["run", "submit"])
@pytest.mark.parametrize("definite", [False, True])
@pytest.mark.parametrize("interrupted_cleanup", [False, True])
def test_submission_failure_preserves_acceptance_uncertainty(
    tmp_path, monkeypatch, operation, definite, interrupted_cleanup,
):
    from kkrunner.runs.base import FailurePhase, SubmissionNotStarted

    failure = (SubmissionNotStarted("submission rejected") if definite
               else OSError("submission reply lost"))
    interruption = KeyboardInterrupt("interrupted during binding cleanup")
    run, manager = _tracked_test_run(tmp_path, monkeypatch, output_file="out")
    closed = []

    def reject(*args, **kwargs):
        raise failure

    def close():
        closed.append(True)
        return None, interruption if interrupted_cleanup else None

    monkeypatch.setattr(run, "_submit_native", reject)
    monkeypatch.setattr(run, "_close_call", close)
    with pytest.raises(type(failure)) as caught:
        getattr(run, operation)()
    assert caught.value is failure
    assert closed == [True]
    saved = manager.store.get(run.id)
    assert run.record == saved
    assert saved.execution.backend_id is None
    if definite:
        assert saved.state is RunState.FAILED
        assert saved.failure_phase is FailurePhase.SUBMISSION
        assert saved.file_state is RunFileState.DONE
        assert saved.files.outputs.stdout.availability_state == "skipped"
        assert not saved.is_active
    else:
        assert saved.state is RunState.SUBMITTING
        assert saved.is_active
        assert saved.files.outputs.stdout.availability_state == "pending"
    assert saved.message == str(failure)
    owner = manager.store.observation_lock(saved)
    assert owner.acquire(blocking=False)
    owner.release()


@pytest.mark.parametrize("operation", ["run", "submit"])
@pytest.mark.parametrize("committed", [False, True])
def test_interrupted_rejection_publication_settles_without_resubmitting(
    tmp_path, monkeypatch, operation, committed,
):
    from kkrunner.runs.base import FailurePhase, SubmissionNotStarted
    from kkrunner.runs.records import RunRecord

    run, manager = _tracked_test_run(tmp_path, monkeypatch, output_file="out")
    failure = SubmissionNotStarted("confirmed submission rejection")
    submit = Mock(side_effect=failure)
    monkeypatch.setattr(run, "_submit_native", submit)
    update_native = RunRecord.update_native
    attempts = []

    def interrupted(record, status, **facts):
        assert status.state is RunState.FAILED
        assert status.failure_phase is FailurePhase.SUBMISSION
        attempts.append(status)
        if len(attempts) == 1:
            if committed:
                saved = update_native(record, status, **facts)
                assert saved.state is RunState.FAILED
            raise KeyboardInterrupt("interrupted rejection publication")
        return update_native(record, status, **facts)

    monkeypatch.setattr(RunRecord, "update_native", interrupted)
    with pytest.raises(SubmissionNotStarted) as caught:
        getattr(run, operation)()
    assert caught.value is failure
    submit.assert_called_once()
    assert len(attempts) == 2 and attempts[0] is attempts[1]
    saved = manager.store.get(run.id)
    assert saved == run.record
    assert saved.state is RunState.FAILED
    assert saved.failure_phase is FailurePhase.SUBMISSION
    assert saved.message == str(failure)
    assert saved.execution.backend_id is None
    assert saved.file_state is RunFileState.DONE
    assert saved.files.outputs.stdout.availability_state == "skipped"
    assert not saved.is_active
    assert run._native_scope is None
    owner = manager.store.observation_lock(saved)
    assert owner.acquire(blocking=False)
    owner.release()


@pytest.mark.parametrize("operation", ["download", "processing"])
def test_historical_retry_uses_the_same_conflict_reservation(tmp_path, operation):
    from kkrunner import MemoryRunStore
    from kkrunner.runs import DuplicateSubmissionError, FailurePhase

    disk, memory = RunStore(tmp_path / "runs"), MemoryRunStore()
    manager = RunManager(disk, conflict_stores=(memory,))
    other = RunManager(memory, conflict_stores=(disk,))
    path = tmp_path / "out"
    path.write_text("answer")
    manifest = FileManifest(outputs=OutputFiles((FileEntry(str(path)),), stdout_index=0))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, files=manifest,
                                processing_required=operation == "processing"))
    failed = save_snapshot(
        record,
        state=RunState.FINISHED,
        return_code=0,
        file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.POSTPROCESSING if operation == "processing" else FailurePhase.DOWNLOAD,
        execution=record.execution.submitted("receipt"),
        files=capture_result_files(record.files) if operation == "processing" else record.files.with_outputs(record.files.outputs.freeze()),
    )
    active = other.reserve(RunRecord.new(store=other.store, directory=tmp_path, files=manifest))
    # A live conflicting reservation must not be recovered away.
    with memory.observation_lock(active):
        with pytest.raises(DuplicateSubmissionError):
            if operation == "processing":
                manager.retry_postprocessing(failed, lambda outcome: pytest.fail("parser started"))
            else:
                manager.collect_files(failed)
        assert disk.get(failed.id) == failed
    save_snapshot(active, state=RunState.FAILED, file_state=RunFileState.DONE)
    if operation == "processing":
        assert manager.retry_postprocessing(failed, lambda outcome: "parsed") == "parsed"
    else:
        assert manager.collect_files(failed).file_state == RunFileState.DONE


def test_uncertain_submission_preserves_application_files(tmp_path, monkeypatch):
    run, manager = _tracked_test_run(tmp_path, monkeypatch)
    path = tmp_path / "application-input"
    path.write_text("input")

    def accepted_but_reply_lost(*args, **kwargs):
        from kkrunner.backends.contracts import ObservationUnavailable
        raise ObservationUnavailable("lost reply", backend_id="native-1")

    monkeypatch.setattr(run, "_submit_native", accepted_but_reply_lost)
    with pytest.raises(OSError, match="lost reply"):
        run.submit()
    assert manager.store.get(run.id).state == RunState.UNKNOWN
    run.close()
    assert path.read_text() == "input"


@pytest.mark.parametrize("failure", ["prepare_record", "persist"])
def test_completion_failure_preserves_evidence(tmp_path, monkeypatch, failure):
    run, manager = _tracked_test_run(tmp_path, monkeypatch)
    record = manager.reserve(run.record)
    run._record = record
    path = tmp_path / "out"
    path.write_text("answer")
    manifest = FileManifest(outputs=OutputFiles((FileEntry(str(path)),), stdout_index=0))

    def fail(*args, **kwargs):
        raise OSError("history unavailable")

    if failure == "prepare_record":
        from kkrunner.runs import records
        monkeypatch.setattr(records, "_changed_record", fail)
    else:
        monkeypatch.setattr(manager.store, "update", fail)
    with pytest.raises(OSError, match="history unavailable"):
        run._set_file_state(files=manifest, file_state=RunFileState.DONE)
    assert path.read_text() == "answer"


def test_file_state_publication_does_not_create_application_exception(tmp_path, monkeypatch):
    from kkrunner.execution import FailurePhase

    run, manager = _tracked_test_run(tmp_path, monkeypatch)
    run._record = manager.reserve(run.record)
    with manager.store.observation_lock(run.record):
        committed = run._set_file_state(
            RunFileState.FAILED, file_failure_phase=FailurePhase.PREPROCESSING,
            file_message="recorded failure",
        )
    assert committed is run.record
    assert committed == manager.store.get(run.id)
    assert committed.file_state == RunFileState.FAILED
    assert run.exception is None


@pytest.mark.parametrize("operation", ["files", "native", "submission"])
@pytest.mark.parametrize("committed", [False, True])
def test_uncertain_progress_write_resolves_record_and_raises(tmp_path, monkeypatch, operation, committed):
    run, manager = _tracked_test_run(tmp_path, monkeypatch)
    record = manager.reserve(run.record)
    if operation == "files":
        record = save_snapshot(record, state=RunState.FINISHED,
                               file_state=RunFileState.DISCOVERING)
        publish = lambda: run._set_file_state(RunFileState.COLLECTING)
        expected = RunState.FINISHED, RunFileState.COLLECTING
    elif operation == "native":
        record = record.begin_submission()
        publish = lambda: run._record_native(ExecutionStatus(RunState.RUNNING), backend_id="job")
        expected = RunState.RUNNING, RunFileState.WAITING
    else:
        publish = run._begin_native_submission
        expected = RunState.SUBMITTING, RunFileState.WAITING
    run._record = record
    update = manager.store.update
    failure = OSError("progress write uncertain")

    def interrupted(*args, **kwargs):
        if committed:
            update(*args, **kwargs)
        raise failure

    monkeypatch.setattr(manager.store, "update", interrupted)
    with manager.store.observation_lock(record):
        with pytest.raises(OSError) as caught:
            publish()
        assert caught.value is failure
        assert run.record == manager.store.get(run.id)
        assert (run.state, run.file_state) == (expected if committed else (record.state, record.file_state))
        if operation == "native":
            assert run.backend_id == ("job" if committed else None)
        assert run.exception is None


@pytest.mark.parametrize("tracked", [False, True])
def test_completion_publishes_owned_manifest_once_and_retains_native_progress(tmp_path, monkeypatch, tracked):
    from kkrunner import ExecutionSpec

    if tracked:
        run, manager = _tracked_test_run(tmp_path, monkeypatch)
        record = manager.reserve(run.record)
        record = save_snapshot(record, state=RunState.FINISHED,
                               file_state=RunFileState.DISCOVERING)
    else:
        run = configured_run(execution_configuration(), 
            ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path)),
        )
        record = run.record.update_native(ExecutionStatus(RunState.FINISHED))
    run._record = record
    path = tmp_path / "out"
    path.write_text("answer")
    manifest = FileManifest(outputs=OutputFiles((FileEntry(str(path)),), stdout_index=0))
    calls = []
    from kkrunner.runs import records

    change = records._changed_record

    def counted(record, **fields):
        calls.append(fields.get("files"))
        return change(record, **fields)

    run._record_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    if tracked:
        manager.store.reassign_project(record.id, "new-project", expected_project_id=None)
    monkeypatch.setattr(records, "_changed_record", counted)
    if tracked:
        with manager.store.observation_lock(record):
            run._set_file_state(files=manifest, file_state=RunFileState.DONE)
        assert manager.store.get(record.id) == run.record
        assert run.record.project_id == "new-project"
    else:
        run._set_file_state(files=manifest, file_state=RunFileState.DONE)
    assert run.exception is None
    assert len(calls) == 1 and calls[0] is manifest
    assert run.record.files.outputs.stdout.local_path == str(path)
    assert run.record.return_code == 0
    assert run.file_state == RunFileState.DONE


@pytest.mark.parametrize("message", [None, "first failure"])
@pytest.mark.parametrize("launch_failed", [False, True])
def test_completion_uses_first_failed_file_diagnostic(tmp_path, message, launch_failed):
    from kkrunner.execution import FailurePhase
    from kkrunner.runs.processing import finish_files

    files = FileManifest(outputs=OutputFiles((
        FileEntry(str(tmp_path / "first"), availability_state="failed", availability_message=message),
        FileEntry(str(tmp_path / "second"), availability_state="failed", availability_message="later failure"),
        FileEntry(str(tmp_path / "pending"), availability_state="pending"),
        FileEntry(str(tmp_path / "observed"), availability_state="available"),
    )).freeze())
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, files=files))
    status = (ExecutionStatus(RunState.FAILED, failure_phase=FailurePhase.LAUNCH)
              if launch_failed else ExecutionStatus(RunState.FINISHED, return_code=0))
    observed = record.update_native(status).update_files(file_state=RunFileState.COLLECTING)
    with manager.store.observation_lock(observed):
        confirmed, error = finish_files(observed)
    assert confirmed == manager.store.get(record.id)
    assert confirmed.file_state is RunFileState.FAILED
    assert confirmed.file_failure_phase is FailurePhase.FILES
    assert confirmed.file_message == (message or "File collection failed")
    assert str(error) == confirmed.file_message
    first, second, pending, available = ordinary_outputs(confirmed.files.outputs)
    assert (first.availability_state, first.availability_message) == ("failed", message)
    assert (second.availability_state, second.availability_message) == ("failed", "later failure")
    assert pending.availability_state == ("skipped" if launch_failed else "failed")
    assert pending.availability_message == (None if launch_failed else confirmed.file_message)
    assert available.availability_state == "available"
    assert confirmed.files.outputs.captured_at is None


def test_successful_completion_does_not_reclassify_files(tmp_path, monkeypatch):
    from kkrunner.runs.processing import collection_fields

    run, manager = _tracked_test_run(tmp_path, monkeypatch)
    record = manager.reserve(run.record)
    run._record = record
    files = FileManifest(outputs=OutputFiles((FileEntry(str(tmp_path / "out"), availability_state="skipped"),), stdout_index=0))
    files = capture_result_files(files)
    from dataclasses import replace
    observed = replace(record, state=RunState.FINISHED, return_code=0,
                       files=files, file_state=RunFileState.COLLECTING)
    fields = collection_fields(observed)
    assert fields["file_state"] is RunFileState.DONE

    with manager.store.observation_lock(record):
        run._set_file_state(**fields)
    assert run.exception is None
    assert manager.store.get(record.id).file_state is RunFileState.DONE


@pytest.mark.parametrize("historical_input", [False, True])
def test_historical_retrieval_cannot_write_into_active_run(tmp_path, monkeypatch, historical_input):
    from kkrunner.runs import DuplicateSubmissionError
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget
    from kkrunner.files import transport as file_transport

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    path = local / "data"
    source = remote / "data"
    source.write_text("historical")
    monkeypatch.setattr(file_transport, "get_files",
                        lambda *a, **k: pytest.fail("Conflicting or already available files must not be downloaded"))
    client = execution_configuration(target=SshTarget("loopback"))
    manager = RunManager(RunStore(tmp_path / "runs"))
    use_test_native(monkeypatch, client)
    entry = FileEntry(str(path), str(source))
    manifest = FileManifest(
        inputs=(entry,) if historical_input else (),
        outputs=named_outputs(stdout=None if historical_input else entry),
        mapping=FileMapping(str(local), str(remote)),
    )
    historical = manager.store.save(RunRecord.new(store=manager.store,
        directory=local, remote_directory=remote, target=client.target,
        backend=client.backend, files=manifest,
    ))
    historical = save_snapshot(
        historical,
        state=RunState.FAILED,
        execution=historical.execution.submitted("historical"),
        file_state=RunFileState.DONE,
    )
    active = RunRecord.new(store=manager.store, directory=local, files=FileManifest(inputs=(FileEntry(str(path)),)))
    with manager.store.observation_lock(active):
        manager.reserve(active)
        with pytest.raises(DuplicateSubmissionError):
            manager.retrieve_result_files(historical)
        assert not path.exists()
        assert not tuple(local.iterdir())
        path.write_text("already available")
        assert manager.retrieve_result_files(historical) == historical
    assert path.read_text() == "already available"


@pytest.mark.parametrize("backend", ("direct", "psij"))
def test_receipt_reconciliation_does_not_create_client_for_backend_without_receipts(tmp_path, monkeypatch, backend):
    from kkrunner.backends.config import BackendConfig

    manager = RunManager(RunStore(tmp_path / "runs"))

    def unexpected(*args, **kwargs):
        pytest.fail("No backend receipt exists to acknowledge")

    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", unexpected)
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, backend=BackendConfig(backend)))
    record = save_snapshot(record, state=RunState.RUNNING,
                                execution=record.execution.submitted("native-job"))
    record = manager.collect_files(record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)))
    assert manager.reconcile_acknowledgements(record) is False
    assert manager.store.get(record.id) == record


def test_submission_acknowledgement_is_reconciled_explicitly(tmp_path, monkeypatch):
    manager = RunManager(RunStore(tmp_path / "runs"))
    client = execution_configuration(SupervisedBackend)
    use_test_native(monkeypatch, client)
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, target=client.target, backend=client.backend,
        submission_key="b" * 32,
    ))
    record = save_snapshot(record, state=RunState.QUEUED,
                                execution=record.execution.submitted("receipt"))
    monkeypatch.setattr(client, "status", Mock(side_effect=lambda *runs: (ExecutionStatus(RunState.RUNNING),)), raising=False)
    attempts = []

    def acknowledge(execution):
        assert execution.backend_id == record.execution.backend_id
        attempts.append(execution.submission_key)
        if len(attempts) == 1:
            raise CalledProcessError(255, ["ssh"])

    monkeypatch.setattr(client, "acknowledge_submission", acknowledge, raising=False)
    (running,) = manager.refresh((record,))
    assert running.state == RunState.RUNNING
    assert manager.refresh((running,))[0].state == RunState.RUNNING
    assert attempts == []
    manager.reconcile_acknowledgements(record)
    manager.reconcile_acknowledgements(record)
    assert attempts == [record.execution.submission_key] * 2


def test_refresh_of_old_snapshot_does_not_repeat_result_ack(tmp_path, monkeypatch):
    manager = RunManager(RunStore(tmp_path / "runs"))
    client = execution_configuration(SupervisedBackend)
    use_test_native(monkeypatch, client)
    calls = []

    def acknowledge(execution):
        calls.append(execution.backend_id)

    monkeypatch.setattr(client, "acknowledge", acknowledge, raising=False)
    stale = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, target=client.target, backend=client.backend))
    stale = save_snapshot(stale, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                               execution=stale.execution.submitted("receipt"))
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    monkeypatch.setattr(client, "status", Mock(return_value=(status,)), raising=False)
    finished, = manager.refresh((stale,))
    assert finished.file_state == RunFileState.DONE
    assert manager.refresh((stale,)) == (finished,)
    assert calls == ["receipt"]


@pytest.mark.parametrize("state", [RunState.NEW, RunState.SUBMITTING, RunState.QUEUED, RunState.RUNNING, RunState.UNKNOWN])
def test_collect_rejects_nonterminal_record_without_mutation(tmp_path, state):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    record = record.update_native(ExecutionStatus(state))
    with pytest.raises(ValueError, match="confirmed exit"):
        manager.collect_files(record)
    assert manager.store.get(record.id) == record


def test_collection_requires_confirmed_publication(tmp_path, monkeypatch):
    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "out"
    output.write_text("result")
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, files=FileManifest(outputs=OutputFiles((FileEntry(output),), stdout_index=0)),
    ))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING)

    def unexpected(*args, **kwargs):
        pytest.fail("No backend status request is needed for supplied terminal facts")

    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", unexpected)
    pending = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0, output_pending=True))
    assert pending.state == RunState.FINISHED
    assert pending.file_state == RunFileState.WAITING
    assert pending.files.outputs.captured_at is None
    with pytest.raises(ValueError, match="not been confirmed ready"):
        manager.collect_files(pending)
    completed = manager.collect_files(pending.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)))
    assert completed.file_state == RunFileState.DONE
    _path, _version = next(iter(completed.files.outputs.versions_by_path().items()))
    assert _version.is_current(_path)
    assert manager.collect_files(completed) == completed


@pytest.mark.parametrize("captured", [("stdout",), ("stderr",), ("stdout", "stderr"), ()])
@pytest.mark.parametrize("layout", ["separate", "merged", "none"])
def test_captured_outcome_only_exposes_named_streams_from_this_run(tmp_path, captured, layout):
    from kkrunner.files.versions import FileVersion
    from kkrunner.runs.processing import captured_outcome

    stdout, stderr, other = (tmp_path / name for name in ("stdout", "stderr", "result.dat"))
    for path in (stdout, stderr, other):
        path.write_text(path.name)
    def stream(path):
        return FileEntry(path, version=FileVersion.capture(path) if path.name in captured else None)

    files = FileManifest(
        outputs=named_outputs((FileEntry(other, version=FileVersion.capture(other)),),
                            captured_at="2026-11-29T21:00:00+00:00", stdout=None if layout == "none" else stream(stdout), stderr=None if layout == "none" else stream(stdout if layout == "merged" else stderr), materialized=True),
    )
    outcome = captured_outcome(RunRecord.new(directory=tmp_path, files=files).update_native(
        ExecutionStatus(RunState.FINISHED, return_code=0),
    ))
    assert outcome.files is files
    assert outcome.output_file == (str(stdout) if layout != "none" and "stdout" in captured else None)
    error_path = stdout if layout == "merged" else stderr
    assert outcome.error_file == (str(error_path) if layout != "none" and error_path.name in captured else None)
    assert outcome.return_code == 0


def test_submission_error_after_terminal_evidence_cannot_rewrite_native_result(tmp_path, monkeypatch):
    run, manager = _tracked_test_run(tmp_path, monkeypatch)

    def failed_reply(*args, **kwargs):
        run._record_native(ExecutionStatus(RunState.FINISHED, return_code=0), backend_id="native-1")
        raise ConnectionError("reply lost after confirmed exit")

    monkeypatch.setattr(run, "_submit_native", failed_reply)
    with pytest.raises(ConnectionError, match="reply lost"):
        run.submit()
    saved = manager.store.get(run.id)
    assert saved.state == run.state == RunState.FINISHED
    assert saved.return_code == run.record.return_code == 0
    assert saved.execution.backend_id == run.backend_id == "native-1"


@pytest.mark.parametrize("receipt_status", [{"state": "running"}, None, {"state": "invalid"}])
def test_recovered_identity_and_manifest_are_visible_on_existing_run(tmp_path, monkeypatch, receipt_status):
    from kkrunner import ExecutionSpec

    manager = RunManager(RunStore(tmp_path / "runs"))
    client = execution_configuration(SupervisedBackend)
    run = configured_run(client,
        ExecutionSpec(("instant",), file_plan=FilePlan(directory=tmp_path)),
        tracked=manager,
    )

    def lost_reply(*args, **kwargs):
        raise ConnectionError("reply lost")

    monkeypatch.setattr(run, "_submit_native", lost_reply)
    with pytest.raises(ConnectionError):
        run.submit()
    before = manager.store.get(run.id)
    assert before.state == RunState.SUBMITTING
    assert before.execution.backend_id is None
    calls = []

    def invoke(self, operation, *args, **kwargs):
        calls.append(operation.method)
        if operation.method == "recover":
            assert args[0] == before.execution.submission_key
            return {"remote_id": "recovered", "status": receipt_status}
        saved = manager.store.get(run.id)
        assert saved.execution == before.execution.submitted("recovered")
        assert saved.files == before.files
        if operation.method == "acknowledge_submission":
            assert args == (before.execution.submission_key,)
            assert saved.state == (RunState.RUNNING if receipt_status == {"state": "running"}
                                   else RunState.SUBMITTING)
            return True
        if operation.method == "status":
            assert args == (["recovered"],)
            assert saved.state == RunState.SUBMITTING
            return [{"state": "running"}]
        assert operation.method == "cancel"
        assert args == ("recovered",)
        return {"state": "cancelled"}

    monkeypatch.setattr(type(client.target), "call", invoke)
    if receipt_status == {"state": "invalid"}:
        with pytest.raises(ValueError):
            run.refresh()
        assert calls == ["recover", "acknowledge_submission"]
        assert manager.store.get(run.id).state == RunState.SUBMITTING
        assert manager.store.get(run.id).execution.backend_id == "recovered"
    assert run.refresh() == RunState.RUNNING
    assert calls == ["recover", "acknowledge_submission"] + (
        ["status"] if receipt_status != {"state": "running"} else []
    )
    assert run.backend_id == "recovered"
    assert run.record == manager.store.get(run.id)
    run.cancel()
    assert calls[-1] == "cancel"
    assert run.state == RunState.CANCELLED


def test_live_tracked_cancel_does_not_reclaim_owned_files(tmp_path, monkeypatch):
    import asyncio

    run, manager = _tracked_test_run(tmp_path, monkeypatch,
                                     process_result=lambda _: pytest.fail("Cancelled run must not be processed"))

    def submit(*args, **kwargs):
        return "native-1", ExecutionStatus(RunState.RUNNING), None

    @live_cancel
    async def cancel(record):
        assert record.execution.backend_id == "native-1"
        return ExecutionStatus(RunState.CANCELLED, return_code=-15)

    async def observe(*args, **kwargs):
        status = await asyncio.wait_for(asyncio.to_thread(run.cancel), 5)
        assert status.state == RunState.CANCELLED
        saved = manager.store.get(run.id)
        assert saved.state == RunState.CANCELLED
        assert run._observation_lock is not None
        return status, None, None

    def unexpected(*args, **kwargs):
        pytest.fail("The live Run already owns file completion")

    monkeypatch.setattr(run, "_submit_native", submit)
    monkeypatch.setattr(run, "_cancel_native", cancel)
    monkeypatch.setattr(run, "_observe_native", observe)
    monkeypatch.setattr(run_observation, "apply_file_observation", unexpected)

    assert run.run().state == RunState.CANCELLED
    saved = manager.store.get(run.id)
    assert saved.file_state == RunFileState.DONE
    assert run._observation_lock is None


@pytest.mark.parametrize("fail_publication", [False, True])
def test_tracked_cancel_shares_result_until_file_observation_is_published(tmp_path, monkeypatch, fail_publication):
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from tests.test_cancellation import _join_cancel

    run, manager = _tracked_test_run(tmp_path, monkeypatch)

    def submit(*args, **kwargs):
        return "native-1", ExecutionStatus(RunState.RUNNING), None

    monkeypatch.setattr(run, "_submit_native", submit)
    run.submit()

    calls = []
    original = run_observation.apply_file_observation
    entered, release = Event(), Event()

    def publish(record):
        assert record.state == manager.store.get(run.id).state == RunState.CANCELLED
        assert not run._cancel_future.done()
        calls.append(record.id)
        entered.set()
        assert release.wait(5)
        if fail_publication:
            raise OSError("file publication failed")
        return original(record)

    @live_cancel
    async def cancel(record):
        assert record.execution.backend_id == "native-1"
        return ExecutionStatus(RunState.CANCELLED, return_code=-15)

    monkeypatch.setattr(run_observation, "apply_file_observation", publish)
    monkeypatch.setattr(run, "_cancel_native", cancel)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(run.cancel)
        try:
            assert entered.wait(5)
            second = _join_cancel(pool, run, monkeypatch)
            assert not first.done()
            assert not second.done()
        finally:
            release.set()
        for request in (first, second):
            if fail_publication:
                with pytest.raises(OSError, match="file publication failed"):
                    request.result(timeout=5)
            else:
                assert request.result(timeout=5).state == RunState.CANCELLED
    if not fail_publication:
        assert run.record == manager.store.get(run.id)
    assert calls == [run.id]
    assert run.state == RunState.CANCELLED


@pytest.mark.parametrize("evidence, expected", [
    ("uncaptured", False), ("uncaptured_missing", False), ("captured_without_input", False),
    ("captured_current", True), ("captured_changed", False), ("unrelated_version", False),
    ("duplicate_changed_first", False), ("duplicate_current_first", True),
])
def test_captured_outcome_input_uses_only_applicable_evidence(tmp_path, evidence, expected):
    from kkrunner.files import FileVersion
    from kkrunner.runs.processing import captured_outcome

    source = tmp_path / "input.dat"
    source.write_bytes(b"input")
    entries = ()
    captured = None if evidence.startswith("uncaptured") else "2026-11-30T00:00:00+00:00"
    if evidence in ("captured_current", "captured_changed"):
        sub = tmp_path / "sub"
        sub.mkdir()
        entries = (FileEntry(sub / ".." / source.name, version=FileVersion.capture(source, require_digest=True)),)
    elif evidence == "unrelated_version":
        other = tmp_path / "other.dat"
        other.write_bytes(b"input")
        entries = (FileEntry(other, version=FileVersion.capture(other, require_digest=True)),)
    if evidence.startswith("duplicate_"):
        first = FileVersion.capture(source, require_digest=True)
        source.write_bytes(b"new input")
        second = FileVersion.capture(source, require_digest=True)
        versions = (first, second) if evidence == "duplicate_changed_first" else (second, first)
        entries = tuple(FileEntry(source, version=v) for v in versions)
    if evidence == "captured_changed":
        source.write_bytes(b"changed input")
    elif evidence == "uncaptured_missing":
        source.unlink()
    inputs = (FileEntry(source),) if captured is None else entries
    files = FileManifest(input_path=source, inputs=inputs, inputs_materialized=captured is not None,
                         outputs=OutputFiles(captured_at=captured, materialized=True) if captured is not None else OutputFiles())
    outcome = captured_outcome(RunRecord.new(directory=tmp_path, files=files).update_native(
        ExecutionStatus(RunState.FINISHED, return_code=0),
    ))
    from kkrunner.files.versions import current_input_file

    assert outcome.input_file == current_input_file(files) == (str(source) if expected else None)


@pytest.mark.parametrize("change", ["none", "root_missing", "member_symlink", "file_changed"])
def test_captured_directory_input_uses_common_directory_observation(tmp_path, monkeypatch, change):
    from kkrunner.files import FileVersion
    from kkrunner.files import versions
    from kkrunner.runs.processing import captured_outcome

    root = tmp_path / "input"
    child = root / "child"
    child.mkdir(parents=True)
    source = child / "data"
    source.write_text("original")
    unrelated = tmp_path / "input-sibling"
    unrelated.mkdir()
    files = FileManifest(
        input_path=root,
        inputs_materialized=True, inputs=(
            FileEntry(root, kind="directory", availability_state="available"),
            FileEntry(child, kind="directory", availability_state="available"),
            FileEntry(source, version=FileVersion.capture(source)),
            FileEntry(unrelated, kind="directory", availability_state="available"),
        ),
    )
    unrelated.rmdir()
    if change == "root_missing":
        root.rename(tmp_path / "moved")
    elif change == "member_symlink":
        moved = tmp_path / "moved"
        child.rename(moved)
        child.symlink_to(moved, target_is_directory=True)
    elif change == "file_changed":
        source.write_text("changed")

    checked = []
    observe = versions.directory_state

    def counted(path):
        checked.append(path)
        return observe(path)

    monkeypatch.setattr(versions, "directory_state", counted)
    outcome = captured_outcome(RunRecord.new(directory=tmp_path, files=files).update_native(
        ExecutionStatus(RunState.FINISHED, return_code=0),
    ))
    assert outcome.input_file == (str(root) if change == "none" else None)
    assert checked == ([str(root)] if change == "root_missing" else [str(root), str(child)])


@pytest.mark.parametrize("processing_required", [False, True])
def test_collection_classifies_new_progress_without_replacing_committed_record(tmp_path, processing_required):
    from kkrunner.runs.processing import collection_fields
    from kkrunner.runs.records import RunRecord

    record = RunRecord.new(
        directory=tmp_path, processing_required=processing_required,
        files=FileManifest(outputs=OutputFiles((FileEntry(str(tmp_path / "out"), availability_state="pending"),), stdout_index=0)),
    ).update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    record = record.update_files(files=record.files.with_outputs(record.files.outputs.freeze()), file_state=RunFileState.COLLECTING)
    captured = capture_result_files(record.files.with_outputs(record.files.outputs.publish_results(pending=("skipped", None))))
    fields = collection_fields(record, files=captured)
    assert fields["files"] == captured
    assert fields["file_state"] is (RunFileState.READY if processing_required else RunFileState.DONE)
    assert record.file_state is RunFileState.COLLECTING
    assert record.files.outputs.captured_at is None


@pytest.mark.parametrize("publish_error", [False, True])
@pytest.mark.parametrize("observe_error", [False, True])
def test_settlement_resolves_unconfirmed_publication_before_release(tmp_path, monkeypatch, publish_error, observe_error):
    from kkrunner.runs import run as run_module

    run, manager = _tracked_test_run(
        tmp_path, monkeypatch, process_result=None if publish_error else lambda _: pytest.fail("No parser attached"),
    )
    record = manager.reserve(run.record)
    run._process_result = None
    run._record = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.COLLECTING,
        execution=record.execution.submitted("native"),
        files=record.files.with_outputs(record.files.outputs.freeze()),
    )
    run._claim_observation()
    owner = manager.store.observation_lock(record)
    failure = OSError("publication uncertain")
    ack_error = ValueError("acknowledgement failed")
    acknowledged, notified = [], []
    observation_failure = OSError("output replay failed")
    if observe_error:
        run.add_output_listener(lambda *_: None)

        def fail_observation(**kwargs):
            raise observation_failure

        monkeypatch.setattr(run, "_execute_native", fail_observation)

    if publish_error:
        original = RunRecord.update_files

        def publish(record, **fields):
            # The store may have committed even though the caller sees an error.
            original(record, **fields)
            raise failure

        monkeypatch.setattr(RunRecord, "update_files", publish)

    def acknowledge(current, **kwargs):
        assert current == manager.store.get(run.id)
        assert owner.acquire(blocking=False)
        owner.release()
        acknowledged.append(current)
        raise ack_error

    def notify(result):
        assert owner.acquire(blocking=False)
        owner.release()
        notified.append(result)

    monkeypatch.setattr(run_module, "acknowledge_receipts", acknowledge)
    run.callback = notify
    run._finish()

    assert run.result is None
    assert run.record == manager.store.get(run.id)
    assert run.file_state == (RunFileState.DONE if publish_error else RunFileState.READY)
    assert run.exception is (failure if publish_error else observation_failure if observe_error else ack_error)
    assert acknowledged == ([] if publish_error else [run.record])
    assert notified == [run.result]


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("historical", [False, True])
@pytest.mark.parametrize("error_type", [OSError, KeyboardInterrupt])
def test_uncertain_discovery_checkpoint_stops_collection(tmp_path, monkeypatch, committed, historical, error_type):
    from kkrunner import ExecutionSpec
    from kkrunner.runs.records import RunRecord

    manager = RunManager(RunStore(tmp_path / "runs"))
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path)),
        tracked=manager, process_result=lambda _: pytest.fail("No processor before collection"),
    )
    if historical:
        record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True))
        record = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))

    failure = error_type("discovery checkpoint uncertain")
    original = RunRecord.update_files
    writes = []

    def publish(record, **fields):
        state = fields.get("file_state")
        if state == RunFileState.COLLECTING:
            writes.append(state)
            if committed:
                original(record, **fields)
            raise failure
        assert state != RunFileState.FAILED
        return original(record, **fields)

    def finalize(*args, **kwargs):
        pytest.fail("Collection cannot start before its checkpoint is confirmed")

    monkeypatch.setattr(RunRecord, "update_files", publish)
    monkeypatch.setattr(file_session_module, "collect_results", finalize)
    with pytest.raises(error_type) as caught:
        if historical:
            manager.collect_files(record)
        else:
            run.run()
    assert caught.value is failure
    saved = manager.store.get(record.id if historical else run.id)
    assert saved.file_state == (RunFileState.COLLECTING if committed else RunFileState.DISCOVERING)
    assert saved.files.outputs.captured_at is None
    assert writes == [RunFileState.COLLECTING]
    owner = manager.store.observation_lock(saved)
    assert owner.acquire(blocking=False)
    owner.release()
    if not historical:
        assert run.record == saved


@pytest.mark.parametrize("phase", [RunFileState.READY, RunFileState.POSTPROCESSING, RunFileState.POSTPROCESSED])
@pytest.mark.parametrize("committed", [False, True])
def test_uncertain_processing_publication_is_not_reclassified(tmp_path, monkeypatch, phase, committed):
    from kkrunner import ExecutionSpec
    from kkrunner.runs import run as run_module

    manager = RunManager(RunStore(tmp_path / "runs"))
    processed, acknowledged = [], []
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path)), tracked=manager,
        process_result=lambda outcome: processed.append(outcome) or "parsed",
    )
    failure = OSError("publication uncertain")
    from kkrunner.runs.records import RunRecord
    original = RunRecord.update_files

    def publish(record, **fields):
        if fields.get("file_state") == phase:
            if committed:
                original(record, **fields)
            raise failure
        return original(record, **fields)

    def acknowledge(record, *, submission=False, result=False, **kwargs):
        if result:
            from kkrunner.runs.files import receipt_ready_to_acknowledge

            assert receipt_ready_to_acknowledge(record)
            assert record.file_state == RunFileState.READY
            owner = manager.store.observation_lock(record)
            assert owner.acquire(blocking=False)
            owner.release()
            acknowledged.append(record)

    monkeypatch.setattr(RunRecord, "update_files", publish)
    monkeypatch.setattr(run_module, "acknowledge_receipts", acknowledge)
    with pytest.raises(OSError) as caught:
        run.run()
    assert caught.value is failure
    saved = manager.store.get(run.id)
    previous = {
        RunFileState.READY: RunFileState.COLLECTING,
        RunFileState.POSTPROCESSING: RunFileState.READY,
        RunFileState.POSTPROCESSED: RunFileState.POSTPROCESSING,
    }[phase]
    assert saved.file_state == (phase if committed else previous)
    assert (saved.files.outputs.captured_at is not None) == (committed or phase != RunFileState.READY)
    assert saved == run.record
    assert len(processed) == (1 if phase == RunFileState.POSTPROCESSED else 0)
    # The processor may have run, but no application result is confirmed.
    assert run.result is None
    # Only an unconfirmed collection publication prevents result ACK.
    assert len(acknowledged) == (0 if phase == RunFileState.READY else 1)
    if acknowledged:
        assert acknowledged[0].files == saved.files


@pytest.mark.parametrize("terminal", [False, True])
@pytest.mark.parametrize("observation_fails", [False, True])
def test_native_boundary_closes_streams_before_pending_or_incomplete_result(
    tmp_path, monkeypatch, terminal, observation_fails,
):
    from kkrunner.runs.base import ExecutionSpec
    from types import SimpleNamespace
    from kkrunner.runs.files import receipt_ready_to_acknowledge

    run = configured_run(execution_configuration(), ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path)))
    original = OSError("observation failed")
    close_error = OSError("stream close failed")
    closed = []

    def observe(**kwargs):
        status = (ExecutionStatus(RunState.FINISHED, return_code=0, output_pending=True)
                  if terminal else ExecutionStatus(RunState.UNKNOWN))
        run._record_native(status)
        if observation_fails:
            raise original

    def close():
        closed.append(True)
        raise close_error

    monkeypatch.setattr(run, "_execute_native", observe)
    run._finish(handles=(SimpleNamespace(close=close),))

    assert closed == [True]
    assert run.exception is (original if observation_fails else close_error)
    assert run.state == (RunState.FINISHED if terminal else RunState.UNKNOWN)
    assert run.file_state == (RunFileState.WAITING if terminal else RunFileState.NEW)
    assert run.record.is_active
    assert run.record.file_failure_phase is None
    assert run.record.file_message is None
    assert not receipt_ready_to_acknowledge(run.record)
    if terminal:
        assert run.record.files.outputs.captured_at is None
        run._record_native(ExecutionStatus(RunState.FINISHED, return_code=0))
        assert run.refresh() == RunState.FINISHED
        assert run.file_state == RunFileState.DONE
        assert run.record.files.outputs.captured_at is not None


@pytest.mark.parametrize("memory", [False, True])
def test_native_publication_does_not_require_file_ownership(tmp_path, monkeypatch, memory):
    from threading import get_ident
    from kkrunner import MemoryRunStore
    from kkrunner.execution import ExecutionStatus

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING)
    caller = get_ident()
    update = store.update
    writes = []

    def commit(*args, **kwargs):
        assert get_ident() == caller
        writes.append(args[0].id)
        return update(*args, **kwargs)

    monkeypatch.setattr(store, "update", commit)
    monkeypatch.setattr("kkrunner.support.client_loop._client_loop",
                        lambda *a, **k: pytest.fail("No collection or receipt operation is needed"))
    owner = store.observation_lock(record)
    assert owner.acquire(blocking=False)
    try:
        result = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0, output_pending=True))
        with pytest.raises(RuntimeError, match="live client"):
            manager.collect_files(result)
        assert writes == [record.id]
    finally:
        owner.release()
    assert result.state == RunState.FINISHED
    assert result.file_state == RunFileState.WAITING
    assert writes == [record.id]
    assert store.get(record.id) == result
    assert owner.acquire(blocking=False)
    owner.release()


@pytest.mark.parametrize("memory", [False, True])
def test_collect_files_without_pending_collection_never_enters_loop(tmp_path, monkeypatch, memory):
    from threading import get_ident
    from kkrunner import MemoryRunStore

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    current = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                            file_state=RunFileState.DONE, files=capture_result_files(record.files))
    owner = store.observation_lock(record)
    caller = get_ident()
    get = store.get
    reads = []

    def read(run_id):
        assert get_ident() == caller
        assert not owner.acquire(blocking=False)
        reads.append(run_id)
        return get(run_id)

    monkeypatch.setattr(store, "get", read)
    monkeypatch.setattr("kkrunner.support.client_loop._client_loop",
                        lambda *a, **k: pytest.fail("No collection or receipt operation needed"))
    assert manager.collect_files(record) == current
    assert reads == [record.id]
    assert owner.acquire(blocking=False)
    owner.release()


@pytest.mark.parametrize("historical", [False, True])
@pytest.mark.parametrize("returned", [False, True])
def test_interrupted_collection_keeps_confirmed_discovery_checkpoint(tmp_path, monkeypatch, historical, returned):
    """Without new progress, interruption must not attempt another publication."""
    from kkrunner import ExecutionSpec
    from kkrunner.runs.records import RunRecord

    manager = RunManager(RunStore(tmp_path / "runs"))
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path)),
        tracked=manager,
    )
    if historical:
        record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path))
        record = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))

    failure = KeyboardInterrupt("collection interrupted")
    update_files = RunRecord.update_files
    interrupted = False

    def interrupt(target, files, **kwargs):
        nonlocal interrupted
        interrupted = True
        if returned:
            return files, failure
        raise failure

    def publish(record, **fields):
        if interrupted:
            raise OSError("Unnecessary publication would mask the interruption")
        return update_files(record, **fields)

    monkeypatch.setattr(RunRecord, "update_files", publish)
    monkeypatch.setattr(file_session_module, "collect_results", interrupt)
    with pytest.raises(KeyboardInterrupt) as caught:
        if historical:
            manager.collect_files(record)
        else:
            run.run()
    assert caught.value is failure
    saved = manager.store.get(record.id if historical else run.id)
    assert saved.state == RunState.FINISHED
    assert saved.file_state == RunFileState.COLLECTING
    assert saved.files.outputs.captured_at is None
    assert saved.file_failure_phase is None
    owner = manager.store.observation_lock(saved)
    assert owner.acquire(blocking=False)
    owner.release()
    if not historical:
        assert run.record == saved


def test_unconfirmed_ownership_release_prevents_receipt_ack(tmp_path, monkeypatch):
    from kkrunner.runs import run as run_module

    run, manager = _tracked_test_run(tmp_path, monkeypatch)
    record = manager.reserve(run.record)
    run._record = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.COLLECTING,
        files=record.files.with_outputs(record.files.outputs.freeze()),
    )
    run._claim_observation()
    owner = run._observation_lock
    failure = OSError("ownership release failed")

    def fail_release():
        raise failure

    # A release failure is different from a completed release followed by an
    # ACK failure. A receipt must not be sent while ownership is uncertain.
    monkeypatch.setattr(run, "_release_observation", fail_release)
    monkeypatch.setattr(run_module, "acknowledge_receipts",
                        lambda *a, **k: pytest.fail("Ownership release was not confirmed"))
    notified = []
    run.callback = lambda result: notified.append((result, run.result, run.exception))
    try:
        run._finish()
        assert run.exception is failure
        assert run.result.return_code is None
        assert run.file_state == RunFileState.DONE
        assert notified == [(run.result, run.result, failure)]
        assert run.record == manager.store.get(run.id)
    finally:
        owner.release()


@pytest.mark.parametrize("historical", [False, True])
@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("stage", ["validate_collection", "discover_results", "collect_results"])
def test_collection_failure_with_uncertain_publication(tmp_path, monkeypatch, historical, committed, stage):
    from kkrunner import ExecutionSpec
    from kkrunner.execution import FailurePhase
    from kkrunner.runs.records import RunRecord

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "out"
    run = configured_run(execution_configuration(DirectBackend),
        ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path, output_file=output)),
        tracked=manager,
    )
    if historical:
        output.write_text("result")
        record = manager.store.save(RunRecord.new(
            store=manager.store, directory=tmp_path,
            files=FileManifest(outputs=named_outputs(stdout=FileEntry(output, availability_state="pending"))),
        ))
        record = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))

    failure = OSError("collection failed")
    uncertain = OSError("failure publication uncertain")
    update_files = RunRecord.update_files
    writes = []

    def fail(*args, **kwargs):
        raise failure

    def publish(record, **fields):
        if fields.get("file_state") == RunFileState.FAILED:
            writes.append(fields["file_message"])
            if committed:
                update_files(record, **fields)
            raise uncertain
        return update_files(record, **fields)

    monkeypatch.setattr(file_session_module, stage, fail)
    monkeypatch.setattr(RunRecord, "update_files", publish)
    with pytest.raises(OSError) as caught:
        if historical:
            manager.collect_files(record)
        else:
            run.run()
    assert caught.value is uncertain
    assert writes == [str(failure)]
    saved = manager.store.get(record.id if historical else run.id)
    assert saved.state == RunState.FINISHED
    checkpoint = RunFileState.COLLECTING if stage == "collect_results" else RunFileState.DISCOVERING
    assert saved.file_state == (RunFileState.FAILED if committed else checkpoint)
    if committed:
        assert saved.file_failure_phase == (FailurePhase.FILES if stage == "collect_results" else FailurePhase.DISCOVERY)
        entry = saved.files.outputs.stdout
        if stage == "collect_results":
            assert entry.availability_state == "available"
            assert entry.version is None
        else:
            assert entry.availability_state == "failed"
            assert entry.availability_message == str(failure)
        assert saved.files.outputs.captured_at is None
    if not historical:
        assert run.record == saved


def test_interrupted_stream_closure_does_not_invent_file_failure(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from kkrunner import ExecutionSpec

    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path)),
    )
    run._record_native(ExecutionStatus(RunState.FINISHED, return_code=0))

    def close():
        raise KeyboardInterrupt("stream closure interrupted")

    run._finish(handles=(SimpleNamespace(close=close),))
    assert isinstance(run.exception, KeyboardInterrupt)
    assert run.state == RunState.FINISHED
    assert run.file_state == RunFileState.DISCOVERING
    assert run.record.file_failure_phase is None


def test_unfinished_observation_does_not_expose_declared_files(tmp_path, monkeypatch):
    from kkrunner.runs.run import Run

    path = tmp_path / "out"
    path.write_text("unrelated output")
    record = RunRecord.new(directory=tmp_path, files=FileManifest(
        input_path=path, inputs=(FileEntry(path),),
        outputs=OutputFiles((FileEntry(path),), stdout_index=0),
    )).update_native(ExecutionStatus(RunState.RUNNING))
    run = Run(record=record)
    monkeypatch.setattr(run, "_execute_native", lambda **kwargs: None)
    run._finish()
    assert run.exception is None
    assert run.result.state == RunState.RUNNING
    assert run.result.files is None
    assert run.result.input_file is run.result.output_file is run.result.error_file is None


def test_collection_outcome_uses_confirmed_native_facts(tmp_path, monkeypatch):
    from dataclasses import FrozenInstanceError
    from kkrunner.runs.run import Run

    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    record = record.update_native(ExecutionStatus(RunState.FINISHED))
    original = RunRecord.update_files

    def publish(record, **fields):
        if fields["file_state"] == RunFileState.DONE:
            record = record.update_native(ExecutionStatus(RunState.CANCELLED, return_code=1))
        return original(record, **fields)

    monkeypatch.setattr(RunRecord, "update_files", publish)
    run = Run(manager=manager, record=record)
    run._claim_observation()
    run._finish()
    assert run.exception is None
    assert run.result.state == run.record.state == RunState.CANCELLED
    assert run.result.return_code == run.record.return_code == 1
    assert run.record == manager.store.get(run.id)
    with pytest.raises(FrozenInstanceError):
        run.result.return_code = 0


@pytest.mark.parametrize("historical", [False, True])
@pytest.mark.parametrize("cancel_at", [RunFileState.COLLECTING, RunFileState.READY])
def test_collection_consumes_native_facts_at_publication(tmp_path, monkeypatch, historical, cancel_at):
    from kkrunner.runs.records import RunRecord
    from kkrunner.runs.run import Run

    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True))
    record = record.update_native(ExecutionStatus(RunState.FINISHED))
    assert record.file_state == RunFileState.DISCOVERING
    writes = []
    update_files = RunRecord.update_files

    def publish(record, **fields):
        if fields.get("file_state") == cancel_at:
            record = record.update_native(ExecutionStatus(RunState.CANCELLED, return_code=1))
        confirmed = update_files(record, **fields)
        writes.append(confirmed.file_state)
        return confirmed

    monkeypatch.setattr(RunRecord, "update_files", publish)
    if historical:
        completed = manager.collect_files(record)
    else:
        run = Run(manager=manager, record=record,
                  process_result=lambda _: pytest.fail("Confirmed cancellation forbids processing"))
        run._claim_observation()
        run._finish()
        assert run.exception is None
        assert run.result.state == RunState.CANCELLED
        completed = run.record

    assert writes == [RunFileState.COLLECTING, RunFileState.DONE]
    assert completed == manager.store.get(record.id)
    assert completed.state == RunState.CANCELLED
    assert completed.return_code == 1
    assert completed.file_state == RunFileState.DONE
    assert completed.files.outputs.captured_at is not None
