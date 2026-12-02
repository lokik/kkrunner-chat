from kkrunner.runs.run import Run
from kkrunner import ExecutionSpec
from kkrunner.execution import FailurePhase
from kkrunner.runs import run as run_module
from kkrunner.targets import LocalTarget
from types import SimpleNamespace
from kkrunner import MemoryRunStore
from kkrunner.files import FileVersion
from tests._helpers import selected_outputs
from kkrunner.runs import observation as run_observation
from tests._helpers import named_outputs, ordinary_outputs
from tests._helpers import execution_configuration, configured_run

import kkrunner.client.file_session as file_session_module
from kkrunner.files import OutputFiles


from subprocess import CalledProcessError

from unittest.mock import AsyncMock, Mock

from tests._helpers import live_cancel

import pytest

from ._helpers import save_snapshot

from tests._helpers import capture_output_fixture
from kkrunner import RunFileState
from kkrunner.files import FileEntry, FileManifest
from kkrunner import RunState, RunStore
from kkrunner.execution import ExecutionStatus
from kkrunner.runs.manager import RunManager
from kkrunner.runs.records import RunRecord
from kkrunner.backends import DirectBackend, SupervisedBackend


@pytest.mark.parametrize("release_fails, ack_error", [(True, None), (False, OSError), (False, CalledProcessError)])
def test_history_acknowledges_terminal_receipt_after_commit_and_release(tmp_path, monkeypatch, release_fails, ack_error):
    manager = RunManager(RunStore(tmp_path / "runs"))
    client = execution_configuration(SupervisedBackend)
    store = manager.store
    record = store.save(RunRecord.new(store=store, directory=tmp_path, target=client.target,
        backend=client.backend, submission_key=None if ack_error is CalledProcessError else "b" * 32))
    record = record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="receipt")
    record = record.update_files(file_state=RunFileState.WAITING)
    record = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    lock = store.observation_lock
    failure = OSError("ownership release failed")
    calls = []

    def acknowledge(target, operation, identity):
        assert operation.method == "acknowledge" and identity == "receipt"
        saved = store.get(record.id)
        assert saved.file_state == RunFileState.DONE and saved.files.outputs.captured_at is not None
        owner = lock(record)
        assert owner.acquire(blocking=False)
        owner.release()
        calls.append(identity)
        if len(calls) == 1:
            raise ack_error(255, ["ssh"]) if ack_error is CalledProcessError else ack_error("temporarily disconnected")
        return len(calls) == 2

    if release_fails:
        class InterruptedRelease:
            def __init__(self, record):
                self.lock = lock(record)

            def acquire(self, *, blocking=True):
                return self.lock.acquire(blocking=blocking)

            def release(self):
                self.lock.release()
                raise failure

        monkeypatch.setattr(store, "observation_lock", InterruptedRelease)
    monkeypatch.setattr(type(client.target), "call", acknowledge)
    if release_fails:
        with pytest.raises(OSError) as exc:
            manager.collect_files(record)
        assert exc.value is failure
        assert not calls
    else:
        saved = manager.collect_files(record)
        assert calls == ["receipt"]
        assert manager.refresh() == ()
        assert calls == ["receipt"]
        monkeypatch.setattr(store, "runs", lambda *a, **k: pytest.fail("Selected receipt needs no history scan"))
        assert manager.reconcile_acknowledgements(saved.id)
        assert not manager.reconcile_acknowledgements(saved)
        assert calls == ["receipt"] * 3
    assert store.get(record.id).file_state == RunFileState.DONE


@pytest.mark.parametrize("retry, late_state", [(False, RunState.CANCELLED), (True, RunState.FAILED)])
def test_claimed_processing_retains_its_snapshot_when_native_facts_refine(tmp_path, retry, late_state):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True))
    ready = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.READY,
                          files=capture_output_fixture(record.files))
    attempts = []

    def process(outcome):
        claimed = manager.store.get(record.id)
        assert claimed.file_state == RunFileState.POSTPROCESSING
        assert outcome.state == RunState.FINISHED and outcome.return_code is None
        attempts.append(outcome)
        # Another observer already has more precise native evidence.
        claimed.update_native(ExecutionStatus(late_state, return_code=7, message="late native diagnostic"))
        return outcome

    if retry:
        completed, result = manager.retry_postprocessing(ready, process)
    else:
        delivered = Mock()
        run = Run(manager=manager, record=ready, process_result=process, callback=delivered)
        result = run.wait()
        completed, delivered_result = delivered.call_args.args
        assert delivered_result is result and delivered.call_count == 1 and run.exception is None
    assert attempts == [result]
    assert result.state == RunState.FINISHED and result.return_code is None
    saved = manager.store.get(record.id)
    assert completed == saved
    assert (saved.state, saved.return_code) == (late_state, 7)
    assert saved.message == "late native diagnostic"
    assert saved.file_state == RunFileState.POSTPROCESSED
    assert saved.files == ready.files


@pytest.mark.parametrize("stage", ["done", "discovering", "processed", "download_failed", "abandoned"])
def test_wait_uses_confirmed_history_without_backend(tmp_path, monkeypatch, stage):
    from kkrunner import ProcessingPending
    from kkrunner.backends.config import BackendConfig

    manager = RunManager(RunStore(tmp_path / "runs"))
    path = tmp_path / "out"
    path.write_text("confirmed result")
    processing = stage in ("discovering", "processed")
    stale = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path,
        processing_required=processing, backend=BackendConfig("retired") if stage == "discovering" else None,
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(path),), stdout_index=0))))
    stale = save_snapshot(stale, state=RunState.RUNNING, file_state=RunFileState.WAITING)
    record = (stale.update_native(ExecutionStatus(RunState.RUNNING), backend_id="existing") if stage == "abandoned"
              else stale.update_native(ExecutionStatus(RunState.FINISHED, return_code=0)))

    def unexpected(*args, **kwargs):
        pytest.fail("Confirmed local files need no native observation")

    open_call = LocalTarget.open_call
    async def replay(target, operation, *args, **kwargs):
        assert stage == "discovering" and operation.backend is None
        return await open_call(target, operation, *args, **kwargs)

    monkeypatch.setattr(LocalTarget, "open_call", replay)
    monkeypatch.setattr(LocalTarget, "call", unexpected)
    if stage in ("download_failed", "abandoned"):
        record = save_snapshot(record, file_state=RunFileState.FAILED,
            file_failure_phase=FailurePhase.DOWNLOAD if stage == "download_failed" else FailurePhase.FILES,
            file_message="test transfer failure")
    elif stage != "discovering":
        record = manager.collect_files(record)
        if stage == "processed":
            assert manager.refresh() == (record,)
            assert manager.refresh((stale, stale)) == (record, record)
            manager.retry_postprocessing(record, lambda _: "other observer")
            assert manager.refresh() == ()

    seen, notified = [], []
    def process(outcome):
        assert stage == "discovering" and outcome.return_code == 0
        assert path.read_text() == "confirmed result"
        return "parsed"

    run = manager.attach(stale, process_result=process if processing else None, callback=lambda _, result: notified.append(result),
        output_listener=(lambda text, kind: seen.append((text, kind))) if stage == "discovering" else None)
    if stage in ("download_failed", "abandoned"):
        with pytest.raises(RuntimeError, match="test transfer failure"):
            run.wait()
        assert notified == [None] and run.result is None
        assert run.state == record.state
    elif stage == "processed":
        with pytest.raises(ProcessingPending, match="Another observer processed"):
            run.wait()
    elif stage == "discovering":
        assert run.wait() == "parsed"
        assert notified == ["parsed"]
        assert seen == [("confirmed result", "out")]
        assert run.file_state == RunFileState.POSTPROCESSED
    else:
        result = run.run()
        assert (result.state, result.return_code) == (RunState.FINISHED, 0)
        assert notified == [result] and run.file_state == RunFileState.DONE
    assert run.record == manager.store.get(record.id)


def _tracked_test_run(tmp_path, monkeypatch, *, process_result=None, output_file=None):
    """Use real Run/file collection, intercepting only the native submit boundary."""
    client = execution_configuration(SupervisedBackend)
    original = type(client.target).call

    def call(target, operation, *args, **kwargs):
        if operation.method == "acknowledge":
            return False
        return original(target, operation, *args, **kwargs)

    monkeypatch.setattr(type(client.target), "call", call)
    manager = RunManager(RunStore(tmp_path / "runs"))
    run = configured_run(client, ExecutionSpec.from_declarations(("instant",),directory=tmp_path, output_file=output_file), tracked=manager,
        process_result=process_result,
    )
    return run, manager


@pytest.mark.parametrize("reply, identity, terminal", [
    ({"state": "running"}, None, False),
    ({"state": "invalid", "remote_id": "native-1"}, "native-1", False),
    (None, "native-1", True),
    ("observe", "native-1", False),
])
def test_uncertain_submission_preserves_confirmed_facts_and_application_files(tmp_path, monkeypatch, reply, identity, terminal):
    from kkrunner.backends.contracts import ObservationUnavailable, SubmissionNotStarted
    from kkrunner import Run, ExecutionSpec
    from kkrunner.files import FileSpec

    import asyncio
    observing = reply == "observe"
    processed, notified = [], []
    manager = RunManager(RunStore(tmp_path / "runs"))
    path = tmp_path / "application-input"
    path.write_text("input")
    run = Run.create(ExecutionSpec.from_declarations(("unused",),
        directory=tmp_path, input_files=(FileSpec(path.name),),
    ), tracked=manager, backend=SupervisedBackend, detached=True,
        metadata={"test": {"task": "DOS", "dataset": "case"}},
        process_result=processed.append if observing else None,
        callback=(lambda _, result: notified.append(result)) if observing else None)
    reserved = []

    def call(target, operation, request):
        assert operation.method == "submit"
        saved = manager.store.get(run.id)
        assert saved.state == RunState.SUBMITTING
        assert request["submission_key"] == saved.execution.submission_key
        assert request["submission_key"]
        assert saved.metadata["test"]["task"] == "DOS"
        assert saved.execution.directory.local == str(tmp_path.resolve())
        reserved.append(saved)
        if terminal:
            run._record_native(ExecutionStatus(RunState.FINISHED, return_code=0), backend_id=identity)
            raise ConnectionError("reply lost after confirmed exit")
        return {"state": "running", "remote_id": identity} if observing else reply

    if observing:
        from kkrunner.backends.contracts import confirm_submission
        from types import SimpleNamespace
        def submit(record, request, **kwargs):
            native_id, status = confirm_submission(call(record.execution.target, SimpleNamespace(method="submit"), request))
            return native_id, status, None

        async def observe(*args, **kwargs):
            saved = manager.store.get(run.id)
            assert saved.execution.backend_id == identity and saved.state == run.state == RunState.RUNNING
            assert saved.file_state == RunFileState.WAITING
            raise asyncio.CancelledError("observation interrupted")

        monkeypatch.setattr(run, "_submit_native", submit)
        monkeypatch.setattr("kkrunner.client.backend_execution.follow_native", observe)
        with pytest.raises(asyncio.CancelledError):
            run.run()
        assert notified == [None] and not processed
        assert run.record.failure_phase is None
        with manager.store.observation_lock(run.record):
            pass
    else:
        monkeypatch.setattr(LocalTarget, "call", call)
        with pytest.raises(ConnectionError if terminal else ObservationUnavailable):
            run.submit()
    saved = manager.store.get(run.id)
    assert saved == run.record
    assert saved.execution == (reserved[0].execution.submitted(identity) if identity else reserved[0].execution)
    assert saved.files == reserved[0].files
    assert saved.state == (RunState.FINISHED if terminal else RunState.UNKNOWN if identity else RunState.SUBMITTING)
    assert saved.metadata == reserved[0].metadata
    assert saved.return_code == (0 if terminal else None)
    if identity is None:
        with pytest.raises(SubmissionNotStarted, match="observation-only"):
            run.submit()
        assert len(reserved) == 1
        with pytest.raises(RuntimeError, match="No execution reference"):
            run.cancel()
        calls = []

        def recover(target, operation, *args, **kwargs):
            calls.append(operation.method)
            if operation.method == "recover":
                assert args[0] == saved.execution.submission_key
                return {"remote_id": "recovered", "status": {"state": "running"}}
            assert operation.method == "cancel" and args == ("recovered",)
            return {"state": "cancelled"}

        monkeypatch.setattr(LocalTarget, "call", recover)
        assert run.refresh() == RunState.RUNNING
        assert run.backend_id == "recovered" and run.record == manager.store.get(run.id)
        assert calls == ["recover"]
        run.cancel()
        assert run.state == RunState.CANCELLED and calls[-1] == "cancel"
    run.close()
    assert path.read_text() == "input"


@pytest.mark.parametrize("operation, definite, cleanup", [
    ("submit", True, None), ("run", False, None),
    ("run", True, "binding"), ("submit", False, "stream"),
    ("run", True, "publication"), ("submit", True, "published"),
])
def test_submission_failure_preserves_acceptance_uncertainty(
    tmp_path, monkeypatch, caplog, operation, definite, cleanup,
):
    from kkrunner.runs.base import FailurePhase, SubmissionNotStarted

    failure = (SubmissionNotStarted("submission rejected") if definite
               else OSError("submission reply lost"))
    closed = []

    def close_stream():
        closed.append("stream")
        if cleanup == "stream":
            raise OSError("cleanup also failed")

    output = SimpleNamespace(name=str(tmp_path / "out"), flush=lambda: None, close=close_stream)
    run, manager = _tracked_test_run(tmp_path, monkeypatch, output_file=output)

    submit = Mock(side_effect=failure)

    def close_binding():
        closed.append("binding")
        return None, None, KeyboardInterrupt("binding cleanup interrupted") if cleanup == "binding" else None

    monkeypatch.setattr(run, "_submit_native", submit)
    monkeypatch.setattr(run, "_close_call", close_binding)
    if cleanup in ("publication", "published"):
        update_native = RunRecord.update_native
        attempts = []

        def interrupted(record, status, **facts):
            assert status.state is RunState.FAILED
            assert status.failure_phase is FailurePhase.SUBMISSION
            attempts.append(status)
            if len(attempts) == 1:
                if cleanup == "published":
                    assert update_native(record, status, **facts).state is RunState.FAILED
                raise KeyboardInterrupt("interrupted rejection publication")
            return update_native(record, status, **facts)

        monkeypatch.setattr(RunRecord, "update_native", interrupted)

    with pytest.raises(type(failure)) as caught:
        getattr(run, operation)()
    assert caught.value is failure
    submit.assert_called_once()
    assert run._native_scope is None
    if cleanup in ("publication", "published"):
        assert len(attempts) == 2 and attempts[0] is attempts[1]
    assert closed.count("stream") == closed.count("binding") == 1
    if cleanup == "stream":
        assert "cleanup also failed" in caplog.text
    if operation == "run":
        assert run.exception is failure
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


def test_tracked_cancel_shares_file_publication_failure(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from tests.test_cancellation import _join_cancel

    run, manager = _tracked_test_run(tmp_path, monkeypatch)

    def submit(*args, **kwargs):
        return "native-1", ExecutionStatus(RunState.RUNNING), None

    monkeypatch.setattr(run, "_submit_native", submit)
    run.submit()

    calls = []
    entered, release = Event(), Event()

    def publish(record, *args, **kwargs):
        assert record.state == manager.store.get(run.id).state == RunState.CANCELLED
        assert not run._cancel_future.done()
        calls.append(record.id)
        entered.set()
        assert release.wait(5)
        raise OSError("file publication failed")

    @live_cancel
    async def cancel(record):
        assert record.execution.backend_id == "native-1"
        return ExecutionStatus(RunState.CANCELLED, return_code=-15)

    monkeypatch.setattr(run_observation, "finish_observed_files", publish)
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
            with pytest.raises(OSError, match="file publication failed"):
                request.result(timeout=5)
    assert calls == [run.id]
    assert run.state == RunState.CANCELLED


@pytest.mark.parametrize("evidence", ["uncaptured", "unrelated", "old-first", "current-first"])
def test_captured_outcome_input_uses_only_applicable_evidence(tmp_path, evidence):
    from dataclasses import replace
    from kkrunner.runs.processing import captured_outcome

    source = tmp_path / "input.dat"
    source.write_bytes(b"input")
    old = FileEntry(source, version=FileVersion.capture(source))
    source.write_bytes(b"new input")
    current = FileEntry(source, version=FileVersion.capture(source))
    entries = {"uncaptured": (), "unrelated": (replace(current, local_path=str(tmp_path / "other")),),
               "old-first": (old, current), "current-first": (current, old)}[evidence]
    files = FileManifest(input_path=str(source), input_declarations=(FileEntry(source),) if evidence == "uncaptured" else None,
        input_members=entries, outputs=OutputFiles() if evidence == "uncaptured" else
        OutputFiles(declarations=None, captured_at="captured"))
    outcome = captured_outcome(RunRecord.new(directory=tmp_path, files=files).update_native(
        ExecutionStatus(RunState.FINISHED, return_code=0)))
    assert outcome.input_file == (str(source) if evidence == "current-first" else None)


@pytest.mark.parametrize("change", ["none", "root_missing", "member_symlink", "file_changed"])
def test_captured_directory_input_requires_current_members(tmp_path, change):
    from kkrunner.runs.processing import captured_outcome

    root = tmp_path / "input"
    child = root / "child"
    child.mkdir(parents=True)
    source = child / "data"
    source.write_text("original")
    unrelated = tmp_path / "input-sibling"
    unrelated.mkdir()
    files = FileManifest(input_declarations=None,
        input_path=root, input_members=(
            FileEntry(root, kind="directory", availability_state="available"),
            FileEntry(child, kind="directory", availability_state="available"),
            FileEntry(source, version=FileVersion.capture(source)),
            FileEntry(unrelated, kind="directory", availability_state="available"),
        ))
    unrelated.rmdir()
    if change == "root_missing":
        root.rename(tmp_path / "moved")
    elif change == "member_symlink":
        moved = tmp_path / "moved"
        child.rename(moved)
        child.symlink_to(moved, target_is_directory=True)
    elif change == "file_changed":
        source.write_text("changed")

    outcome = captured_outcome(RunRecord.new(directory=tmp_path, files=files).update_native(
        ExecutionStatus(RunState.FINISHED, return_code=0),
    ))
    assert outcome.input_file == (str(root) if change == "none" else None)


@pytest.mark.parametrize("progress", ["unchanged", "changed"])
def test_interrupted_collection_keeps_confirmed_discovery_checkpoint(tmp_path, monkeypatch, progress):
    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "out"
    output.write_text("result")
    record = manager.store.save(RunRecord.new(directory=tmp_path,
        files=FileManifest.from_declarations(directory=tmp_path, output_file=output)))
    record = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    failure = KeyboardInterrupt("collection interrupted")

    def interrupt(target, files, **kwargs):
        files, _ = discover_result_files(files)
        files = kwargs["checkpoint"](files)
        if progress == "unchanged":
            monkeypatch.setattr(RunRecord, "update_files",
                                lambda *a, **k: pytest.fail("No changed progress to publish"))
        else:
            files = files.with_outputs(files.outputs.publish_results({
                str(output): {"availability": ("failed", "partial transfer diagnostic")},
            }))
        return files, failure

    from kkrunner.files.availability import discover_result_files
    monkeypatch.setattr(file_session_module, "collect_results", interrupt)
    with pytest.raises(KeyboardInterrupt) as caught:
        manager.collect_files(record)
    assert caught.value is failure
    saved = manager.store.get(record.id)
    assert (saved.state, saved.file_state) == (RunState.FINISHED, RunFileState.FINALIZING)
    assert saved.files.outputs.declarations is None and saved.files.outputs.captured_at is None
    assert saved.file_failure_phase is None
    entry = saved.files.outputs.stdout
    assert entry.availability_state == ("available" if progress == "unchanged" else "failed")
    assert entry.availability_message == ("partial transfer diagnostic" if progress == "changed" else None)
    with manager.store.observation_lock(saved):
        pass


@pytest.mark.parametrize("historical, cancel_at", [(True, RunFileState.FINALIZING),
    (False, RunFileState.READY), (True, RunFileState.POSTPROCESSING)])
def test_collection_consumes_native_facts_at_publication(tmp_path, monkeypatch, historical, cancel_at):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True))
    record = record.update_native(ExecutionStatus(RunState.FINISHED))
    assert record.file_state == RunFileState.FINALIZING
    retry = cancel_at == RunFileState.POSTPROCESSING
    if retry:
        record = manager.collect_files(record)
        assert record.file_state == RunFileState.READY
    writes = []
    update = manager.store._update

    def publish(record, updater):
        if len(writes) == int(cancel_at == RunFileState.READY):
            RunStore(manager.store.directory).get(record.id).update_native(ExecutionStatus(RunState.CANCELLED, return_code=1))
        confirmed = update(record, updater)
        writes.append(confirmed.file_state)
        return confirmed

    monkeypatch.setattr(manager.store, "_update", publish)
    if retry:
        completed, outcome = manager.retry_postprocessing(record, lambda _: pytest.fail("Confirmed cancellation forbids processing"))
        assert outcome.state == RunState.CANCELLED
    elif historical:
        completed = manager.collect_files(record)
    else:
        run = Run(manager=manager, record=record,
                  process_result=lambda _: pytest.fail("Confirmed cancellation forbids processing"))
        run._claim_observation()
        run._finish()
        assert run.exception is None
        assert run.result.state == RunState.CANCELLED
        completed = run.record

    assert writes == ([RunFileState.DONE] if retry else [RunFileState.FINALIZING, RunFileState.DONE])
    assert completed == manager.store.get(record.id)
    assert completed.state == RunState.CANCELLED
    assert completed.return_code == 1
    assert completed.file_state == RunFileState.DONE
    assert completed.files.outputs.captured_at is not None


@pytest.mark.parametrize("stage, historical, error_type, committed", [
    ("checkpoint", True, KeyboardInterrupt, False),
    ("checkpoint", True, KeyboardInterrupt, True),
    ("partial", False, OSError, True),
    ("partial", True, KeyboardInterrupt, False),
    ("capture", False, OSError, False),
    ("capture", False, OSError, True),
    ("claim", False, OSError, True),
    *(("retry_claim", True, error, committed) for error in (OSError, KeyboardInterrupt) for committed in (False, True)),
    ("result", False, OSError, False),
    ("result", False, OSError, True),
    ("collect_results", True, OSError, False),
    ("validate_collection", True, OSError, True),
])
def test_uncertain_file_publication_preserves_last_confirmed_checkpoint(
    tmp_path, monkeypatch, stage, historical, error_type, committed,
):
    from kkrunner.runs import records

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "out"
    retry = stage == "retry_claim"
    processing = stage in ("checkpoint", "capture", "claim", "retry_claim", "result")
    phase = {
        "capture": RunFileState.READY, "claim": RunFileState.POSTPROCESSING,
        "retry_claim": RunFileState.POSTPROCESSING,
        "result": RunFileState.POSTPROCESSED,
        "validate_collection": RunFileState.FAILED, "collect_results": RunFileState.FAILED,
    }.get(stage, RunFileState.FINALIZING)
    previous = {"claim": RunFileState.READY, "retry_claim": RunFileState.FAILED, "result": RunFileState.POSTPROCESSING}.get(
        stage, RunFileState.FINALIZING)
    attempts, processed, acknowledged = [], [], []
    failure = error_type("publication uncertain")
    collection_error = OSError("collection failed")
    files = FileManifest.from_declarations(directory=tmp_path, output_file="out")

    def process(outcome):
        assert output.read_text() == "result\n"
        processed.append(outcome)
        return "parsed"

    output.write_text("result\n")
    record = manager.store.save(RunRecord.new(
        directory=tmp_path, processing_required=processing,
        backend=execution_configuration(SupervisedBackend).backend, files=files, detached=True,
    ))
    record = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0),
                                  backend_id="historical")
    run_id = record.id
    if retry:
        record = save_snapshot(record, file_state=RunFileState.FAILED,
            files=capture_output_fixture(record.files), file_failure_phase=FailurePhase.POSTPROCESSING,
            file_message="original error")
        complete = lambda: manager.retry_postprocessing(record, process)
    elif historical:
        complete = lambda: manager.collect_files(record)
    else:
        run = manager.attach(record, process_result=process if processing else None)
        complete = run.wait

    if stage == "checkpoint":
        monkeypatch.setattr("kkrunner.files.availability.capture_members",
                            lambda *a, **k: pytest.fail("No capture before a confirmed checkpoint"))
    elif stage == "partial":
        import asyncio

        def interrupted(target, files, **kwargs):
            from kkrunner.files.availability import discover_result_files
            files = kwargs["checkpoint"](discover_result_files(files)[0])
            progress = files.with_outputs(files.outputs.publish_results({
                str(output): {"availability": ("failed", "partial transfer diagnostic")},
            }))
            return progress, asyncio.CancelledError("collection interrupted")

        monkeypatch.setattr(file_session_module, "collect_results", interrupted)
    elif phase == RunFileState.FAILED:
        def fail(*args, **kwargs):
            raise collection_error
        monkeypatch.setattr("kkrunner.files.availability.capture_members"
                            if stage == "collect_results" else "kkrunner.client.file_session.validate_collection", fail)

    write = records.durable_write_json

    def interrupt(path, data, **kwargs):
        members = data["files"]["outputs"]["members"]
        if data["file_state"] == phase and (stage != "partial" or (
                members and members[0]["availability_message"] == "partial transfer diagnostic")):
            attempts.append(data)
            if committed:
                write(path, data, **kwargs)
            raise failure
        return write(path, data, **kwargs)

    original_call = LocalTarget.call

    def call(target, operation, *args, **kwargs):
        if operation.method != "acknowledge":
            return original_call(target, operation, *args, **kwargs)
        saved = manager.store.get(run_id)
        assert args == (saved.execution.backend_id,)
        assert saved.files.outputs.captured_at is not None
        owner = manager.store.observation_lock(saved)
        assert owner.acquire(blocking=False)
        owner.release()
        acknowledged.append(saved.files)
        return True

    monkeypatch.setattr(LocalTarget, "call", call)
    with monkeypatch.context() as patch:
        patch.setattr(records, "durable_write_json", interrupt)
        with pytest.raises(error_type) as caught:
            complete()
        assert caught.value is failure

    assert len(attempts) == 1
    assert attempts[0]["id"] == run_id
    saved = RunStore(manager.store.directory).get(run_id)
    assert (saved.state, saved.return_code) == (RunState.FINISHED, 0)
    assert saved.file_state == (phase if committed else previous)
    assert (saved.files.outputs.declarations is not None) == (stage in ("checkpoint", "validate_collection") and not committed)
    if stage == "partial":
        assert (saved.files.outputs.stdout.availability_message == "partial transfer diagnostic") is committed
    assert output.read_text() == "result\n"
    assert (saved.files.outputs.captured_at is not None) == (
        stage in ("claim", "retry_claim", "result") or stage == "capture" and committed
    )
    if phase == RunFileState.FAILED and committed:
        assert saved.file_failure_phase == (
            FailurePhase.FILES if stage == "collect_results" else FailurePhase.DISCOVERY
        )
        assert saved.file_message == str(collection_error)
        entry = saved.files.outputs.stdout
        if stage == "collect_results":
            assert entry.availability_state == "available"
            assert entry.version is None
        else:
            assert entry.availability_state == "failed"
            assert entry.availability_message == str(collection_error)
    elif retry and not committed:
        assert saved == record
    else:
        assert saved.file_failure_phase is None
    if retry:
        assert saved.files == record.files
        if committed:
            assert saved.finished_at is None and saved.file_message is None
        completed, result = RunManager(RunStore(manager.store.directory)).retry_postprocessing(saved, process)
        assert completed.file_state == RunFileState.POSTPROCESSED and result == "parsed"
    assert len(processed) == int(stage == "result" or retry)
    assert len(acknowledged) == int(stage in ("claim", "result"))
    if acknowledged:
        assert acknowledged[0] == saved.files
    owner = manager.store.observation_lock(saved)
    assert owner.acquire(blocking=False)
    owner.release()
    if not historical:
        assert run.record == saved
        assert run.result is None



@pytest.mark.parametrize("operation, state, phase, tracked, required, message", [
    *(("collect", state, None, tracked, False, "confirmed") for state, tracked in (
        (RunState.NEW, False), (RunState.SUBMITTING, True), (RunState.QUEUED, True),
        (RunState.RUNNING, False), (RunState.UNKNOWN, True))),
    ("retrieve", RunState.FINISHED, RunFileState.FINALIZING, True, False, "not finished"),
    ("retrieve", RunState.RUNNING, RunFileState.FAILED, True, False, "not finished"),
    ("retry", RunState.FINISHED, RunFileState.DONE, True, False, "declared processor"),
    ("retry", RunState.FINISHED, RunFileState.DONE, True, True, "Only ready, failed or interrupted postprocessing"),
    ("retry", RunState.CANCELLED, RunFileState.FAILED, True, True, "Cancelled calculations"),
    ("collect", RunState.FAILED, RunFileState.FAILED, True, False, "Only failed downloads"),
])
def test_ineligible_history_operations_leave_record_unchanged(tmp_path, operation, state, phase, tracked, required, message):
    from kkrunner.runs.processing import finish_files
    from kkrunner.targets import SshTarget
    from kkrunner.files import FileMapping

    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else None
    remote = operation == "collect" and phase == RunFileState.FAILED
    files = FileManifest(outputs=named_outputs(stdout=FileEntry(
        tmp_path / "out", "/remote/out" if remote else None)),
        mapping=FileMapping(tmp_path, "/remote") if remote else None)
    record = RunRecord.new(directory=tmp_path, files=files, processing_required=required,
        **(dict(target=SshTarget("cluster"), remote_directory="/remote") if remote else {}))
    if operation == "retry":
        (tmp_path / "out").touch()
    if tracked:
        record = manager.store.save(record)
    if phase is None:
        record = record.update_native(ExecutionStatus(state))
    else:
        record = save_snapshot(record, state=state, file_state=phase,
            return_code=17 if remote else 0 if state == RunState.FINISHED and operation == "retrieve" else None,
            failure_phase=FailurePhase.EXECUTION if remote else None,
            file_failure_phase=(FailurePhase.FILES if remote else FailurePhase.POSTPROCESSING
                                if operation == "retry" and phase == RunFileState.FAILED else None),
            files=capture_output_fixture(record.files) if operation == "retry" else record.files)
    processor = lambda _: pytest.fail("Ineligible processor")
    action = (lambda: finish_files(record)) if not tracked else {
        "collect": lambda: manager.collect_files(record),
        "retrieve": lambda: manager.retrieve_result_files(record),
        "retry": lambda: manager.retry_postprocessing(record, processor),
    }[operation]
    from contextlib import ExitStack
    with ExitStack() as stack:
        if remote:
            competing = RunRecord.new(directory=tmp_path, target=record.execution.target,
                remote_directory="/remote", files=record.files)
            stack.enter_context(manager.store.observation_lock(competing))
            reserved = manager.reserve(competing)
        with pytest.raises(RuntimeError if operation == "retrieve" else ValueError, match=message):
            action()
        if tracked:
            assert manager.store.get(record.id) == record
        if remote:
            assert manager.store.get(reserved.id) == reserved
