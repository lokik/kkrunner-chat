from tests._helpers import selected_outputs
from kkrunner.runs import observation as run_observation
from kkrunner.files import FileEntry, FileManifest, FileMapping
from tests._helpers import reserve_submitting
from tests._helpers import named_outputs, ordinary_outputs
from ._helpers import input_version
from tests._helpers import execution_configuration, configured_run, cancel_execution

import kkrunner.client.file_session as file_session_module
from kkrunner.files import OutputFiles
"""The execution outcome and client file lifecycle are independent."""

import asyncio
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import sys

import pytest

from ._helpers import save_snapshot

from kkrunner.execution import ExecutionStatus
from tests._helpers import capture_output_fixture
from kkrunner import ExecutionSpec, MemoryRunStore, RunFileState, RunManager, RunState, RunStore
from kkrunner.backends import DirectBackend, SupervisedBackend

from kkrunner.runs import DuplicateSubmissionError
from kkrunner.execution import FailurePhase
from kkrunner.runs.records import RunRecord


@pytest.mark.parametrize("tracked, code", [(False, 0), (True, 7)])
def test_processor_receives_native_outcome(tmp_path, tracked, code):
    manager = RunManager(MemoryRunStore()) if tracked else False
    outcomes = []
    entered, release = Event(), Event()

    def process(outcome):
        assert (tmp_path / "out").read_text() == "result\n"
        outcomes.append(outcome)
        entered.set()
        assert release.wait(5)
        return outcome

    run = configured_run(execution_configuration(DirectBackend),
        ExecutionSpec.from_declarations(
            (sys.executable, "-c", f"print('result'); raise SystemExit({code})"),
            directory=tmp_path, output_file="out",
        ),
        tracked=manager, process_result=process,
    )
    expected = RunState.FINISHED if code == 0 else RunState.FAILED
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run.run)
        try:
            assert entered.wait(5)
            assert run.state == expected
            assert run.file_state == RunFileState.POSTPROCESSING
            assert not future.done()
            if tracked:
                assert manager.store.get(run.id).file_state == RunFileState.POSTPROCESSING
        finally:
            release.set()
        result = future.result(timeout=5)
    assert outcomes == [result]
    record = run.record
    assert (result.state, result.return_code) == (expected, code)
    assert (record.state, record.return_code) == (expected, code)
    assert record.failure_phase == (None if code == 0 else FailurePhase.EXECUTION)
    assert record.file_state is RunFileState.POSTPROCESSED
    assert record.processing_required and record.finished_at is not None
    assert record.files.outputs.captured_at is not None
    if tracked:
        assert manager.store.get(run.id) == record


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Independent native cancellation needs Linux identity")
def test_second_client_cancellation_preserves_file_ownership_and_processing(tmp_path):
    root = tmp_path / "records"
    first, second = RunManager(RunStore(root)), RunManager(RunStore(root))
    entered, release = Event(), Event()
    processed = []
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec.from_declarations(
            (sys.executable, "-c", "import time; print('partial', flush=True); time.sleep(20)"),directory=tmp_path, output_file="output"),
        tracked=first, detached=True,
        process_result=lambda outcome: processed.append(outcome.state),
    )

    def accepted(_):
        entered.set()
        assert release.wait(10)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run.run, on_submitted=accepted)
        try:
            assert entered.wait(5)
            cancelled = second.cancel(run.id)
            assert cancelled.state is RunState.CANCELLED
            assert cancelled.file_state in (RunFileState.WAITING, RunFileState.DISCOVERING)
            assert cancelled.is_active
            assert second.store.get(run.id).state is RunState.CANCELLED
            assert second.store.runs(active=True) == (cancelled,)
            conflict = RunRecord.new(store=second.store, directory=tmp_path, files=run.record.files)
            with pytest.raises(DuplicateSubmissionError):
                reserve_submitting(second, conflict)
        finally:
            release.set()
        future.result(timeout=10)
    final = second.store.get(run.id)
    assert final.state is RunState.CANCELLED
    assert final.file_state is RunFileState.DONE
    assert final.return_code is not None
    assert processed == []
    assert second.store.runs(active=True) == ()

@pytest.mark.parametrize("marker", [True, False])
def test_dead_supervisor_reports_failed_publication_without_losing_exit(tmp_path, monkeypatch, marker):
    from kkrunner.backends.implementations.supervised import backend
    from kkrunner.backends.support.messages import status_reply
    from kkrunner.execution import ExecutionStatus
    from kkrunner.remote.handles import encode_handle
    from kkrunner.support.process_identity import ProcessIdentity

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    key = "a" * 32
    handle = encode_handle("kkrunner", {
        "receipt_id": key, "socket_path": str(tmp_path / "socket"),
        "identity": ProcessIdentity(123, 456, "epoch").to_dict(),
    })
    if marker:
        backend.mailbox.publish_state(key, status_reply(RunState.FINISHED, 0, output_pending=True), handle)
    monkeypatch.setattr(ProcessIdentity, "is_running", lambda self: False)
    facts = backend.SupervisedBackend.status([handle])[0]
    assert facts["state"] == ("finished" if marker else "unknown")
    assert not facts.get("output_pending")
    assert facts["file_error"]

    manager = RunManager(MemoryRunStore())
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    record = save_snapshot(record, state=RunState.FINISHED,
                                return_code=0, file_state=RunFileState.WAITING)
    record = run_observation.apply_file_observation(record.update_native(ExecutionStatus(
        RunState(facts["state"]), return_code=facts.get("return_code"), file_error=facts["file_error"],
    )))
    assert record.state == RunState.FINISHED
    assert record.return_code == 0
    assert record.file_state == RunFileState.FAILED
    assert not record.is_active


def test_lost_publisher_preserves_known_job_exit(tmp_path, monkeypatch):
    from kkrunner.execution import ExecutionStatus

    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec.from_declarations((sys.executable, "-c", "pass"),directory=tmp_path),
        tracked=False,
    )
    job = run

    def pending(execution):
        return (ExecutionStatus(RunState.FINISHED, return_code=0, output_pending=True),)

    def lost(execution):
        return (ExecutionStatus(RunState.UNKNOWN, file_error="publisher lost"),)

    run._record_native(ExecutionStatus(RunState.RUNNING), backend_id="native-id")
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", pending)
    assert run.refresh() is RunState.FINISHED
    assert run.file_state == RunFileState.WAITING
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", lost)
    assert run.refresh() is RunState.FINISHED
    record = run.record
    assert record.return_code == 0
    assert record.file_state == RunFileState.FAILED
    assert record.file_failure_phase == FailurePhase.OUTPUT
    assert record.file_message == "publisher lost"
    run.close()


def test_processing_does_not_read_skipped_files_from_old_run(tmp_path):
    from kkrunner.files import FileManifest, FileEntry

    output, error = tmp_path / "out", tmp_path / "err"
    output.write_text("unrelated old output")
    error.write_text("unrelated old error")
    manager = RunManager(MemoryRunStore())
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, processing_required=True,
        files=FileManifest(
            outputs=named_outputs(stdout=FileEntry(local_path=str(output), availability_state="skipped"), stderr=FileEntry(local_path=str(error), availability_state="skipped")))))
    record = save_snapshot(
        record,
        state=RunState.FINISHED,
        file_state=RunFileState.READY,
        files=capture_output_fixture(record.files),
    )
    assert record.file_state == RunFileState.READY
    assert record.files.outputs.captured_at is not None
    assert not record.files.outputs.versions_by_path()
    assert manager.retry_postprocessing(record, lambda outcome: (
        outcome.state, outcome.output_file, outcome.error_file,
    )) == (RunState.FINISHED, None, None)


@pytest.mark.parametrize("route", ["refresh", "collect", "retry"])
@pytest.mark.parametrize("processing_required", [False, True])
def test_confirmed_local_collection_uses_latest_owned_record_without_backend(tmp_path, monkeypatch, route, processing_required):
    from kkrunner.backends import BackendConfig

    output = tmp_path / "out"
    output.write_text("finished output")
    manager = RunManager(MemoryRunStore())
    manifest = FileManifest(outputs=OutputFiles(declarations=(FileEntry(output),), stdout_index=0))
    stale = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path,
        processing_required=processing_required, backend=BackendConfig("not-installed"), files=manifest))
    record = save_snapshot(stale, state=RunState.FINISHED, return_code=0,
                           file_state=RunFileState.DISCOVERING, message="older diagnostic")
    latest = save_snapshot(record, message="latest native diagnostic")
    if route == "retry":
        files = latest.files.with_outputs(selected_outputs(latest.files.outputs.publish_results({
            str(output): {"availability": ("failed", "previous download error")},
        })))
        latest = save_snapshot(latest, files=files, file_state=RunFileState.FAILED,
                               file_failure_phase=FailurePhase.DOWNLOAD, file_message="previous download error")
    assert not latest.execution.available and latest.execution.backend_id is None
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions",
                        lambda *_: pytest.fail("Confirmed local files need no backend query"))
    competing = RunRecord.new(store=manager.store, directory=tmp_path, files=manifest)
    if route != "retry":
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(manager, competing)
    with manager.store.observation_lock(record):
        assert manager.refresh((record,)) == (latest,)
        with pytest.raises(RuntimeError, match="live client"):
            manager.collect_files(stale)
        with pytest.raises(RuntimeError, match="live client"):
            manager.attach(stale).wait()
    saved = manager.refresh((record,))[0] if route == "refresh" else manager.collect_files(stale)
    assert saved.file_state == (RunFileState.READY if processing_required else RunFileState.DONE)
    assert saved.message == latest.message
    assert saved.file_failure_phase is None and saved.file_message is None
    assert saved.execution == latest.execution
    assert saved.files.outputs.captured_at is not None
    assert saved.files.outputs.stdout.version.is_current(output)
    assert manager.collect_files(saved) == saved
    if processing_required:
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(manager, competing)
        assert manager.retry_postprocessing(saved, lambda outcome: outcome.output_file) == str(output)
        assert manager.refresh((record,))[0].file_state == RunFileState.POSTPROCESSED
    assert reserve_submitting(manager, competing).state == RunState.SUBMITTING
    assert output.read_text() == "finished output"
    output.write_text("changed")
    assert not saved.files.outputs.stdout.version.is_current(output)


def test_wait_resumes_latest_collection_manifest(tmp_path, monkeypatch):
    from kkrunner.files import FileEntry, FileSpec

    first = RunManager(MemoryRunStore())
    pattern = str(tmp_path / "part-*.dat")
    original = str(tmp_path / "part-one.dat")
    unrelated = str(tmp_path / "part-later.dat")
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec.from_declarations(
            (sys.executable, "-c", "pass"),directory=tmp_path, output_files=(FileSpec(pattern),)),
        tracked=first, detached=True,
    )
    run.submit()
    # A previous owner has finished discovery but has not yet captured the
    # manifest. The original submitter must not start discovery again.
    with open(original, "w") as stream:
        stream.write("original")
    manifest = run.record.files
    manifest = replace(manifest, outputs=replace(manifest.outputs, declarations=(
        FileEntry(original, availability_state="available"),
    )))
    saved = save_snapshot(
        run.record, state=RunState.FINISHED, return_code=0,
        file_state=RunFileState.COLLECTING, files=manifest.with_outputs(selected_outputs(manifest.outputs)),
    )

    opened = []
    original_open = file_session_module.validate_collection

    def open_session(target, files):
        assert files == saved.files
        assert target == saved.execution.target
        opened.append(files)
        return original_open(target, files)

    monkeypatch.setattr(file_session_module, "validate_collection", open_session)
    with open(unrelated, "w") as stream:
        stream.write("not part of this collection")
    run.wait()
    assert opened == [saved.files]

    completed = first.store.get(run.id)
    assert completed.file_state == RunFileState.DONE
    assert {_path for _path, version in completed.files.outputs.versions_by_path().items()} == {original}


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("owner", ["history", "tracked", "untracked"])
@pytest.mark.parametrize("publication", ["pending", "ready", "failed", "running", "unreachable", "terminal"])
def test_cancel_records_native_facts_without_collecting_files(tmp_path, monkeypatch, remote, publication, owner):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.targets import LocalTarget, SshTarget
    from kkrunner.runs.run import Run
    from threading import get_ident

    target = SshTarget("cluster") if remote else LocalTarget()
    manager = RunManager(MemoryRunStore()) if owner != "untracked" else None
    client = execution_configuration(SupervisedBackend, target=target)
    output = tmp_path / "out"
    record = RunRecord.new(directory=tmp_path, remote_directory="/work" if remote else None,
        target=target, backend=client.backend, processing_required=True,
        files=FileManifest(outputs=named_outputs(stdout=FileEntry(output, "/work/out" if remote else None)),
                           mapping=FileMapping(tmp_path, "/work") if remote else None))
    record = record.update_files(file_state=RunFileState.PREPROCESSING).begin_submission()
    record = record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="native-job")
    if publication == "terminal":
        record = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    if manager is not None:
        record = manager.store.save(record)
    calls, caller = [], get_ident()

    def cancel(target, operation, identity):
        assert operation.method == "cancel" and identity == "native-job"
        assert get_ident() == caller
        calls.append(identity)
        if publication == "unreachable":
            raise ConnectionError("ssh unavailable")
        return {"state": "running" if publication == "running" else "cancelled",
                "return_code": None if publication == "running" else -15,
                "output_pending": publication == "pending",
                "file_error": "publisher failed" if publication == "failed" else None}

    def unexpected(*args, **kwargs):
        pytest.fail("Cancellation must not collect files, query status or acknowledge results")

    monkeypatch.setattr(type(target), "call", cancel)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", unexpected)
    monkeypatch.setattr(file_session_module, "validate_collection", unexpected)
    monkeypatch.setattr("kkrunner.runs.files.acknowledge_receipts", unexpected)
    if owner == "history":
        attempt = lambda: manager.cancel(record.id)
    else:
        run = Run(record=record)
        attempt = run.cancel
    if publication == "unreachable":
        with pytest.raises(ConnectionError, match="ssh unavailable"):
            attempt()
        assert (manager.store.get(record.id) if manager else run.record) == record
        assert calls == ["native-job"]
        return
    result = attempt()
    cancelled = result if owner == "history" else run.record
    if publication == "terminal":
        assert cancelled == record and not calls
        return
    assert calls == ["native-job"]
    if publication == "running":
        assert cancelled.state == RunState.RUNNING
        assert cancelled.return_code is None and cancelled.file_state == RunFileState.WAITING
    else:
        assert cancelled.state == RunState.CANCELLED and cancelled.return_code == -15
        expected = {"pending": RunFileState.WAITING, "ready": RunFileState.DISCOVERING,
                    "failed": RunFileState.FAILED}[publication]
        assert cancelled.file_state == expected
        assert cancelled.files.outputs.captured_at is None
        assert cancelled.is_active is (publication != "failed")
        if publication == "failed":
            assert cancelled.file_failure_phase == FailurePhase.OUTPUT
            assert cancelled.file_message == "publisher failed"
            assert cancelled.files.outputs.stdout.availability_state == "failed"
    if manager is not None:
        assert manager.store.get(record.id) == cancelled
        if cancelled.state.is_terminal:
            assert manager.cancel(record.id) == cancelled
    if owner != "history" and cancelled.state.is_terminal:
        assert run.cancel() is None and run.record == cancelled


@pytest.mark.parametrize("tracked", [False, True])
def test_local_close_failure_after_acceptance_preserves_native_state(tmp_path, monkeypatch, tracked):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.execution import ExecutionStatus
    from types import SimpleNamespace

    def fail_close():
        raise OSError("local file session close failed")

    output = SimpleNamespace(name=str(tmp_path / "out"), flush=lambda: None, close=fail_close)
    manager = RunManager(MemoryRunStore()) if tracked else False
    run = configured_run(execution_configuration(SupervisedBackend), 
        ExecutionSpec.from_declarations(("true",),directory=tmp_path, output_file=output), tracked=manager,
    )

    def accept(record, request, *, submit_only=False, follow_options=None):
        assert run.state == RunState.SUBMITTING
        return "accepted-job", ExecutionStatus(RunState.QUEUED), None

    monkeypatch.setattr(run, "_submit_native", accept)

    with pytest.raises(OSError, match="local file session close failed"):
        run.submit()
    assert run.backend_id == "accepted-job"
    assert run.state == RunState.QUEUED
    assert run.file_state == RunFileState.WAITING
    if tracked:
        record = manager.store.get(run.id)
        assert record.state == RunState.QUEUED
        assert record.file_state == RunFileState.WAITING


def test_owned_completion_preserves_new_native_diagnostic_without_extra_read(tmp_path, monkeypatch):
    first = RunManager(RunStore(tmp_path / "records"))
    peer = RunManager(RunStore(tmp_path / "records"))

    def process(outcome):
        current = peer.store.get(run.id)
        observed = current.update_native(ExecutionStatus(
            RunState.FINISHED, return_code=0, message="late native diagnostic",
        ))
        assert observed.message == "late native diagnostic"
        assert observed.file_state == RunFileState.POSTPROCESSING

        def unexpected_read(*args):
            pytest.fail("Owned terminal completion should update the current record directly")

        monkeypatch.setattr(first.store, "get", unexpected_read)
        return outcome.return_code

    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec.from_declarations((sys.executable, "-c", "pass"),directory=tmp_path),
        tracked=first, process_result=process,
    )
    assert run.run() == 0
    completed = peer.store.get(run.id)
    assert completed.file_state == RunFileState.POSTPROCESSED
    assert completed.state == RunState.FINISHED
    assert completed.message == "late native diagnostic"
    assert run.record == completed


@pytest.mark.parametrize("tracked, processing_required, missing", [
    (False, False, False), (True, True, False), (True, False, True),
])
def test_live_and_recovered_collection_publish_same_file_progress(tmp_path, processing_required, missing, tracked):
    from kkrunner.files import FileManifest

    manager = RunManager(MemoryRunStore())
    live_dir = tmp_path / "live"
    saved_dir = tmp_path / "saved"
    live_dir.mkdir()
    saved_dir.mkdir()
    code = "pass" if missing else "open('result', 'w').write('result')"
    spec = ExecutionSpec.from_declarations(
        (sys.executable, "-c", code),directory=live_dir, output_files=("result",))
    live = configured_run(execution_configuration(DirectBackend), 
        spec, tracked=manager if tracked else False, processing_required=processing_required,
    )
    if missing:
        with pytest.raises(OSError, match="result"):
            live.run()
    elif processing_required:
        from kkrunner.runs.processing import ProcessingPending
        with pytest.raises(ProcessingPending):
            live.run()
    else:
        live.run()

    saved_spec = ExecutionSpec.from_declarations(
        spec.argv, directory=saved_dir, output_files=("result",),
    )
    if not missing:
        (saved_dir / "result").write_text("result")
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=saved_dir, files=saved_spec.files,
        processing_required=processing_required,
    ))
    record = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                           file_state=RunFileState.DISCOVERING)
    recovered = manager.collect_files(record)
    assert recovered.file_state == live.file_state
    assert recovered.file_failure_phase == live.record.file_failure_phase
    assert ordinary_outputs(recovered.files.outputs)[0].availability_state == ordinary_outputs(live.record.files.outputs)[0].availability_state
    assert recovered.state == live.state == RunState.FINISHED
    assert recovered.return_code == live.record.return_code == 0
    expected = RunFileState.FAILED if missing else RunFileState.READY if processing_required else RunFileState.DONE
    assert recovered.file_state == expected
    assert recovered.file_failure_phase == (FailurePhase.DISCOVERY if missing else None)
    assert bool(recovered.files.outputs.captured_at) == bool(live.record.files.outputs.captured_at) == (not missing)
    if not missing:
        for snapshot in (live.record, recovered):
            (path, version), = snapshot.files.outputs.versions_by_path().items()
            assert version.is_current(path)
    if tracked:
        assert manager.store.get(live.id) == live.record


@pytest.mark.parametrize("state,pending,error,observed", [
    (RunState.RUNNING, False, None, False),
    (RunState.UNKNOWN, False, None, False),
    (RunState.UNKNOWN, False, "lost publisher", True),
    (RunState.FINISHED, False, None, True),
    (RunState.FINISHED, False, "", True),
    (RunState.FINISHED, True, None, False),
    (RunState.FINISHED, True, "publisher error", False),
])
def test_file_publication_decision_controls_ownership(tmp_path, monkeypatch, state, pending, error, observed):
    manager = RunManager(MemoryRunStore())
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    status = ExecutionStatus(state, output_pending=pending, file_error=error)
    assert status.publication_observed is observed
    record = record.update_native(status)
    acquire = manager.store.observation_lock
    calls = []

    def observation_lock(run):
        calls.append(run.id)
        return acquire(run)

    monkeypatch.setattr(manager.store, "observation_lock", observation_lock)
    run_observation.apply_file_observation(record)
    assert calls == ([record.id] if observed and state.is_terminal else [])
    lock = acquire(record)
    assert lock.acquire(blocking=False)
    lock.release()


def test_independent_cancel_without_identity_uses_shared_capability_error(tmp_path, monkeypatch):
    from kkrunner.backends.contracts import UnsupportedCapability
    from kkrunner.targets import LocalTarget

    manager = RunManager(MemoryRunStore())
    client = execution_configuration(DirectBackend)
    record = reserve_submitting(manager, RunRecord.new(store=manager.store,
        directory=tmp_path, target=client.target, backend=client.backend,
    ))

    def unexpected(*args, **kwargs):
        pytest.fail("No native cancellation without an identity")

    monkeypatch.setattr(LocalTarget, "call", unexpected)
    with pytest.raises(UnsupportedCapability, match="No independent cancellation"):
        cancel_execution(record.execution)
    with pytest.raises(UnsupportedCapability, match="No independent cancellation"):
        manager.cancel(record.id)
    assert manager.store.get(record.id) == record


@pytest.mark.parametrize("decision, available, route", [
    ("publication_error", True, "refresh"),
    ("launch_failure", True, "collect"),
    ("captured", True, "collect"),
    ("launch_publication_error", True, "refresh"),
    ("publication_error", False, "direct"),
    ("launch_failure", False, "observe"),
    ("captured", False, "collect"),
    *(("pending", False, route) for route in ("direct", "refresh", "collect", "observe")),
])
def test_known_collection_decision_needs_no_filesystem_session(tmp_path, monkeypatch, decision, available, route):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.availability import snapshot_result_files
    from kkrunner.runs.processing import finish_files
    from kkrunner.runs.records import RunRecord
    from kkrunner.runs.manager import RunManager
    from kkrunner.targets import LocalTarget, target_from_dict
    from kkrunner import RunStore

    path = tmp_path / "out"
    files = FileManifest(outputs=OutputFiles(declarations=(FileEntry(path, availability_state="pending"),), stdout_index=0))
    target = LocalTarget() if available else target_from_dict({"kind": "retired-transport", "host": "cluster"})
    manager = RunManager(RunStore(tmp_path / "runs")) if route != "direct" else None
    record = RunRecord.new(directory=tmp_path, files=files, target=target)
    if decision == "captured":
        files = snapshot_result_files(files.with_outputs(selected_outputs(files.outputs.publish_results(pending=("skipped", None)))))
        record = replace(record, files=files)
    if manager is not None:
        record = manager.store.save(record)
    producer_failed = decision in ("publication_error", "launch_publication_error")
    status = (
        ExecutionStatus(RunState.FAILED, failure_phase=FailurePhase.LAUNCH,
                        file_error="publisher lost" if producer_failed else None)
        if decision.startswith("launch_") else
        ExecutionStatus(RunState.FINISHED, return_code=0,
                        file_error="publisher lost" if decision == "publication_error" else None)
    )
    record = record.update_native(status)

    def unexpected(*args, **kwargs):
        pytest.fail("The committed producer decision needs no filesystem collection")
    monkeypatch.setattr(file_session_module, "validate_collection", unexpected)
    if route == "direct":
        confirmed, error = finish_files(record)
        if producer_failed:
            assert str(error) == "publisher lost"
        else:
            assert error is None
    elif route == "refresh":
        confirmed, = manager.refresh((record,))
    elif route == "observe":
        monkeypatch.setattr("kkrunner.runs.files.acknowledge_receipts", unexpected)
        confirmed = run_observation.apply_file_observation(record)
    elif decision == "pending":
        with pytest.raises(ValueError, match="available target"):
            manager.collect_files(record)
        confirmed = manager.store.get(record.id)
    else:
        confirmed = manager.collect_files(record)
    if decision == "pending":
        assert confirmed == record
        assert confirmed.file_state == RunFileState.DISCOVERING
        return
    if producer_failed:
        assert confirmed.file_message == "publisher lost"
        assert confirmed.file_state == RunFileState.FAILED
        assert confirmed.file_failure_phase == FailurePhase.OUTPUT
        assert confirmed.files.outputs.stdout.availability_state == "failed"
    else:
        assert confirmed.file_state == RunFileState.DONE
        assert confirmed.files.outputs.stdout.availability_state == "skipped"


@pytest.mark.parametrize("producer_error, cleanup_fails, collect", [
    ("publisher lost", False, True), ("", False, False),
    ("publisher lost", True, False), ("", True, True), (None, True, True),
])
def test_publication_error_precedes_stream_cleanup_error(tmp_path, monkeypatch, producer_error, cleanup_fails, collect):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.runs.processing import finish_files

    record = RunRecord.new(
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(tmp_path / "out", availability_state="pending"),), stdout_index=0)),
    ).update_native(ExecutionStatus(RunState.FINISHED, return_code=0, file_error=producer_error))
    if producer_error is None:
        record = replace(record, file_failure_phase=FailurePhase.OUTPUT)

    def unexpected(*args, **kwargs):
        pytest.fail("A known publication or cleanup failure must not start filesystem collection")

    monkeypatch.setattr(file_session_module, "validate_collection", unexpected)
    close_error = OSError("close failed") if cleanup_fails else None
    confirmed, error = finish_files(record, close_error=close_error, collect=collect)
    assert str(error) == confirmed.file_message == ("close failed" if producer_error is None else producer_error)
    if producer_error is None:
        assert error is close_error
    assert confirmed.file_failure_phase == (FailurePhase.DISCOVERY if producer_error is None else FailurePhase.OUTPUT)
    assert confirmed.file_state == RunFileState.FAILED
    assert confirmed.files.outputs.stdout.availability_state == "failed"


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("live", [False, True])
def test_deferred_remote_collection_needs_no_history_transaction(tmp_path, monkeypatch, durable, live):
    from kkrunner.targets import SshTarget
    from kkrunner.runs.run import Run
    from kkrunner.runs.processing import finish_files

    store = RunStore(tmp_path / "runs") if durable else MemoryRunStore()
    manager = RunManager(store)
    record = reserve_submitting(manager, RunRecord.new(store=manager.store,
        directory=tmp_path, target=SshTarget("cluster"), remote_directory="/work",
        files=FileManifest(mapping=FileMapping(tmp_path, "/work")),
    ))
    record = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    assert record.file_state == RunFileState.DISCOVERING

    def unexpected(*args, **kwargs):
        pytest.fail("Unchanged collection must not open a session or update history")

    monkeypatch.setattr(store, "update", unexpected)
    monkeypatch.setattr(file_session_module, "validate_collection", unexpected)
    if live:
        run = Run(record=record)
        with store.observation_lock(record):
            confirmed, error = finish_files(run.record, publish=run._set_file_state, retrieve_ended=False)
        assert error is None
        assert confirmed == run.record == record
    else:
        assert manager.refresh((record,), retrieve_ended=False) == (record,)
    assert store.get(record.id) == record


def test_live_collection_keeps_classified_failure_and_original_exception(tmp_path, monkeypatch):
    from kkrunner.runs import processing as processing_module

    manager = RunManager(MemoryRunStore())
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec.from_declarations((sys.executable, "-c", "pass"),directory=tmp_path),
        tracked=manager,
    )
    failure = OSError("raw transfer exception")
    notified = []
    run.callback = notified.append

    classify = processing_module.collection_fields

    def collect(target, files, **kwargs):
        assert run.result is None
        return files, failure

    def classify_failure(record, **kwargs):
        fields = classify(record, **kwargs)
        if kwargs.get("collection_error") is failure:
            fields["file_message"] = "classified collection diagnostic"
        return fields

    monkeypatch.setattr(file_session_module, "collect_results", collect)
    monkeypatch.setattr(processing_module, "collection_fields", classify_failure)
    with pytest.raises(OSError) as exc:
        run.run()
    assert exc.value is failure
    assert run.result is None and notified == [None]
    saved = manager.store.get(run.id)
    assert saved.file_state == RunFileState.FAILED
    assert saved.file_failure_phase == FailurePhase.FILES
    assert saved.file_message == "classified collection diagnostic"
    assert saved.state == RunState.FINISHED
    assert saved.return_code == 0


@pytest.mark.parametrize("mode", ["raw", "tracked", "processor", "validator"])
def test_local_content_identity_for_regular_and_tree_members_depends_on_consumer(tmp_path, monkeypatch, mode):
    from pathlib import Path
    from kkrunner.files import versions
    from kkrunner import FileSpec

    source, output = tmp_path / "input.dat", tmp_path / "out"
    source.write_text("input")
    tree = tmp_path / "tree"
    tree.mkdir()
    member = tree / "data"
    member.write_text("payload")
    original = versions.file_digest
    hashed = []

    def observe(path, **kwargs):
        hashed.append(Path(path).name)
        return original(path, **kwargs)

    monkeypatch.setattr(versions, "file_digest", observe)
    manager = RunManager(MemoryRunStore()) if mode == "tracked" else False
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec.from_declarations(
            (sys.executable, "-c", "from pathlib import Path; assert Path('tree/data').is_file(); print('output')"),
            directory=tmp_path, input_file=source, input_files=(FileSpec(tree, kind="directory"),), output_file=output),
        tracked=manager, process_result=(lambda outcome: outcome) if mode == "processor" else None,
    )

    def validate(files):
        assert input_version(files, source).digest is not None
        assert input_version(files, member).digest == original(member)

    result = run.run(validate_inputs=validate if mode == "validator" else None)
    assert result.return_code == 0
    assert result.input_file == str(source)
    assert result.output_file == str(output)
    assert run.record.files.outputs.captured_at is not None
    assert input_version(run.record.files, source).is_current(source)
    _path, _version = next(iter(run.record.files.outputs.versions_by_path().items()))
    assert _version.is_current(_path)
    expected = {"raw": [], "tracked": ["data", "input.dat", "out"],
                "processor": [], "validator": ["data", "input.dat"]}[mode]
    assert sorted(hashed) == expected
    assert input_version(run.record.files, tree) is None
    version = input_version(run.record.files, member)
    assert version.is_current(member)
    assert version.digest == (original(member) if mode in ("tracked", "validator") else None)
    assert (input_version(run.record.files, source).digest is not None) == (mode in ("tracked", "validator"))
    assert (tuple(run.record.files.outputs.versions_by_path().values())[0].digest is not None) == (mode == "tracked")


@pytest.mark.parametrize("detached, tracked", [(False, False), (True, True)])
def test_interrupted_collection_keeps_confirmed_partial_progress(tmp_path, monkeypatch, detached, tracked):

    manager = RunManager(MemoryRunStore()) if tracked else False
    output = tmp_path / "out"
    from kkrunner.backends import SupervisedBackend
    run = configured_run(execution_configuration(SupervisedBackend if detached else DirectBackend), 
        ExecutionSpec.from_declarations(
            (sys.executable, "-c", "print('output')"),directory=tmp_path, output_file=output),
        tracked=manager, detached=detached,
    )
    if detached:
        run.submit()


    def interrupted(target, files, **kwargs):

        assert run.state is RunState.FINISHED
        return files.with_outputs(files.outputs.publish_results({str(output): {"availability": ("available", None)}})), asyncio.CancelledError("collection interrupted")

    monkeypatch.setattr(file_session_module, "collect_results", interrupted)
    with pytest.raises(asyncio.CancelledError, match="collection interrupted"):
        (run.wait if detached else run.run)()
    assert run.state is RunState.FINISHED
    assert run.record.return_code == 0
    assert run.file_state is RunFileState.COLLECTING
    assert run.record.file_failure_phase is None
    assert run.record.files.outputs.stdout.availability_state == "available"

    if tracked:
        assert manager.store.get(run.id).files == run.record.files


@pytest.mark.parametrize("mode", ["local", "shared", "remote"])
def test_collection_transfer_policy_comes_from_committed_manifest(tmp_path, monkeypatch, mode):
    from kkrunner.files.manifest import FileManifest, FileMapping
    from kkrunner.runs.processing import finish_files
    from kkrunner.targets import LocalTarget, SshTarget

    target = LocalTarget() if mode == "local" else SshTarget("cluster")
    mapping = None if mode == "local" else FileMapping(
        str(tmp_path), "/remote", shared_filesystem=mode == "shared",
    )
    files = FileManifest(mapping=mapping)
    record = RunRecord.new(
        directory=tmp_path, target=target, files=files,
    ).update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    events = []

    def discover(target, files, *, require_outputs, local_stream_decision):
        assert require_outputs and local_stream_decision is None
        events.append("discover")
        return files, OSError("discovery started")

    def restore(target, files):
        events.append("restore")
        return files

    monkeypatch.setattr(file_session_module, "validate_collection", restore)
    monkeypatch.setattr(file_session_module, "discover_results", discover)
    confirmed, error = finish_files(record, retrieve_ended=False)
    expected = []
    if mode == "remote":
        assert error is None
        assert confirmed is record
        assert confirmed.file_state is RunFileState.DISCOVERING
    else:
        expected.extend(("restore", "discover"))
        assert isinstance(error, OSError)
        assert confirmed.file_failure_phase is FailurePhase.DISCOVERY
    assert events == expected


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("target_kind", ["local", "remote", "shared"])
def test_skipped_collection_classifies_only_existing_file_failures(tmp_path, failed, target_kind):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.manifest import FileMapping
    from kkrunner.runs import processing
    from kkrunner.targets import LocalTarget, SshTarget

    target = LocalTarget() if target_kind == "local" else SshTarget("cluster")
    mapping = None if target_kind == "local" else FileMapping(
        str(tmp_path), "/remote", shared_filesystem=target_kind == "shared",
    )
    files = FileManifest(mapping=mapping, outputs=named_outputs(
        stdout=FileEntry(str(tmp_path / "out"), availability_state="failed" if failed else "pending",
                         availability_message="existing error" if failed else None)))
    fields = processing.skipped_collection_fields(target, files)
    assert fields["file_state"] == (RunFileState.FAILED if failed else RunFileState.DONE)
    assert fields["file_failure_phase"] == (
        (FailurePhase.DOWNLOAD if target_kind == "remote" else FailurePhase.FILES) if failed else None
    )
    assert fields["files"].outputs.stdout.availability_state == ("failed" if failed else "skipped")


@pytest.mark.parametrize("publication", [None, False, True])
def test_refresh_respects_publication_evidence_and_file_ownership(tmp_path, monkeypatch, publication):
    from kkrunner.backends.config import BackendConfig

    manager = RunManager(MemoryRunStore())
    record = RunRecord.new(directory=tmp_path, backend=BackendConfig("direct"))
    record = record.update_files(file_state=RunFileState.PREPROCESSING).begin_submission()
    record = manager.store.save(record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="job"))
    status = ExecutionStatus(RunState.FINISHED, output_pending=publication)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", lambda *_: (status,))
    lock = manager.store.observation_lock(record)
    assert lock.acquire(blocking=False)
    try:
        observed, = manager.refresh((record,))
        assert observed.state == RunState.FINISHED
        assert observed.file_state == (RunFileState.DISCOVERING if publication is False else RunFileState.WAITING)
    finally:
        lock.release()
    recovered, = manager.refresh((observed,))
    assert recovered.file_state == (RunFileState.WAITING if publication is True else RunFileState.DONE)
    assert recovered.return_code is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Direct status requires a verifiable process identity")
@pytest.mark.parametrize("backend", (DirectBackend, SupervisedBackend))
@pytest.mark.parametrize("tracked", (False, True))
def test_refresh_observes_native_exit_while_listener_is_stalled(tmp_path, monkeypatch, backend, tracked):
    import time

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    gate = tmp_path / "start"
    entered = Event()
    release = Event()

    def listener(text, kind):
        if "ready" in text:
            entered.set()
            assert release.wait(10), "Output listener was not released"

    client = execution_configuration(backend)
    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else None
    run = configured_run(client, 
        ExecutionSpec.from_declarations(
            (sys.executable, "-c",
                       "from pathlib import Path; import time, sys\n"
                       "while not Path('start').exists(): time.sleep(.01)\n"
                       "print('ready', flush=True); sys.exit(7)"),directory=tmp_path, output_file="stdout"),
        tracked=manager if tracked else False, detached=False, output_listener=listener,
    )
    from concurrent.futures import ThreadPoolExecutor
    accepted = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run.run, on_submitted=lambda _: accepted.set())
        try:
            assert accepted.wait(5)
            assert run.refresh() == RunState.RUNNING
            gate.touch()
            assert entered.wait(5)
            deadline = time.monotonic() + 5
            while not run.refresh().is_terminal:
                assert time.monotonic() < deadline, "Native process exit was not observable"
                time.sleep(.01)
            assert run.state.is_terminal
            assert run.file_state in (RunFileState.WAITING, RunFileState.DISCOVERING)
            assert run.record.is_active
            if tracked:
                assert run.record.state.is_terminal
        finally:
            gate.touch()
            release.set()
        outcome = future.result(timeout=5)
    assert outcome.return_code == 7
    assert run.state == RunState.FAILED
    assert run.refresh() == RunState.FAILED


def test_failed_wait_keeps_original_error_when_backend_status_is_unavailable(tmp_path, monkeypatch):
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec.from_declarations((sys.executable, "-c", "pass"),directory=str(tmp_path)), tracked=False,
    )

    def fail_run(*, on_submitted=None, **kwargs):
        from kkrunner.execution import ExecutionStatus
        run._record_native(ExecutionStatus(RunState.RUNNING))
        on_submitted()
        run._observation_lost("original execution failure")
        raise ValueError("original execution failure")
    monkeypatch.setattr(run, "_execute_native", fail_run)
    with pytest.raises(ValueError, match="original execution failure"):
        run.run()
    assert run.state == RunState.UNKNOWN
    assert run.record.failure_phase is None
    assert run.record.message == "original execution failure"
    assert str(run.exception) == "original execution failure"


def test_unknown_native_outcome_never_calls_processor(tmp_path, monkeypatch):
    processed = []
    from kkrunner import Run
    runner = Run.create(ExecutionSpec.from_declarations(
        ("unused",), directory=tmp_path, output_file="out.txt",
    ), backend=SupervisedBackend, detached=True, process_result=processed.append)
    monkeypatch.setattr(runner, "_submit_native",
                        lambda *args, **kwargs: ("native", ExecutionStatus(RunState.QUEUED), None))

    async def observe(*args, **kwargs):
        return ExecutionStatus(RunState.UNKNOWN), None, None

    monkeypatch.setattr(runner, "_observe_native", observe)
    outcome = runner.run()
    assert outcome.return_code is None and outcome.files is None
    assert runner.state == RunState.UNKNOWN and runner.result is outcome
    assert runner.record.failure_phase is None and not processed


@pytest.mark.parametrize("route, state, code", [
    ("cancelled", RunState.CANCELLED, None),
    ("sync_failure", RunState.FAILED, 17),
    ("shared_failure", RunState.FAILED, 17),
    ("remote_failure", RunState.FINISHED, 0),
])
def test_collection_keeps_native_outcome_and_existing_file_diagnostics(tmp_path, monkeypatch, route, state, code):
    from kkrunner.files import availability
    from kkrunner.targets import SshTarget

    manager = RunManager(RunStore(tmp_path / "runs"))
    remote = route in ("shared_failure", "remote_failure")
    client = execution_configuration(SupervisedBackend, target=SshTarget("cluster") if remote else None)
    path = tmp_path / "run.out"
    path.write_text("diagnostic")
    files = FileManifest(outputs=named_outputs(stdout=FileEntry(
        path, "/remote/run.out" if remote else None, availability_state="pending")),
        mapping=FileMapping(tmp_path, "/remote", shared_filesystem=route == "shared_failure") if remote else None)
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path,
        target=client.target, backend=client.backend, remote_directory="/remote" if remote else None,
        files=files, processing_required=not remote))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                           execution=record.execution.submitted("native-job"))
    if remote:
        files = files.with_outputs(files.outputs.publish_results({
            str(path): {"availability": ("failed", "file observation failed")}}))
        record = save_snapshot(record, files=files)

    def call(target, operation, identity):
        assert operation.method == "acknowledge" and identity == "native-job"
        return True
    monkeypatch.setattr(type(client.target), "call", call)
    if route == "sync_failure":
        def fail_sync(path, fingerprint):
            raise OSError("cannot synchronize diagnostic")
        monkeypatch.setattr(availability, "sync_file_data", fail_sync)

    phase = FailurePhase.EXECUTION if state == RunState.FAILED else None
    saved = manager.collect_files(record.update_native(ExecutionStatus(
        state, return_code=code, failure_phase=phase, message="native outcome")))
    assert (saved.state, saved.return_code, saved.failure_phase, saved.message) == (
        state, code, phase, "native outcome")
    assert path.read_text() == "diagnostic"
    if route == "cancelled":
        assert saved.file_state == RunFileState.DONE
        assert saved.files.outputs.stdout.version.is_current(path)
    else:
        assert saved.file_state == RunFileState.FAILED
        assert saved.file_failure_phase == (FailurePhase.FILES if route == "sync_failure" else FailurePhase.DISCOVERY)
        assert ("cannot synchronize diagnostic" if route == "sync_failure" else "file observation failed") in saved.file_message
        assert saved.files.outputs.captured_at is None
    assert manager.store.get(record.id) == saved
