"""The execution outcome and client file lifecycle are independent."""

import asyncio
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import sys

import pytest

from ._helpers import save_snapshot

from kkrunner.execution import ExecutionStatus
from kkrunner.files.availability import capture_result_files
from kkrunner import ExecutionSpec, MemoryRunStore, RunFileState, RunManager, RunState, RunStore
from kkrunner.backends import DirectBackend
from kkrunner.client import ExecutionClient
from kkrunner.runs import DuplicateSubmissionError
from kkrunner.execution import FailurePhase
from kkrunner.runs.records import RunRecord


@pytest.mark.parametrize("durable", [False, True])
def test_cancelled_execution_keeps_its_file_reservation(tmp_path, durable):
    store = RunStore(tmp_path / "records") if durable else MemoryRunStore()
    manager = RunManager(store)
    record = manager.new_record(directory=tmp_path)
    cancelled = replace(record, state=RunState.CANCELLED, file_state=RunFileState.DISCOVERING)
    store.save(cancelled)
    assert store.get(record.id).state is RunState.CANCELLED
    assert store.runs(active=True) == (cancelled,)
    completed = store.update(cancelled, lambda latest: replace(latest, file_state=RunFileState.POSTPROCESSED))
    assert completed.state is RunState.CANCELLED
    assert store.runs(active=True) == ()
    assert store.runs(active=False) == (completed,)


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("code", [0, 7])
def test_processor_receives_native_outcome(tmp_path, tracked, code):
    manager = RunManager(MemoryRunStore()) if tracked else False
    states = []
    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec((sys.executable, "-c", f"raise SystemExit({code})"), directory=tmp_path),
        tracked=manager, process_result=lambda outcome: states.append((outcome.state, outcome.return_code)),
    )
    run.run()
    expected = RunState.FINISHED if code == 0 else RunState.FAILED
    assert states == [(expected, code)]
    assert run.state is expected
    assert run.file_state is RunFileState.POSTPROCESSED
    if tracked:
        record = manager.store.get(run.id)
        assert record.state is expected
        assert record.file_state is RunFileState.POSTPROCESSED


@pytest.mark.parametrize("tracked", [False, True])
def test_processor_failure_does_not_change_successful_execution(tmp_path, tracked):
    manager = RunManager(MemoryRunStore()) if tracked else False

    def fail(outcome):
        assert outcome.state is RunState.FINISHED
        raise ValueError("Cannot parse output")

    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec((sys.executable, "-c", "pass"), directory=tmp_path),
        tracked=manager, process_result=fail,
    )
    with pytest.raises(ValueError, match="Cannot parse"):
        run.run()
    assert run.result is None
    assert run.state is RunState.FINISHED
    assert run.return_code == 0
    assert run.file_state is RunFileState.FAILED
    assert run.file_failure_phase is FailurePhase.POSTPROCESSING
    if tracked:
        record = manager.store.get(run.id)
        assert record.state is RunState.FINISHED
        assert record.failure_phase is None
        assert record.file_state is RunFileState.FAILED
        assert record.file_failure_phase is FailurePhase.POSTPROCESSING
        failed = record
        assert manager.retry_postprocessing(record, lambda outcome: outcome.return_code) == 0
        record = manager.store.get(run.id)
        assert record.state is RunState.FINISHED
        assert record.file_state is RunFileState.POSTPROCESSED
        # A previously opened Run and an old record must see the retry.
        assert manager.refresh((failed,)) == (record,)
        assert run.refresh() is RunState.FINISHED
        assert run.file_state is RunFileState.POSTPROCESSED
        assert run.file_failure_phase is None
        assert run.file_message is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Independent native cancellation needs Linux identity")
def test_second_client_cancellation_preserves_file_ownership_and_processing(tmp_path):
    root = tmp_path / "records"
    first, second = RunManager(RunStore(root)), RunManager(RunStore(root))
    entered, release = Event(), Event()
    processed = []
    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec((sys.executable, "-c", "import time; print('partial', flush=True); time.sleep(20)"),
                      directory=tmp_path, output_file="output"),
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
            conflict = second.new_record(directory=tmp_path, files=run.files)
            with pytest.raises(DuplicateSubmissionError):
                second.reserve(conflict)
        finally:
            release.set()
        future.result(timeout=10)
    final = second.store.get(run.id)
    assert final.state is RunState.CANCELLED
    assert final.file_state is RunFileState.POSTPROCESSED
    assert final.return_code is not None
    assert processed == [RunState.CANCELLED]
    assert second.store.runs(active=True) == ()

def test_native_exit_waits_for_backend_output_publication(tmp_path, monkeypatch):
    from kkrunner.execution import ExecutionStatus

    manager = RunManager(MemoryRunStore())
    record = manager.store.save(manager.new_record(directory=tmp_path))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING)
    with monkeypatch.context() as patch:
        def unexpected_lock(*args):
            pytest.fail("Native-only observations must not acquire file ownership")

        patch.setattr(manager.store, "observation_lock", unexpected_lock)
        record = manager.update(record, ExecutionStatus(RunState.RUNNING))
        record = manager.update(record, ExecutionStatus(RunState.FINISHED, return_code=0, output_pending=True))
    assert record.state is RunState.FINISHED
    assert record.file_state is RunFileState.WAITING
    assert record.is_active
    record = manager.update(record, ExecutionStatus(RunState.FINISHED, return_code=0))
    assert record.file_state is RunFileState.DISCOVERING
    assert record.is_active


def test_output_publication_failure_does_not_change_native_exit(tmp_path):
    from kkrunner.execution import ExecutionStatus

    manager = RunManager(MemoryRunStore())
    record = manager.store.save(manager.new_record(directory=tmp_path))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING)
    record = manager.update(record, ExecutionStatus(RunState.FINISHED, return_code=0, file_error="disk full"))
    assert record.state is RunState.FINISHED
    assert record.return_code == 0
    assert record.failure_phase is None
    assert record.file_state is RunFileState.FAILED
    assert record.file_failure_phase is FailurePhase.OUTPUT
    assert record.file_message == "disk full"
    assert not record.is_active


@pytest.mark.parametrize("marker", [True, False])
def test_dead_supervisor_reports_failed_publication_without_losing_exit(tmp_path, monkeypatch, marker):
    import json
    from kkrunner.backends.implementations.supervised import backend
    from kkrunner.execution import ExecutionStatus

    if marker:
        (tmp_path / "active").write_text(json.dumps({
            "state": "finished", "return_code": 0, "output_pending": True,
        }))
    monkeypatch.setattr(backend, "decode_handle", lambda _: {
        "kind": "kkrunner", "receipt_id": "test", "socket_path": str(tmp_path / "socket"),
        "identity": {},
    })
    monkeypatch.setattr(backend.mailbox, "read_outcome", lambda _: None)
    from types import SimpleNamespace
    monkeypatch.setattr(backend, "ProcessIdentity", SimpleNamespace(
        from_dict=lambda _: SimpleNamespace(is_running=lambda: False),
    ))
    facts = backend.SupervisedBackend.status(["test"])[0]
    assert facts["state"] == ("finished" if marker else "unknown")
    assert not facts.get("output_pending")
    assert facts["file_error"]

    manager = RunManager(MemoryRunStore())
    record = manager.store.save(manager.new_record(directory=tmp_path))
    record = save_snapshot(record, state=RunState.FINISHED,
                                return_code=0, file_state=RunFileState.WAITING)
    record = manager.update(record, ExecutionStatus(
        RunState(facts["state"]), return_code=facts.get("return_code"), file_error=facts["file_error"],
    ))
    assert record.state == RunState.FINISHED
    assert record.return_code == 0
    assert record.file_state == RunFileState.FAILED
    assert not record.is_active


def test_confirmed_failed_exit_is_not_overwritten_by_late_cancellation(tmp_path):
    manager = RunManager(MemoryRunStore())
    record = manager.store.save(manager.new_record(directory=tmp_path))
    record = save_snapshot(record, state=RunState.FAILED, return_code=7,
                           file_state=RunFileState.DISCOVERING)
    assert record.update_native(ExecutionStatus(RunState.CANCELLED)) == record


def test_cannot_finalize_files_of_running_execution(tmp_path):
    manager = RunManager(MemoryRunStore())
    record = save_snapshot(manager.store.save(manager.new_record(directory=tmp_path)),
                                state=RunState.RUNNING, file_state=RunFileState.WAITING)
    with pytest.raises(ValueError, match="confirmed terminal execution state"):
        manager.complete(record, ExecutionStatus(RunState.RUNNING))
    assert manager.store.get(record.id) == record


def test_wait_raises_if_another_observer_failed_file_collection(tmp_path):
    manager = RunManager(MemoryRunStore())
    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec((sys.executable, "-c", "pass"), directory=tmp_path),
        tracked=manager, detached=True,
    )
    run.submit()
    save_snapshot(
        run.record,
        state=RunState.FINISHED,
        return_code=0,
        file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.DOWNLOAD,
        file_message="test transfer failure",
    )
    with pytest.raises(RuntimeError, match="test transfer failure"):
        run.wait()


def test_refresh_status_uses_one_record_snapshot(tmp_path, monkeypatch):
    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec((sys.executable, "-c", "pass"), directory=tmp_path),
    )
    job = run
    run._record_native(ExecutionStatus(RunState.RUNNING), backend_id="native-id")
    before = run.record

    def unexpected(_):
        pytest.fail("Native identity must come from the observed record")

    async def status(backend_id):
        assert backend_id == before.execution.backend_id
        run._record_native(ExecutionStatus(RunState.FINISHED, return_code=0))
        return ExecutionStatus(RunState.RUNNING)

    monkeypatch.setattr(type(run), "backend_id", property(unexpected))
    monkeypatch.setattr(job._binding, "status", status)
    assert run.refresh() is RunState.FINISHED
    assert run.record.return_code == 0


def test_lost_publisher_preserves_known_job_exit(tmp_path, monkeypatch):
    from kkrunner.execution import ExecutionStatus

    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec((sys.executable, "-c", "pass"), directory=tmp_path),
        tracked=False,
    )
    job = run

    async def pending(backend_id):
        return ExecutionStatus(RunState.FINISHED, return_code=0, output_pending=True)

    async def lost(backend_id):
        return ExecutionStatus(RunState.UNKNOWN, file_error="publisher lost")

    run._record_native(ExecutionStatus(RunState.RUNNING), backend_id="native-id")
    monkeypatch.setattr(job._binding, "status", pending)
    assert run.refresh() is RunState.FINISHED
    assert run.record.observed_status().output_pending
    monkeypatch.setattr(job._binding, "status", lost)
    assert run.refresh() is RunState.FINISHED
    status = run.record.observed_status()
    assert status.state == RunState.FINISHED
    assert status.return_code == 0
    assert not status.output_pending
    assert status.file_error == "publisher lost"
    run.close()


@pytest.mark.parametrize("observe", ["update", "refresh"])
def test_missing_output_is_not_ready_after_collection(tmp_path, observe):
    from kkrunner.files import FileManifest, FileEntry
    from kkrunner.execution import ExecutionStatus

    manager = RunManager(MemoryRunStore())
    record = manager.store.save(manager.new_record(directory=tmp_path, processing_required=True,
        files=FileManifest(stdout=FileEntry(local_path=str(tmp_path / "out")))))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING)
    status = ExecutionStatus(RunState.FINISHED, return_code=0)
    if observe == "update":
        pending = manager.update(record, status)
        assert pending.file_state == RunFileState.DISCOVERING
        assert pending.files == record.files
        saved = manager.collect_files(pending)
    else:
        from kkrunner.support.async_utils import run_coro_sync
        saved = run_coro_sync(manager._observe_async(record, status, client=manager.client_for(record)))
    assert saved.state == RunState.FINISHED
    assert saved.file_state == RunFileState.FAILED
    assert saved.file_failure_phase == FailurePhase.DISCOVERY
    assert saved.files.captured_at is None


def test_late_publication_error_cannot_undo_confirmed_collection(tmp_path):
    from kkrunner.execution import ExecutionStatus

    manager = RunManager(MemoryRunStore())
    record = save_snapshot(manager.store.save(manager.new_record(directory=tmp_path)),
                                state=RunState.FINISHED, return_code=0,
                                file_state=RunFileState.DISCOVERING)
    status = ExecutionStatus(RunState.UNKNOWN, file_error="receipt missing")
    assert manager.update(record, status) == record


def test_capture_discovery_failure_does_not_freeze_partial_manifest(tmp_path):
    from kkrunner.files import FileManifest, FileEntry
    from kkrunner.files.availability import capture_result_files

    first, second = tmp_path / "present", tmp_path / "missing"
    first.write_text("available")
    files = FileManifest(outputs=(FileEntry(local_path=str(first)), FileEntry(local_path=str(second))))
    captured = capture_result_files(files)
    assert captured.failed_files
    assert captured.captured_at is None
    assert not captured.output_versions


def test_processing_does_not_read_skipped_artifacts_from_old_run(tmp_path):
    from kkrunner.files import FileManifest, FileEntry

    output, error = tmp_path / "out", tmp_path / "err"
    output.write_text("unrelated old output")
    error.write_text("unrelated old error")
    manager = RunManager(MemoryRunStore())
    record = manager.store.save(manager.new_record(directory=tmp_path, processing_required=True,
        files=FileManifest(
            stdout=FileEntry(local_path=str(output), availability_state="skipped"),
            stderr=FileEntry(local_path=str(error), availability_state="skipped"),
        )))
    record = save_snapshot(
        record,
        state=RunState.CANCELLED,
        file_state=RunFileState.READY,
        files=capture_result_files(record.files),
    )
    assert record.file_state == RunFileState.READY
    assert record.files.captured_at is not None
    assert not record.files.output_versions
    assert manager.retry_postprocessing(record, lambda outcome: (
        outcome.state, outcome.output_file, outcome.error_file,
    )) == (RunState.CANCELLED, None, None)


def test_confirmed_local_collection_does_not_require_backend_identity(tmp_path, monkeypatch):
    from kkrunner.backends import BackendConfig
    from kkrunner.files import FileManifest, FileEntry

    output = tmp_path / "out"
    output.write_text("finished output")
    manager = RunManager(MemoryRunStore())
    record = manager.store.save(manager.new_record(directory=tmp_path, processing_required=True,
        backend=BackendConfig("not-installed"),
        files=FileManifest(stdout=FileEntry(local_path=str(output)))))
    record = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                                file_state=RunFileState.DISCOVERING)
    assert not record.execution.available
    assert record.execution.backend_id is None
    monkeypatch.setattr(manager, "client_for", lambda *_: pytest.fail("No execution client needed"))
    monkeypatch.setattr(RunRecord, "update_native",
                        lambda *a, **k: pytest.fail("No new native observation"))
    # A stale collecting snapshot must not re-publish native facts, even
    # when another owner is currently collecting the results.
    latest = save_snapshot(record, message="newer native diagnostic")
    with manager.store.observation_lock(record):
        assert manager.refresh((record,)) == (latest,)
    saved, = manager.refresh((record,))
    assert saved.file_state == RunFileState.READY
    assert saved.message == latest.message
    assert saved.files.captured_at is not None
    assert manager.retry_postprocessing(saved, lambda outcome: outcome.output_file) == str(output)
    assert manager.refresh((record,))[0].file_state == RunFileState.POSTPROCESSED


def test_collect_files_uses_current_record_and_requires_ownership(tmp_path, monkeypatch):
    from kkrunner.backends import BackendConfig
    from kkrunner.files import FileManifest, FileEntry

    output = tmp_path / "out"
    output.write_text("finished output")
    manager = RunManager(MemoryRunStore())
    stale = manager.store.save(manager.new_record(directory=tmp_path, processing_required=True,
        backend=BackendConfig("not-installed"),
        files=FileManifest(stdout=FileEntry(local_path=str(output)))))
    record = save_snapshot(stale, state=RunState.FINISHED, return_code=0,
                                file_state=RunFileState.DISCOVERING)
    monkeypatch.setattr(manager, "client_for", lambda *_: pytest.fail("No execution client needed"))
    with manager.store.observation_lock(record):
        with pytest.raises(RuntimeError, match="live client"):
            manager.collect_files(stale)
    from kkrunner import ProcessingPending
    with pytest.raises(ProcessingPending, match="collect_files"):
        manager.attach(stale)
    monkeypatch.setattr(RunRecord, "update_native",
                        lambda *a, **k: pytest.fail("No new native observation"))
    saved = manager.collect_files(stale)
    assert saved.file_state == RunFileState.READY
    assert saved.files.captured_at is not None
    assert manager.collect_files(saved) == saved
    assert manager.retry_postprocessing(saved, lambda outcome: outcome.output_file) == str(output)


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("process", [False, True])
def test_fresh_run_only_exposes_captured_output(tmp_path, monkeypatch, tracked, process):
    from kkrunner import ExecutionSpec
    from kkrunner.backends import DirectBackend
    from kkrunner.client import ExecutionClient
    from kkrunner.files.availability import capture_result_files

    output = tmp_path / "out"
    output.write_text("unrelated old output")
    manager = RunManager(MemoryRunStore()) if tracked else False
    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec((sys.executable, "-c", "pass"), directory=tmp_path, output_file=output),
        tracked=manager, process_result=(lambda outcome: outcome) if process else None,
    )

    from kkrunner.client.file_session import FileSession

    async def finalize(session, status, **kwargs):
        # A collection policy can skip an output even when a local path exists.
        assert run._file_session is None
        session._files = capture_result_files(
            session.files.with_file_availabilities({str(output): ("skipped", None)}), require_outputs=False,
        )
        return session.files

    monkeypatch.setattr(FileSession, "finalize_async", finalize)
    result = run.run()
    assert result.state == RunState.FINISHED
    assert result.return_code == 0
    assert result.output_file is None
    assert run.file_state == (RunFileState.POSTPROCESSED if process else RunFileState.DONE)
    if tracked:
        from kkrunner.runs.processing import captured_outcome
        record = manager.store.get(run.id)
        assert captured_outcome(record.files, record) == result


@pytest.mark.parametrize("tracked", [False, True])
def test_normal_completion_does_not_import_local_files(tmp_path, monkeypatch, tracked):
    from kkrunner.files import availability
    def unexpected(*args, **kwargs):
        pytest.fail("Normal file collection must not use the historical import path")

    monkeypatch.setattr(availability, "capture_result_files", unexpected)
    manager = RunManager(MemoryRunStore()) if tracked else False
    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec((sys.executable, "-c", "print('output')"), directory=tmp_path,
                      output_file="out"),
        tracked=manager,
    )
    result = run.run()
    assert result.return_code == 0
    assert run.file_state == RunFileState.DONE
    assert run.files.captured_at is not None
    assert len(run.files.output_versions) == 1
    assert (tmp_path / "out").read_text() == "output\n"
    if tracked:
        assert manager.store.get(run.id).files == run.files


def test_recovered_collection_does_not_import_local_files(tmp_path, monkeypatch):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files import availability

    output = tmp_path / "out"
    output.write_text("finished")
    manager = RunManager(MemoryRunStore())
    record = manager.store.save(manager.new_record(directory=tmp_path,
        files=FileManifest(stdout=FileEntry(output))))
    record = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                                file_state=RunFileState.DISCOVERING)
    monkeypatch.setattr(availability, "capture_result_files",
                        lambda *a, **k: pytest.fail("collection must not import"))
    completed = manager.collect_files(record)
    assert completed.file_state == RunFileState.DONE
    assert len(completed.files.output_versions) == 1
    assert completed.files.output_versions[0].is_current()


@pytest.mark.parametrize("tracked", [False, True])
def test_detached_submission_releases_staging_session(tmp_path, tracked, monkeypatch):
    import weakref
    from kkrunner.client.file_session import FileSession

    manager = RunManager(MemoryRunStore()) if tracked else False
    spec = ExecutionSpec((sys.executable, "-c", "print('output')"), directory=tmp_path,
                         output_file="out")
    run = ExecutionClient(DirectBackend).create_run(spec, tracked=manager, detached=True)
    assert run._file_session is None
    sessions = []
    original_init = FileSession.__init__

    def initialize(session, *args, **kwargs):
        original_init(session, *args, **kwargs)
        sessions.append(weakref.ref(session))

    monkeypatch.setattr(FileSession, "__init__", initialize)
    run.submit()
    assert run._file_session is None
    assert len(sessions) == 1 and sessions[0]() is None
    assert run.spec is spec
    opened = []
    original = FileSession.from_attachment

    def open_session(*args):
        assert run.state.is_terminal
        opened.append(run.files)
        return original(*args)

    monkeypatch.setattr(FileSession, "from_attachment", staticmethod(open_session))
    assert run.wait().return_code == 0
    assert len(opened) == 1
    assert run._file_session is None
    assert (tmp_path / "out").read_text() == "output\n"
    assert run.spec is spec
    assert (run.files.output_versions[0].digest is not None) == tracked
    assert run.files.output_versions[0].is_current()


def test_wait_resumes_latest_collection_manifest(tmp_path, monkeypatch):
    from kkrunner.client.file_session import FileSession
    from kkrunner.files import FileEntry, FileSpec

    first = RunManager(MemoryRunStore())
    second = RunManager(first.store)
    pattern = str(tmp_path / "part-*.dat")
    original = str(tmp_path / "part-one.dat")
    unrelated = str(tmp_path / "part-later.dat")
    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec((sys.executable, "-c", "pass"), directory=tmp_path,
                      output_files=(FileSpec(pattern),)),
        tracked=first, detached=True,
    )
    run.submit()
    # A previous owner has finished discovery but has not yet captured the
    # manifest. The original submitter must not start discovery again.
    with open(original, "w") as stream:
        stream.write("original")
    manifest = run.record.files.with_file_availabilities({pattern: ("available", None)})
    manifest = replace(manifest, outputs=(
        *manifest.outputs, FileEntry(original, availability_state="available", discovered=True),
    ))
    saved = save_snapshot(
        run.record, state=RunState.FINISHED, return_code=0,
        file_state=RunFileState.COLLECTING, files=manifest,
    )
    assert run._file_session is None
    opened = []
    original_open = FileSession.from_attachment

    def open_session(target, execution, files):
        assert files == saved.files
        assert execution == saved.execution
        opened.append(files)
        return original_open(target, execution, files)

    monkeypatch.setattr(FileSession, "from_attachment", staticmethod(open_session))
    with open(unrelated, "w") as stream:
        stream.write("not part of this collection")
    run.wait()
    assert opened == [saved.files]
    assert run._file_session is None
    completed = first.store.get(run.id)
    assert completed.file_state == RunFileState.DONE
    assert {str(version.path) for version in completed.files.output_versions} == {original}


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("pending", [False, True])
def test_manager_cancel_records_publication_without_collecting_files(tmp_path, monkeypatch, remote, pending):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.client.file_session import FileSession
    from kkrunner.files import FileEntry, FileManifest, FileMapping
    from kkrunner.execution import ExecutionStatus
    from kkrunner.targets import LocalTarget, SshTarget

    target = SshTarget("cluster") if remote else LocalTarget()
    manager = RunManager(MemoryRunStore())
    client = ExecutionClient(SupervisedBackend, target=target)
    output = tmp_path / "out"
    record = manager.store.save(manager.new_record(
        directory=tmp_path, remote_directory="/work" if remote else None,
        target=target, backend=client.backend, processing_required=True,
        files=FileManifest(
            stdout=FileEntry(output, "/work/out" if remote else None),
            mapping=FileMapping(tmp_path, "/work") if remote else None,
        ),
    ))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                                execution=record.execution.submitted("native-job"))

    async def cancel(target, operation, identity):
        assert operation.method == "cancel"
        assert identity == "native-job"
        return {"state": "cancelled", "return_code": -15, "output_pending": pending}

    async def unexpected(*args, **kwargs):
        pytest.fail("Cancellation must not collect files or acknowledge the result")

    monkeypatch.setattr(type(target), "call", cancel)
    monkeypatch.setattr(manager, "client_for", lambda _: pytest.fail("No client is needed"))
    monkeypatch.setattr(FileSession, "finalize_async", unexpected)
    cancelled = manager.cancel(record.id)
    assert cancelled.state == RunState.CANCELLED
    assert cancelled.return_code == -15
    assert cancelled.file_state == (RunFileState.WAITING if pending else RunFileState.DISCOVERING)
    assert cancelled.files.captured_at is None
    assert cancelled.is_active
    assert manager.store.get(record.id) == cancelled
    assert manager.cancel(record.id) == cancelled


def test_file_completion_does_not_reinterpret_late_launch_failure(tmp_path):
    from kkrunner.files import FileEntry, FileManifest

    manager = RunManager(MemoryRunStore())
    output = tmp_path / "out"
    record = manager.store.save(manager.new_record(
        directory=tmp_path, files=FileManifest(
            stdout=FileEntry(output, availability_state="pending"),
        ),
    ))
    record = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                                file_state=RunFileState.DISCOVERING)
    # This delayed report contradicts the already confirmed native outcome.
    # It cannot establish that the collection should skip the output.
    current = manager.update(record, ExecutionStatus(RunState.FAILED, failure_phase=FailurePhase.LAUNCH))
    assert current.state == RunState.FINISHED
    assert current.return_code == 0
    assert current.failure_phase is None
    assert current.files == record.files
    assert current.file_state == RunFileState.DISCOVERING

    output.write_text("confirmed output")
    completed = manager.collect_files(current)
    assert completed.file_state == RunFileState.DONE
    assert completed.files.stdout.availability_state == "available"
    assert completed.files.output_versions[0].is_current()


@pytest.mark.parametrize("tracked", [False, True])
def test_local_close_failure_after_acceptance_preserves_native_state(tmp_path, monkeypatch, tracked):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.execution import ExecutionStatus

    manager = RunManager(MemoryRunStore()) if tracked else False
    run = ExecutionClient(SupervisedBackend).create_run(
        ExecutionSpec(("true",), directory=tmp_path), tracked=manager,
    )
    binding = run._binding

    async def accept(request, on_output, *, output_requested=None, submit_only=False, local_io=None, follow_options=None, detached=None):
        assert run.state == RunState.SUBMITTING
        return "accepted-job", ExecutionStatus(RunState.QUEUED)

    monkeypatch.setattr(binding, "submit", accept)
    if tracked:
        async def acknowledge(execution):
            assert execution.backend_id == "accepted-job"
            assert execution.submission_key is not None
            return True

        monkeypatch.setattr(run.client, "acknowledge_submission_async", acknowledge)

    from kkrunner.client.file_session import FileSession

    original_close = FileSession.close
    failed = False

    def close(session):
        nonlocal failed
        if not failed:
            failed = True
            raise OSError("local file session close failed")
        original_close(session)

    monkeypatch.setattr(FileSession, "close", close)
    with pytest.raises(OSError, match="local file session close failed"):
        run.submit()
    assert run.backend_id == "accepted-job"
    assert run.state == RunState.QUEUED
    assert run.file_state == RunFileState.WAITING
    if tracked:
        record = manager.store.get(run.id)
        assert record.state == RunState.QUEUED
        assert record.file_state == RunFileState.WAITING


@pytest.mark.parametrize("tracked", [False, True])
def test_live_missing_required_artifact_preserves_execution_outcome(tmp_path, tracked):
    manager = RunManager(MemoryRunStore()) if tracked else False
    run = ExecutionClient().create_run(
        ExecutionSpec((sys.executable, "-c", "pass"), directory=tmp_path,
                      output_files=("missing.dat",)),
        tracked=manager,
    )
    with pytest.raises(OSError, match="missing"):
        run.run()
    assert run.state == RunState.FINISHED
    assert run.return_code == 0
    assert run.file_state == RunFileState.FAILED
    assert run.file_failure_phase == FailurePhase.DISCOVERY
    if tracked:
        assert manager.store.get(run.id).file_failure_phase == FailurePhase.DISCOVERY


@pytest.mark.parametrize("processing_required", [False, True])
def test_reservation_recovers_local_collection_without_backend(tmp_path, monkeypatch, processing_required):
    from kkrunner.backends import BackendConfig
    from kkrunner.files import FileManifest, FileEntry

    output = tmp_path / "out"
    output.write_text("finished output")
    manager = RunManager(MemoryRunStore())
    manifest = FileManifest(stdout=FileEntry(local_path=str(output)))
    record = manager.store.save(manager.new_record(
        directory=tmp_path, processing_required=processing_required,
        backend=BackendConfig("not-installed"), files=manifest,
    ))
    record = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                                file_state=RunFileState.DISCOVERING)
    assert not record.execution.available
    monkeypatch.setattr(manager, "client_for", lambda *_: pytest.fail("No execution client needed"))
    competing = manager.new_record(directory=tmp_path, files=manifest)

    if processing_required:
        with pytest.raises(DuplicateSubmissionError):
            manager.reserve(competing, recover_conflicts=True)
    else:
        reserved = manager.reserve(competing, recover_conflicts=True)
        assert reserved.state == RunState.SUBMITTING

    saved = manager.store.get(record.id)
    assert saved.file_state == (RunFileState.READY if processing_required else RunFileState.DONE)
    assert saved.files.captured_at is not None
    assert output.read_text() == "finished output"

def test_owned_completion_preserves_new_native_diagnostic_without_extra_read(tmp_path, monkeypatch):
    first = RunManager(RunStore(tmp_path / "records"))
    peer = RunManager(RunStore(tmp_path / "records"))

    def process(outcome):
        current = peer.store.get(run.id)
        observed = peer.update(current, ExecutionStatus(
            RunState.FINISHED, return_code=0, message="late native diagnostic",
        ))
        assert observed.message == "late native diagnostic"
        assert observed.file_state == RunFileState.POSTPROCESSING

        def unexpected_read(*args):
            pytest.fail("Owned terminal completion should update the current record directly")

        monkeypatch.setattr(first.store, "get", unexpected_read)
        return outcome.return_code

    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec((sys.executable, "-c", "pass"), directory=tmp_path),
        tracked=first, process_result=process,
    )
    assert run.run() == 0
    completed = peer.store.get(run.id)
    assert completed.file_state == RunFileState.POSTPROCESSED
    assert completed.state == RunState.FINISHED
    assert completed.message == "late native diagnostic"
    assert run.record == completed


def test_group_refresh_reuses_client_for_completed_receipts(tmp_path, monkeypatch):
    from kkrunner.backends import SupervisedBackend

    manager = RunManager(RunStore(tmp_path / "records"))
    client = ExecutionClient(SupervisedBackend)
    records = []
    for identity in ("first", "second"):
        record = manager.reserve(manager.new_record(
            directory=tmp_path, target=client.target, backend=client.backend,
        ))
        records.append(save_snapshot(
            record, state=RunState.RUNNING,
            execution=record.execution.submitted(identity),
        ))

    clients, acknowledgements = [], []

    def client_for(record):
        clients.append(record.id)
        return client

    async def status(*executions):
        assert tuple(e.backend_id for e in executions) == ("first", "second")
        return tuple(ExecutionStatus(RunState.FINISHED, return_code=0) for _ in executions)

    async def acknowledge(execution):
        record = next(r for r in records if r.execution == execution)
        assert manager.store.get(record.id).file_state == RunFileState.DONE
        lock = manager.store.observation_lock(record)
        assert lock.acquire(blocking=False)
        lock.release()
        acknowledgements.append(execution.backend_id)
        return True

    monkeypatch.setattr(manager, "client_for", client_for)
    monkeypatch.setattr(client, "status_async", status)
    monkeypatch.setattr(client, "acknowledge_async", acknowledge)

    completed = manager.refresh(records)
    assert all(r.file_state == RunFileState.DONE for r in completed)
    assert clients == [records[0].id]
    assert acknowledgements == ["first", "second"]


@pytest.mark.parametrize("processing_required", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_live_and_recovered_collection_publish_same_file_progress(tmp_path, processing_required, missing):
    from kkrunner.files import FileManifest

    manager = RunManager(MemoryRunStore())
    live_dir = tmp_path / "live"
    saved_dir = tmp_path / "saved"
    live_dir.mkdir()
    saved_dir.mkdir()
    code = "pass" if missing else "open('result', 'w').write('result')"
    spec = ExecutionSpec((sys.executable, "-c", code), directory=live_dir,
                         output_files=("result",))
    live = ExecutionClient(DirectBackend).create_run(
        spec, tracked=manager, processing_required=processing_required,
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

    saved_spec = replace(spec, directory=str(saved_dir))
    if not missing:
        (saved_dir / "result").write_text("result")
    record = manager.store.save(manager.new_record(
        directory=saved_dir, files=FileManifest.from_spec(saved_spec),
        processing_required=processing_required,
    ))
    record = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                           file_state=RunFileState.DISCOVERING)
    recovered = manager.collect_files(record)
    assert recovered.file_state == live.file_state
    assert recovered.file_failure_phase == live.file_failure_phase
    assert recovered.files.outputs[0].availability_state == live.record.files.outputs[0].availability_state
    assert recovered.state == live.state == RunState.FINISHED
    assert recovered.return_code == live.return_code == 0
    assert bool(recovered.files.captured_at) == bool(live.record.files.captured_at)


@pytest.mark.parametrize("state,pending,error,observed", [
    (RunState.RUNNING, False, None, False),
    (RunState.UNKNOWN, False, None, False),
    (RunState.UNKNOWN, False, "lost publisher", True),
    (RunState.FINISHED, False, None, True),
    (RunState.FINISHED, False, "", True),
    (RunState.FINISHED, True, None, False),
    (RunState.FINISHED, True, "publisher error", False),
])
def test_file_publication_decision_controls_ownership(tmp_path, state, pending, error, observed):
    manager = RunManager(MemoryRunStore())
    record = manager.store.save(manager.new_record(directory=tmp_path))
    status = ExecutionStatus(state, output_pending=pending, file_error=error)
    assert status.publication_observed is observed
    record = record.update_native(status)
    with manager._observation_scope(record) as owned:
        assert (owned is not None) is (observed and state.is_terminal)
    lock = manager.store.observation_lock(record)
    assert lock.acquire(blocking=False)
    lock.release()


def test_independent_cancel_without_identity_uses_shared_capability_error(tmp_path, monkeypatch):
    from kkrunner.backends.contracts import UnsupportedCapability
    from kkrunner.targets import LocalTarget

    manager = RunManager(MemoryRunStore())
    client = ExecutionClient(DirectBackend)
    record = manager.reserve(manager.new_record(
        directory=tmp_path, target=client.target, backend=client.backend,
    ))

    async def unexpected(*args, **kwargs):
        pytest.fail("No native cancellation without an identity")

    monkeypatch.setattr(LocalTarget, "call", unexpected)
    with pytest.raises(UnsupportedCapability, match="No independent cancellation"):
        client.cancel(record.execution)
    with pytest.raises(UnsupportedCapability, match="No independent cancellation"):
        manager.cancel(record.id)
    assert manager.store.get(record.id) == record


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("decision", ["publication_error", "launch_failure", "captured"])
def test_known_collection_decision_needs_no_filesystem_session(tmp_path, monkeypatch, live, decision):
    from kkrunner.client.file_session import FileSession
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.files.availability import snapshot_result_files
    from kkrunner.runs.processing import collect_result_files
    from kkrunner.runs.records import RunRecord

    path = tmp_path / "out"
    files = FileManifest(stdout=FileEntry(path, availability_state="pending"))
    record = RunRecord.new(directory=tmp_path, files=files)
    if decision == "captured":
        files = snapshot_result_files(files.skip_pending_files())
        record = replace(record, files=files)
    status = (
        ExecutionStatus(RunState.FAILED, failure_phase=FailurePhase.LAUNCH)
        if decision == "launch_failure" else
        ExecutionStatus(RunState.FINISHED, return_code=0,
                        file_error="publisher lost" if decision == "publication_error" else None)
    )
    record = record.update_native(status)

    def unexpected(*args, **kwargs):
        pytest.fail("The committed producer decision needs no filesystem collection")
    monkeypatch.setattr(FileSession, "from_attachment", unexpected)
    closed = []

    class LiveSession:
        finalize_async = unexpected

        def close(self):
            closed.append(True)

    fields, error = asyncio.run(collect_result_files(
        record, session=LiveSession() if live else None,
    ))
    assert error is None
    assert closed == ([True] if live else [])
    if decision == "publication_error":
        assert fields["file_state"] == RunFileState.FAILED
        assert fields["file_failure_phase"] == FailurePhase.OUTPUT
        assert fields["files"].stdout.availability_state == "failed"
    else:
        assert fields["file_state"] == RunFileState.DONE
        assert fields["files"].stdout.availability_state == "skipped"


def test_publication_error_is_not_replaced_by_stream_cleanup_error(tmp_path):
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.runs.processing import collect_result_files

    record = RunRecord.new(
        directory=tmp_path,
        files=FileManifest(stdout=FileEntry(tmp_path / "out", availability_state="pending")),
    ).update_native(ExecutionStatus(RunState.FINISHED, return_code=0, file_error="publisher lost"))

    class BrokenSession:
        def close(self):
            raise OSError("close failed")

    fields, error = asyncio.run(collect_result_files(record, session=BrokenSession()))
    assert str(error) == fields["file_message"] == "publisher lost"
    assert fields["file_failure_phase"] == FailurePhase.OUTPUT
    assert fields["files"].stdout.availability_state == "failed"


def test_refresh_delegates_status_eligibility_to_client(tmp_path, monkeypatch):
    from kkrunner.backends.contracts import BackendCapability, UnsupportedCapability

    client = ExecutionClient(DirectBackend)
    manager = RunManager(MemoryRunStore())
    records = tuple(
        manager.reserve(manager.new_record(
            directory=tmp_path, target=client.target, backend=client.backend,
        )).update_native(ExecutionStatus(RunState.RUNNING), backend_id=identity)
        for identity in ("first", "second")
    )
    monkeypatch.setattr(DirectBackend, "_supports", DirectBackend._supports - {BackendCapability.STATUS})
    monkeypatch.setattr(manager, "client_for", lambda _: client)

    async def unexpected(*args, **kwargs):
        pytest.fail("Unsupported status query reached the target")

    monkeypatch.setattr(client, "_invoke", unexpected)
    with pytest.raises(UnsupportedCapability, match="no independent status query"):
        client.status(records[0].execution)

    query = client.status_async
    calls = []

    async def observe(*executions):
        calls.append(executions)
        return await query(*executions)

    monkeypatch.setattr(client, "status_async", observe)
    refreshed = manager.refresh(records)
    assert calls == [tuple(record.execution for record in records)]
    for before, after in zip(records, refreshed):
        assert after.state == RunState.UNKNOWN
        assert after.message == "This backend has no independent status query"
        assert after.execution == before.execution
        assert after.files == before.files
        assert after.file_state == before.file_state
        assert after.is_active
        assert manager.store.get(before.id) == after



@pytest.mark.parametrize("durable", [False, True])
def test_deferred_remote_collection_needs_no_history_transaction(tmp_path, monkeypatch, durable):
    import asyncio
    from kkrunner.targets import SshTarget
    from kkrunner.client.file_session import FileSession

    store = RunStore(tmp_path / "runs") if durable else MemoryRunStore()
    manager = RunManager(store)
    record = manager.reserve(manager.new_record(
        directory=tmp_path, target=SshTarget("cluster"), remote_directory="/work",
    ))
    record = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    assert record.file_state == RunFileState.DISCOVERING

    def unexpected(*args, **kwargs):
        pytest.fail("Unchanged collection must not open a session or update history")

    monkeypatch.setattr(store, "update", unexpected)
    monkeypatch.setattr(FileSession, "from_attachment", unexpected)
    with manager._history_edit(record) as current:
        assert manager._apply_file_observation(current) is current
        result, acknowledge = asyncio.run(manager._collect_observed_files_owned(
            current, retrieve_ended=False,
        ))
        assert result is current
        assert not acknowledge
    assert store.get(record.id) == record


def test_live_collection_keeps_classified_failure_and_original_exception(tmp_path, monkeypatch):
    import importlib
    run_module = importlib.import_module("kkrunner.runs.run")

    manager = RunManager(MemoryRunStore())
    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec((sys.executable, "-c", "pass"), directory=tmp_path),
        tracked=manager,
    )
    failure = OSError("raw transfer exception")

    async def collect(record, **kwargs):
        return dict(
            files=record.files, file_state=RunFileState.FAILED,
            file_failure_phase=FailurePhase.FILES,
            file_message="classified collection diagnostic",
        ), failure

    monkeypatch.setattr(run_module, "collect_result_files", collect)
    with pytest.raises(OSError) as exc:
        run.run()
    assert exc.value is failure
    saved = manager.store.get(run.id)
    assert saved.file_state == RunFileState.FAILED
    assert saved.file_failure_phase == FailurePhase.FILES
    assert saved.file_message == "classified collection diagnostic"
    assert saved.state == RunState.FINISHED
    assert saved.return_code == 0



@pytest.mark.parametrize("tracking", ["none", "memory", "disk"])
def test_live_collection_uses_record_owner_durability(tmp_path, monkeypatch, tracking):
    from kkrunner.client.file_session import FileSession

    store = None if tracking == "none" else (
        MemoryRunStore() if tracking == "memory" else RunStore(tmp_path / "runs")
    )
    finalize = FileSession.finalize_async
    calls = []

    async def observe(session, status, *, sync=True, **kwargs):
        calls.append(sync)
        return await finalize(session, status, sync=sync, **kwargs)

    monkeypatch.setattr(FileSession, "finalize_async", observe)
    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec((sys.executable, "-c", "pass"), directory=tmp_path),
        tracked=False if store is None else RunManager(store),
    )
    assert run.run().return_code == 0
    assert calls == [tracking == "disk"]
    assert run.record.durable is (tracking == "disk")


@pytest.mark.parametrize("mode", ["raw", "tracked", "processor", "validator"])
def test_local_regular_file_digest_capture_depends_on_consumer(tmp_path, monkeypatch, mode):
    from pathlib import Path
    from kkrunner.files import versions

    source, output = tmp_path / "input.dat", tmp_path / "out"
    source.write_text("input")
    original = versions.file_digest
    hashed = []

    def observe(path, **kwargs):
        hashed.append(Path(path).name)
        return original(path, **kwargs)

    monkeypatch.setattr(versions, "file_digest", observe)
    manager = RunManager(MemoryRunStore()) if mode == "tracked" else False
    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec((sys.executable, "-c", "print('output')"), directory=tmp_path,
                      input_file=source, output_file=output),
        tracked=manager, process_result=(lambda outcome: outcome) if mode == "processor" else None,
    )

    def validate(files):
        assert files.input_version(source).digest is not None

    result = run.run(validate_inputs=validate if mode == "validator" else None)
    assert result.return_code == 0
    assert result.input_file == str(source)
    assert result.output_file == str(output)
    assert run.files.captured_at is not None
    assert run.files.input_version(source).is_current()
    assert run.files.output_versions[0].is_current()
    expected = {"raw": [], "tracked": ["input.dat", "out"],
                "processor": [], "validator": ["input.dat"]}[mode]
    assert hashed == expected
    assert (run.files.input_version(source).digest is not None) == (mode in ("tracked", "validator"))
    assert (run.files.output_versions[0].digest is not None) == (mode == "tracked")


@pytest.mark.parametrize("validate", [False, True])
def test_local_auxiliary_input_tree_does_not_need_provenance_without_consumer(tmp_path, monkeypatch, validate):
    from kkrunner import FileSpec
    from kkrunner.files import versions

    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "data").write_text("payload")
    original = versions.directory_digest
    calls = []

    def observe(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(versions, "directory_digest", observe)
    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec((sys.executable, "-c", "from pathlib import Path; assert Path('tree/data').is_file()"),
                      directory=tmp_path, input_files=(FileSpec("tree", kind="directory"),)),
        tracked=False,
    )

    def validator(files):
        assert files.input_version(tree).digest == original(tree)

    assert run.run(validate_inputs=validator if validate else None).return_code == 0
    assert len(calls) == int(validate)
    version = run.files.input_version(tree)
    if validate:
        assert version.digest == original(tree)
    else:
        assert version is None


def test_interrupted_lazy_collection_preserves_concrete_file_progress(tmp_path, monkeypatch):
    from kkrunner.client.file_session import FileSession
    from kkrunner.files import FileEntry, FileManifest
    from kkrunner.runs.processing import collect_result_files

    path = tmp_path / "out"
    files = FileManifest(stdout=FileEntry(path, availability_state="pending"))
    record = RunRecord.new(directory=tmp_path, files=files).update_native(
        ExecutionStatus(RunState.FINISHED, return_code=0),
    ).update_files(file_state=RunFileState.COLLECTING)
    progress = files.with_file_availabilities({str(path): ("available", None)})
    saved = []

    async def interrupted(session, status, **kwargs):
        session._files = progress
        raise asyncio.CancelledError("collection interrupted")

    monkeypatch.setattr(FileSession, "finalize_async", interrupted)
    with pytest.raises(asyncio.CancelledError, match="collection interrupted"):
        asyncio.run(collect_result_files(record, publish_progress=lambda **fields: saved.append(fields)))
    assert saved == [dict(files=progress, file_state=RunFileState.COLLECTING)]


@pytest.mark.parametrize("detached", [False, True])
@pytest.mark.parametrize("tracked", [False, True])
def test_interrupted_collection_publishes_progress_before_failure(tmp_path, monkeypatch, detached, tracked):
    from kkrunner.client.file_session import FileSession

    manager = RunManager(MemoryRunStore()) if tracked else False
    output = tmp_path / "out"
    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec((sys.executable, "-c", "print('output')"), directory=tmp_path, output_file=output),
        tracked=manager, detached=detached,
    )
    if detached:
        run.submit()
        assert run._file_session is None

    closed = []
    close = FileSession.close

    def counted_close(session):
        closed.append(session)
        return close(session)

    monkeypatch.setattr(FileSession, "close", counted_close)

    async def interrupted(session, status, **kwargs):
        assert run._file_session is None
        assert status.state is RunState.FINISHED
        session._files = session.files.with_file_availabilities({str(output): ("available", None)})
        raise asyncio.CancelledError("collection interrupted")

    monkeypatch.setattr(FileSession, "finalize_async", interrupted)
    original = run._persist_completion

    def persist(record, **fields):
        assert record.files.stdout.availability_state == "available"
        assert "files" not in fields
        return original(record, **fields)

    monkeypatch.setattr(run, "_persist_completion", persist)
    with pytest.raises(asyncio.CancelledError, match="collection interrupted"):
        (run.wait if detached else run.run)()
    assert run.state is RunState.FINISHED
    assert run.return_code == 0
    assert run.file_state is RunFileState.FAILED
    assert run.file_failure_phase is FailurePhase.FILES
    assert run.files.stdout.availability_state == "available"
    assert run._file_session is None
    assert len(closed) == int(not detached)
    if tracked:
        assert manager.store.get(run.id).files == run.files


def test_collection_consumes_supplied_session_on_invalid_record(tmp_path):
    from kkrunner.runs.processing import collect_result_files

    closed = []

    class Session:
        def close(self):
            closed.append(True)

    record = RunRecord.new(directory=tmp_path)
    with pytest.raises(ValueError, match="confirmed terminal output"):
        asyncio.run(collect_result_files(record, session=Session()))
    assert closed == [True]


@pytest.mark.parametrize("mode", ["local", "shared", "remote"])
@pytest.mark.parametrize("live", [False, True])
def test_collection_transfer_policy_comes_from_committed_manifest(tmp_path, monkeypatch, mode, live):
    from kkrunner.client.file_session import FileSession
    from kkrunner.files.manifest import FileManifest, FileMapping
    from kkrunner.runs.processing import collect_result_files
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

    class Session:
        def __init__(self):
            self.files = files

        def close(self):
            events.append("close")

        async def discover_async(self, status):
            events.append("discover")
            raise OSError("discovery started")

    def restore(*args):
        events.append("restore")
        return Session()

    monkeypatch.setattr(FileSession, "from_attachment", restore)
    fields, error = asyncio.run(collect_result_files(
        record, session=Session() if live else None, retrieve_ended=False,
    ))
    expected = ["close"] if live else []
    if mode == "remote":
        assert error is None
        assert fields["file_state"] is RunFileState.DISCOVERING
    else:
        if not live:
            expected.append("restore")
        expected.append("discover")
        assert isinstance(error, OSError)
        assert fields["file_failure_phase"] is FailurePhase.DISCOVERY
    assert events == expected
