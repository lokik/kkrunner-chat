from threading import get_ident
from kkrunner import MemoryRunStore
from kkrunner.files import FileManifest
from kkrunner.files import FileMapping
from kkrunner.runs.records import RunRecord
from tests._helpers import execution_configuration


import pytest

from ._helpers import save_snapshot

from tests._helpers import capture_output_fixture
from kkrunner import RunFileState
from kkrunner.execution import ExecutionStatus
from kkrunner import RunState, RunStore
from kkrunner.backends import SupervisedBackend

from kkrunner.runs.manager import RunManager

def _manager(tmp_path):
    return RunManager(RunStore(tmp_path / "runs"))


@pytest.mark.parametrize("mode, newer", [
    ("invalid", None), ("invalid_identity", None), ("missing_state", None), ("terminal", None), ("interrupted", None),
    ("unsupported", None), ("connection", RunState.RUNNING), ("connection", RunState.FINISHED),
    ("ack_oserror", None), ("ack_ssh", None),
])
def test_refresh_batches_status_and_acknowledges_only_committed_results(tmp_path, monkeypatch, mode, newer):
    from kkrunner.backends.contracts import UnsupportedCapability
    from subprocess import CalledProcessError
    from kkrunner.targets import LocalTarget, SshTarget
    from kkrunner.runs.run import Run

    manager = _manager(tmp_path)
    single = mode in ("unsupported", "connection")
    ack_failure = mode.startswith("ack_")
    ack_attempts = []
    identities = ("native",) if single else ("first", "second", "third") if mode == "interrupted" else ("first", "second")
    records = []
    for identity in identities:
        record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path,
            backend=execution_configuration("direct" if identity == "third" else SupervisedBackend).backend,
            submission_key="b" * 32 if mode == "ack_oserror" and identity == "first" else None))
        records.append(record.update_native(ExecutionStatus(RunState.QUEUED), backend_id=identity) if single
                       else save_snapshot(record, state=RunState.QUEUED, execution=record.execution.submitted(identity)))
    if mode == "terminal":
        for target, backend in ((SshTarget("cluster"), SupervisedBackend), (LocalTarget(), "psij")):
            remote = not target.is_local
            record = manager.store.save(RunRecord.new(directory=tmp_path, target=target,
                remote_directory="/work" if remote else None,
                files=FileManifest(mapping=FileMapping(tmp_path, "/work")) if remote else None,
                backend=execution_configuration(backend, target=target).backend))
            records.append(save_snapshot(record, state=RunState.QUEUED, execution=record.execution.submitted("first")))
    calls, caller = [], get_ident()
    update = manager.store._update

    def publish(*args, **kwargs):
        assert get_ident() == caller
        return update(*args, **kwargs)

    def invoke(target, operation, identity):
        assert get_ident() == caller
        calls.append(operation.method)
        if operation.method == "status":
            if single:
                assert identity == ["native"]
                if newer is not None:
                    records[0].update_native(ExecutionStatus(newer, return_code=0 if newer == RunState.FINISHED else None))
                if mode == "unsupported":
                    raise UnsupportedCapability("No independent status query")
                raise OSError("connection lost")
            if not target.is_local:
                assert identity == ["first"] and operation.backend.name == "kkrunner"
                raise OSError("disconnected")
            if operation.backend.name == "psij":
                assert identity == ["first"]
                return [{"state": "running"}]
            if identity == ["third"]:
                assert all(manager.store.get(record.id).file_state == RunFileState.DONE for record in records[:2])
                raise KeyboardInterrupt("later batch interrupted")
            assert identity == ["first", "second"]
            if mode == "invalid_identity":
                raise ValueError("invalid native identity")
            if mode == "missing_state":
                return [{"state": "finished"}, {}]
            return [{"state": "finished", "return_code": 0}] * (1 if mode == "invalid" else 2)
        assert operation.method == "acknowledge"
        record = next(item for item in records if item.execution.backend_id == identity)
        saved = manager.store.get(record.id)
        assert saved.file_state == RunFileState.DONE and saved.files.outputs.captured_at is not None
        owner = manager.store.observation_lock(record)
        assert owner.acquire(blocking=False)
        owner.release()
        if ack_failure and identity == "first":
            ack_attempts.append(identity)
            if len(ack_attempts) == 1:
                if mode == "ack_ssh":
                    raise CalledProcessError(255, ["ssh"])
                raise OSError("temporarily disconnected")
            return len(ack_attempts) == 2
        return True

    monkeypatch.setattr(LocalTarget, "call", invoke)
    monkeypatch.setattr(SshTarget, "call", invoke)
    monkeypatch.setattr(Run, "__init__", lambda *a, **k: pytest.fail("Refresh needs no Run"))
    monkeypatch.setattr(manager.store, "_update", publish)
    monkeypatch.setattr("kkrunner.support.client_loop._client_loop",
                        lambda *a, **k: pytest.fail("Refresh needs no client loop"))
    requested = tuple(records) if single else (*records, records[0])
    if mode == "terminal":
        with monkeypatch.context() as patch:
            patch.setattr(manager.store, "runs", lambda *a, **k: pytest.fail("Selected receipt needs no history scan"))
            for reference in (records[0], records[0].id):
                assert not manager.reconcile_acknowledgements(reference)
        assert not calls and all(manager.store.get(record.id) == record for record in records)
    if single:
        refreshed, = manager.refresh(requested)
        assert refreshed == manager.store.get(records[0].id)
        assert refreshed.state == (newer or RunState.UNKNOWN)
        if newer is None:
            assert "No independent status query" in refreshed.message
        else:
            assert refreshed.message is None
        if newer == RunState.FINISHED:
            assert refreshed.return_code == 0 and refreshed.file_state == RunFileState.DONE
            assert refreshed.files.outputs.captured_at is not None
        assert calls == ["status"] + (["acknowledge"] if newer == RunState.FINISHED else [])
        return
    if mode == "terminal" or ack_failure:
        refreshed = manager.refresh(requested)
        assert [record.key for record in refreshed] == [record.key for record in requested]
        assert refreshed[0] is refreshed[-1]
        assert all(record.state == RunState.FINISHED and record.file_state == RunFileState.DONE
                   for record in (refreshed[0], refreshed[1], refreshed[-1]))
        if ack_failure:
            assert manager.refresh() == () and ack_attempts == ["first"]
            monkeypatch.setattr(manager.store, "runs", lambda *a, **k: pytest.fail("Selected receipt needs no history scan"))
            assert manager.reconcile_acknowledgements(refreshed[0].id)
            assert not manager.reconcile_acknowledgements(refreshed[0])
            assert ack_attempts == ["first"] * 3
        else:
            assert refreshed[2].state == RunState.UNKNOWN and "disconnected" in refreshed[2].message
            assert refreshed[3].state == RunState.RUNNING
        assert all(manager.store.get(record.id) == record for record in refreshed)
    else:
        with pytest.raises(KeyboardInterrupt if mode == "interrupted" else ValueError):
            manager.refresh(requested)
        unchanged = records[-1:] if mode == "interrupted" else records
        assert all(manager.store.get(record.id) == record for record in unchanged)
    expected = ["status", "acknowledge", "acknowledge"] if mode in ("terminal", "interrupted") or ack_failure else ["status"]
    assert calls == expected + (["acknowledge"] * 2 if ack_failure else
                               ["status"] * (2 if mode == "terminal" else 1 if mode == "interrupted" else 0))


@pytest.mark.parametrize("memory, phase, operation", [
    (False, RunFileState.READY, "refresh"),
    (True, RunFileState.POSTPROCESSING, "refresh_confirmed"),
    (False, RunFileState.POSTPROCESSING, "collect"),
    (False, RunFileState.POSTPROCESSING, "wait"),
    (False, RunFileState.READY, "refresh_race"),
    (False, RunFileState.POSTPROCESSING, "refresh_race"),
])
def test_settles_cancelled_processing_only_after_owner_releases(
    tmp_path, monkeypatch, memory, phase, operation,
):

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    race = operation == "refresh_race"
    record = store.save(RunRecord.new(store=store, directory=tmp_path, processing_required=True,
                                      backend=execution_configuration(SupervisedBackend).backend if race else None))
    captured = capture_output_fixture(record.files)
    calls = []
    if race:
        stale = record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="native")
        stale = stale.update_files(file_state=RunFileState.WAITING)

        def status(target, operation, identities):
            assert operation.method == "status" and identities == ["native"]
            calls.append(identities)
            with store.observation_lock(stale):
                ready = stale.update_native(ExecutionStatus(RunState.FINISHED))
                ready = ready.update_files(files=captured, file_state=RunFileState.READY)
                if phase == RunFileState.POSTPROCESSING:
                    ready.update_files(file_state=phase)
            return [{"state": "cancelled"}]

        monkeypatch.setattr(type(record.execution.target), "call", status)
        cancelled = stale
    else:
        ready = save_snapshot(record, state=RunState.FINISHED, file_state=phase, files=captured)
        cancelled = ready.update_native(ExecutionStatus(RunState.CANCELLED))
        assert cancelled.file_state == phase and cancelled.is_active

    def unexpected(*args, **kwargs):
        pytest.fail("Settling captured cancelled files requires no backend, collection or processor")

    if not race:
        monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", unexpected)
    monkeypatch.setattr("kkrunner.client.file_session.validate_collection", unexpected)
    monkeypatch.setattr("kkrunner.runs.processing.read_captured_files", unexpected)
    monkeypatch.setattr("kkrunner.client.backend_execution.acknowledge_native", unexpected)

    processed, notified = [], []

    def settle():
        if operation == "wait":
            run = manager.attach(cancelled, process_result=processed.append, callback=lambda _, result: notified.append(result))
            monkeypatch.setattr("kkrunner.client.backend_execution.follow_native", unexpected)
            assert run.wait().state == RunState.CANCELLED
            assert not processed and notified == [run.result] and run.exception is None
            return run.record
        if operation == "collect":
            return manager.collect_files(cancelled)
        if operation == "refresh_race":
            return manager.refresh((stale,))[0]
        if operation == "refresh":
            return manager.refresh((ready,))[0]
        settled, duplicate = manager.refresh((cancelled, cancelled))
        assert settled is duplicate
        return settled

    owner = store.observation_lock(cancelled)
    if operation not in ("wait", "refresh_race"):
        assert owner.acquire(blocking=False)
        try:
            if operation.startswith("refresh"):
                assert settle() == cancelled
            else:
                with pytest.raises(RuntimeError, match="live client"):
                    settle()
            assert store.get(record.id) == cancelled
        finally:
            owner.release()

    settled = settle()
    assert owner.acquire(blocking=False)
    owner.release()
    assert settled.state == RunState.CANCELLED
    assert settled.file_state == RunFileState.DONE
    assert settled.files == captured
    assert calls == ([["native"]] if race else [])
    assert settled.finished_at is not None
    assert not settled.is_active
    assert store.get(record.id) == settled
    assert manager.refresh((settled if race else cancelled,)) == (settled,)
    assert manager.refresh() == ()


@pytest.mark.parametrize("backend, pending", [("kkrunner", True), ("direct", False), ("psij", True)])
def test_refresh_needs_native_publication_not_return_code(tmp_path, monkeypatch, backend, pending):
    from kkrunner.runs.run import Run

    client = execution_configuration(backend)
    manager = _manager(tmp_path) if backend != "psij" else None
    if backend == "psij":
        import sys
        from kkrunner.backends import PsijBackend
        monkeypatch.setattr(PsijBackend, "submit", staticmethod(
            lambda request: {"remote_id": "native", "state": "finished", "return_code": None}))
        run = Run.create((sys.executable, "-c", "pass"), directory=tmp_path, backend=PsijBackend)
        run.submit()
        record = run.record
    else:
        record = manager.store.save(RunRecord.new(directory=tmp_path, target=client.target, backend=client.backend))
        record = record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="native")
        record = record.update_files(file_state=RunFileState.WAITING)
        record = record.update_native(ExecutionStatus(RunState.FINISHED, output_pending=pending))
        run = Run(record=record)
    assert record.state == RunState.FINISHED and record.return_code is None
    assert record.file_state == (RunFileState.WAITING if pending else RunFileState.FINALIZING)
    if manager is not None:
        with pytest.raises(RuntimeError, match="not finished"):
            manager.retrieve_result_files(record)
        assert manager.store.get(record.id) == record
    if pending and manager is not None:
        with pytest.raises(ValueError, match="not been confirmed ready"):
            manager.collect_files(record)
        assert manager.store.get(record.id) == record

    calls = []
    def query(self, operation, identities):
        calls.append(operation.method)
        if operation.method == "acknowledge":
            assert identities == "native" and manager.store.get(record.id).file_state == RunFileState.DONE
            return True
        assert operation.method == "status" and identities == ["native"]
        return [{"state": "failed", "return_code": 7, "failure_phase": "execution"} if backend == "psij"
                else {"state": "finished", "return_code": 0}]

    monkeypatch.setattr(type(client.target), "call", query)
    expected = RunState.FAILED if backend == "psij" else RunState.FINISHED
    assert run.refresh() == run.refresh() == expected
    assert run.record.return_code == (7 if backend == "psij" else 0 if pending else None)
    assert run.file_state == RunFileState.DONE and run.record.files.outputs.captured_at is not None
    assert calls == (["status"] if pending else []) + (["acknowledge"] if backend == "kkrunner" else [])
    if manager is not None:
        assert manager.refresh() == ()
    run.close()
