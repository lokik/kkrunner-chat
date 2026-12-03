from tests._helpers import assert_observation_available, forbidden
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
from kkrunner.execution import ExecutionStatus, FailurePhase
from kkrunner import RunState, RunStore
from kkrunner.backends import SupervisedBackend

from kkrunner.runs.manager import RunManager

@pytest.mark.parametrize("mode, newer", [
    ("terminal", None), ("interrupted", None),
    ("unsupported", None), ("connection", RunState.RUNNING), ("connection", RunState.FINISHED),
    ("ack_oserror", None), ("ack_ssh", None),
])
def test_refresh_batches_status_and_acknowledges_only_committed_results(tmp_path, monkeypatch, mode, newer):
    from kkrunner.backends.contracts import UnsupportedCapability
    from subprocess import CalledProcessError
    from kkrunner.targets import LocalTarget, SshTarget
    from kkrunner.runs.run import Run

    manager = RunManager(RunStore(tmp_path / "runs"))
    single = mode in ("unsupported", "connection")
    ack_failure = mode.startswith("ack_")
    invalid = None
    ack_attempts = []
    identities = ("native",) if single else ("first", "second", "third") if mode == "interrupted" else ("first", "second")
    records = []
    for identity in identities:
        records.append(save_snapshot(RunRecord.new(directory=tmp_path,
            backend=execution_configuration("direct" if identity == "third" else SupervisedBackend).backend,
            submission_key="b" * 32 if mode == "ack_oserror" and identity == "first" else None),
            store=manager.store, state=RunState.QUEUED, backend_id=identity))
    if mode == "terminal":
        for target, backend in ((SshTarget("cluster"), SupervisedBackend), (LocalTarget(), "psij")):
            remote = not target.is_local
            records.append(save_snapshot(RunRecord.new(directory=tmp_path, target=target,
                remote_directory="/work" if remote else None,
                files=FileManifest(mapping=FileMapping(tmp_path, "/work")) if remote else None,
                backend=execution_configuration(backend, target=target).backend),
                store=manager.store, state=RunState.QUEUED, backend_id="first"))
    calls, recovery, caller = [], {}, get_ident()
    update = manager.store._update

    def publish(*args, **kwargs):
        assert get_ident() == caller
        return update(*args, **kwargs)

    def invoke(target, operation, identity, *args, **kwargs):
        assert get_ident() == caller
        calls.append(operation.method)
        if operation.method == "recover":
            if identity == recovery["unavailable"].execution.submission_key:
                raise ConnectionError("recovery unavailable")
            return ({"remote_id": "missing"} if identity == recovery["missing"].execution.submission_key
                    else {"remote_id": "supplied", "status": {"state": "running"}})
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
            assert identity == ["first", "second"] + (["busy", "missing"] if recovery else [])
            if recovery:
                for name in ("missing", "supplied"):
                    assert manager.store.get(recovery[name].id).execution.backend_id == name
            if invalid == "identity":
                raise ValueError("invalid native identity")
            if invalid == "state":
                return [{"state": "finished"}, {}]
            return ([{"state": "finished", "return_code": 0}] * (1 if invalid == "count" else 2)
                    + ([{"state": "running"}, {"state": "queued"}] if recovery else []))
        assert operation.method == "acknowledge"
        record = next(item for item in records if item.execution.backend_id == identity)
        saved = manager.store.get(record.id)
        assert saved.file_state == RunFileState.DONE and saved.files.outputs.captured_at is not None
        assert_observation_available(manager.store, record)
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
        for invalid in ("count", "identity", "state"):
            with pytest.raises(ValueError):
                manager.refresh(tuple(records[:2]))
            assert calls == ["status"] and all(manager.store.get(record.id) == record for record in records)
            calls.clear()
        invalid = None
        from tests._helpers import reserve_submitting
        for name in ("unavailable", "busy", "missing", "supplied"):
            candidate = reserve_submitting(manager, RunRecord.new(directory=tmp_path,
                backend=records[0].execution.backend, submission_key=name))
            recovery[name] = candidate
        recovery["busy"].update_native(ExecutionStatus(RunState.QUEUED), backend_id="busy")
        requested = (*records, *recovery.values(), recovery["missing"], records[0])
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
        if recovery:
            with manager.store.observation_lock(recovery["busy"]):
                refreshed = manager.refresh(requested)
            assert [(record.execution.backend_id, record.state.value) for record in refreshed[4:-1]] == [
                (None, "submitting"), ("busy", "running"), ("missing", "queued"),
                ("supplied", "running"), ("missing", "queued")]
            assert refreshed[6] is refreshed[8]
        else:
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
        with pytest.raises(KeyboardInterrupt):
            manager.refresh(requested)
        assert manager.store.get(records[-1].id) == records[-1]
    assert calls == ["recover"] * (3 if recovery else 0) + ["status", "acknowledge", "acknowledge"] + (
        ["acknowledge"] * 2 if ack_failure else ["status"] * (2 if mode == "terminal" else 1))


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

    unexpected = forbidden("Settling captured cancelled files requires no backend, collection or processor")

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
    assert_observation_available(store, settled)
    assert settled.state == RunState.CANCELLED
    assert settled.file_state == RunFileState.DONE
    assert settled.files == captured
    assert calls == ([["native"]] if race else [])
    assert settled.finished_at is not None
    assert not settled.is_active
    assert store.get(record.id) == settled
    assert manager.refresh((settled if race else cancelled,)) == (settled,)
    assert manager.refresh() == ()
    if operation == "collect":
        failed = save_snapshot(settled, file_state=RunFileState.FAILED,
            file_failure_phase=FailurePhase.POSTPROCESSING)
        with pytest.raises(ValueError, match="Cancelled calculations"):
            manager.retry_postprocessing(failed, unexpected)
        assert store.get(failed.id) == failed


@pytest.mark.parametrize("backend, pending", [("kkrunner", True), ("direct", False), ("psij", True)])
def test_refresh_needs_native_publication_not_return_code(tmp_path, monkeypatch, backend, pending):
    from kkrunner.runs.run import Run

    client = execution_configuration(backend)
    manager = RunManager(RunStore(tmp_path / "runs")) if backend != "psij" else None
    if backend == "psij":
        import sys
        from kkrunner import ExecutionSpec
        from kkrunner.backends import PsijBackend
        monkeypatch.setattr(PsijBackend, "submit", staticmethod(
            lambda request: {"remote_id": "native", "state": "finished", "return_code": None,
                             "output_pending": True}))
        run = Run.create(ExecutionSpec.from_declarations((sys.executable, "-c", "pass"),
                                                        directory=tmp_path), backend=PsijBackend)
        run.submit()
        record = run.record
    else:
        record = manager.store.save(RunRecord.new(directory=tmp_path, target=client.target, backend=client.backend)
            .update_native(ExecutionStatus(RunState.RUNNING), backend_id="native")
            .update_native(ExecutionStatus(RunState.FINISHED, output_pending=pending)))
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
