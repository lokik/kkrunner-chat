from kkrunner import FilePlan
from ._helpers import use_test_client

from ._helpers import save_snapshot

from kkrunner import RunFileState
"""Refreshing live runs must not contact backends for historical receipts."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from unittest.mock import AsyncMock

import pytest

from kkrunner import RunState, RunStore

from kkrunner.backends import SupervisedBackend
from kkrunner.execution import ExecutionStatus
from kkrunner.client import ExecutionClient
from kkrunner.runs.manager import RunManager


@pytest.mark.parametrize("submission_error", [False, True])
def test_refresh_does_not_retry_historical_acknowledgements(tmp_path, monkeypatch, submission_error):
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    client = ExecutionClient(SupervisedBackend)
    record = manager.store.save(manager.new_record(
        directory=tmp_path, target=client.target, backend=client.backend,
        submission_key="a" * 32,
    ))
    record = save_snapshot(
        record, state=RunState.RUNNING,
        execution=record.execution.submitted("historical-job"),
    )
    record = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                                file_state=RunFileState.DONE)

    # Reopening history must not trigger any acknowledgement.
    manager = RunManager(store)
    clients = []

    def client_for(record):
        clients.append(record.id)
        return client

    monkeypatch.setattr(manager, "client_for", client_for)
    acknowledged = []
    from threading import get_ident
    caller = get_ident()
    calls = []

    def invoke(target, operation, identity):
        assert get_ident() == caller
        calls.append(operation.method)
        if operation.method == "acknowledge_submission":
            assert identity == record.execution.submission_key
            if submission_error:
                raise OSError("submission ACK failed")
            return False
        assert operation.method == "acknowledge"
        assert identity == record.execution.backend_id
        if acknowledged:
            return False
        acknowledged.append(record.id)
        return True

    monkeypatch.setattr(type(client.target), "call", invoke)

    assert manager.refresh() == ()
    monkeypatch.setattr("kkrunner.runs.manager.run_on_client_loop_sync",
                        lambda *a, **k: pytest.fail("Explicit ACK must not enter the loop"))
    assert acknowledged == []
    assert clients == []

    def unexpected_history_scan(*args, **kwargs):
        pytest.fail("Retrying a selected receipt does not enumerate history")

    monkeypatch.setattr(store, "runs", unexpected_history_scan)
    assert manager.reconcile_acknowledgements(record.id) is True
    assert acknowledged == [record.id]
    assert calls == ["acknowledge_submission", "acknowledge"]
    assert clients == [record.id]
    calls.clear()
    assert manager.reconcile_acknowledgements(record.id) is False
    assert calls == ["acknowledge_submission", "acknowledge"]
    assert acknowledged == [record.id]
    assert clients == [record.id, record.id]


def test_active_status_refresh_does_not_repeat_submission_ack(tmp_path, monkeypatch):
    manager = RunManager(RunStore(tmp_path / "runs"))
    client = ExecutionClient(SupervisedBackend)
    use_test_client(manager, client)
    record = manager.store.save(manager.new_record(
        directory=tmp_path, target=client.target, backend=client.backend,
        submission_key="a" * 32,
    ))
    record = save_snapshot(
        record, state=RunState.RUNNING,
        execution=record.execution.submitted("active-job"),
    )
    acknowledged = []
    queries = []
    monkeypatch.setattr(client, "acknowledge_submission", lambda execution: acknowledged.append(execution.submission_key))
    monkeypatch.setattr(client, "acknowledge_submission_async", AsyncMock(side_effect=lambda execution: pytest.fail("Refresh must not ACK active submission")))

    def status(*runs):
        queries.extend(run.backend_id for run in runs)
        return tuple(ExecutionStatus(RunState.RUNNING) for run in runs)

    monkeypatch.setattr(client, "status", status)
    assert manager.refresh()[0].state == RunState.RUNNING
    assert manager.refresh()[0].state == RunState.RUNNING
    assert queries == ["active-job", "active-job"]
    assert acknowledged == []

    assert manager.reconcile_acknowledgements(record.id) is False
    assert acknowledged == [record.execution.submission_key]



@pytest.mark.parametrize("backend, message", [
    ("direct", "The selected backend has no submission recovery"),
    ("psij", "The selected backend has no submission recovery"),
    ("kkrunner", "No saved submission key"),
])
def test_unavailable_submission_recovery_does_not_construct_client(tmp_path, monkeypatch, backend, message):
    from kkrunner.backends.config import BackendConfig
    from kkrunner.targets import SshTarget

    config = BackendConfig(backend, {"executor_name": "pbs"} if backend == "psij" else {})
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(manager.new_record(
        directory=tmp_path, target=SshTarget("unreachable"),
        backend=config, submission_key=None,
    ))
    record = save_snapshot(record, state=RunState.SUBMITTING)
    monkeypatch.setattr(manager, "client_for",
                        lambda _: pytest.fail("Unavailable recovery needs no execution client"))
    recovered, = manager.refresh((record,))
    assert recovered.state == RunState.UNKNOWN
    assert recovered.execution.backend_id is None
    assert recovered.message == message
    assert manager.store.get(record.id) == recovered


def test_missing_submission_key_never_queries_or_acknowledges_submission(tmp_path, monkeypatch):
    manager = RunManager(RunStore(tmp_path / "runs"))
    client = ExecutionClient(SupervisedBackend)
    use_test_client(manager, client)
    record = manager.store.save(manager.new_record(
        directory=tmp_path, target=client.target, backend=client.backend,
    ))
    record = save_snapshot(record, state=RunState.SUBMITTING)

    def invoke(target, operation, identity):
        assert operation.method == "acknowledge"
        assert identity == "known-native-job"
        return True

    monkeypatch.setattr(type(client.target), "call", invoke)
    unknown, = manager.refresh((record,))
    assert unknown.state == RunState.UNKNOWN
    assert unknown.is_active
    assert unknown.execution.backend_id is None
    assert unknown.message == "No saved submission key"
    ended = save_snapshot(unknown, state=RunState.FINISHED, return_code=0,
                               execution=unknown.execution.submitted("known-native-job"),
                               file_state=RunFileState.DONE)
    assert manager.reconcile_acknowledgements(unknown) is True


def test_recovery_acknowledges_durable_identity_before_status_query(tmp_path, monkeypatch):
    manager = RunManager(
        RunStore(tmp_path / "runs"),
    )
    client = ExecutionClient(SupervisedBackend)
    use_test_client(manager, client)
    record = manager.store.save(manager.new_record(
        directory=tmp_path, target=client.target, backend=client.backend,
        submission_key="a" * 32,
    ))
    record = save_snapshot(record, state=RunState.SUBMITTING)
    monkeypatch.setattr(client, "recover_submission", lambda *a, **k: {"remote_id": "recovered-job"})
    acknowledged = []

    def acknowledge(execution):
        assert execution.backend_id == "recovered-job"
        assert manager.store.get(record.id).execution == execution
        acknowledged.append(execution.submission_key)

    def status(*runs):
        raise OSError("disconnected before status")

    monkeypatch.setattr(client, "acknowledge_submission", acknowledge)
    monkeypatch.setattr(client, "status", status)
    with pytest.raises(OSError, match="disconnected before status"):
        manager.refresh((record,))
    assert acknowledged == [record.execution.submission_key]
    assert manager.store.get(record.id).execution.backend_id == "recovered-job"


def test_slow_receipt_ack_does_not_block_another_run_completion(tmp_path, monkeypatch):
    from kkrunner.targets import SshTarget

    manager = RunManager(RunStore(tmp_path / "runs"))

    def running(host):
        client = ExecutionClient(SupervisedBackend, target=SshTarget(host))
        use_test_client(manager, client)
        record = manager.store.save(manager.new_record(
            directory=tmp_path, remote_directory="/work",
            target=client.target, backend=client.backend,
        ))
        return client, save_snapshot(
            record, state=RunState.RUNNING,
            execution=record.execution.submitted(host + "-job"),
        )

    slow_client, slow = running("slow")
    fast_client, fast = running("fast")
    entered, release, fast_ack = Event(), Event(), Event()

    def acknowledge_slow(execution):
        assert execution.backend_id == slow.execution.backend_id
        assert manager.store.get(slow.id).state == RunState.FINISHED
        entered.set()
        assert release.wait(5), "Slow ACK was not released"

    monkeypatch.setattr(slow_client, "acknowledge", acknowledge_slow)
    monkeypatch.setattr(fast_client, "acknowledge", lambda record: fast_ack.set())
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(manager.complete, slow, ExecutionStatus(RunState.FINISHED, return_code=0))
        try:
            assert entered.wait(5)
            second = pool.submit(manager.complete, fast, ExecutionStatus(RunState.FINISHED, return_code=0))
            assert second.result(timeout=2).state == RunState.FINISHED
            assert fast_ack.is_set()
        finally:
            release.set()
        assert first.result(timeout=5).state == RunState.FINISHED


@pytest.mark.parametrize("mismatch", ["target", "backend"])
def test_submission_receipt_operations_reject_another_clients_run(tmp_path, monkeypatch, mismatch):
    from kkrunner.backends.config import BackendConfig
    from kkrunner.targets import SshTarget

    client = ExecutionClient(SupervisedBackend)
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.new_record(
        directory=tmp_path,
        target=SshTarget("other-host") if mismatch == "target" else client.target,
        backend=BackendConfig("direct") if mismatch == "backend" else client.backend,
        submission_key="submission",
    )

    async def invoke(*args, **kwargs):
        pytest.fail("A receipt operation must not contact the wrong backend")

    monkeypatch.setattr(client, "_invoke", invoke)
    with pytest.raises(ValueError, match="different transport or backend"):
        client.recover_submission(record.execution)
    with pytest.raises(ValueError, match="different transport or backend"):
        asyncio.run(client.acknowledge_submission_async(record.execution))
    with pytest.raises(ValueError, match="different transport or backend"):
        asyncio.run(client.acknowledge_async(record.execution))



def test_recovery_uses_saved_target_directory_without_file_staging(tmp_path, monkeypatch):
    from kkrunner.targets import SshTarget

    target = SshTarget("cluster")
    client = ExecutionClient(SupervisedBackend, target=target)
    record = RunManager().new_record(
        directory=tmp_path, remote_directory="/remote/home/work",
        target=target, backend=client.backend, submission_key="submission",
    )

    async def home(self):
        pytest.fail("Recovery must not resolve the already saved directory")

    def invoke(self, operation, key, options, *, submitted_at):
        assert self == target
        assert operation.method == "recover"
        assert key == "submission"
        assert options == dict(client.backend.options)
        return {"remote_id": "native-job"}

    monkeypatch.setattr(SshTarget, "home_directory", home)
    monkeypatch.setattr(SshTarget, "call", invoke)
    result = client.recover_submission(record.execution)
    assert result == {"remote_id": "native-job"}
    assert record.execution.directory.remote == "/remote/home/work"


def test_client_receipt_operations_use_only_saved_submission_key(tmp_path, monkeypatch):
    client = ExecutionClient(SupervisedBackend)
    manager = RunManager(RunStore(tmp_path / "runs"))
    execution = manager.new_record(
        directory=tmp_path, target=client.target, backend=client.backend,
        submission_key="saved-key",
    ).execution
    calls = []

    from kkrunner.backends.contracts import UnsupportedCapability

    def invoke(target, operation, key, *args, **kwargs):
        calls.append((operation.method, key))
        if operation.method == "recover":
            return {"remote_id": "recovered-job"}
        return True

    monkeypatch.setattr(type(client.target), "call", invoke)
    assert client.recover_submission(execution)["remote_id"] == "recovered-job"
    assert client.acknowledge_submission(execution.submitted("recovered-job"))
    from dataclasses import replace
    missing = replace(execution, submission_key=None)
    with pytest.raises(UnsupportedCapability, match="No saved submission key"):
        client.recover_submission(missing)
    assert not client.acknowledge_submission(missing)
    assert calls == [("recover", "saved-key"), ("acknowledge_submission", "saved-key")]


def test_live_completion_acknowledges_with_existing_client(tmp_path, monkeypatch):
    import sys
    from kkrunner.runs.base import ExecutionSpec

    manager = RunManager(RunStore(tmp_path / "runs"))
    client = ExecutionClient(SupervisedBackend)
    run = client.create_run(ExecutionSpec((sys.executable, "-c", "pass"), file_plan=FilePlan(directory=tmp_path)),
                            tracked=manager)
    monkeypatch.setattr(manager, "client_for",
                        lambda _: pytest.fail("Live completion already owns its client"))
    acknowledged = []
    original = client.acknowledge

    def acknowledge(execution):
        assert manager.store.get(run.id).file_state == RunFileState.DONE
        acknowledged.append(execution.backend_id)
        return original(execution)

    monkeypatch.setattr(client, "acknowledge", acknowledge)
    monkeypatch.setattr(client, "acknowledge_async", lambda *args: pytest.fail("Live result ACK requires no event loop"))
    assert run.run().return_code == 0
    assert acknowledged == [run.backend_id]


def test_recovered_completion_reuses_client_for_both_receipts(tmp_path, monkeypatch):
    manager = RunManager(RunStore(tmp_path / "runs"))
    client = ExecutionClient(SupervisedBackend)
    record = manager.reserve(manager.new_record(
        directory=tmp_path, target=client.target, backend=client.backend,
        submission_key="a" * 32,
    ))
    clients, acknowledgements = [], []

    def client_for(record):
        clients.append(record.id)
        return client

    def recover(target, operation, identity, *args, **kwargs):
        assert operation.method == "recover"
        assert identity == record.execution.submission_key
        return {"remote_id": "recovered-job", "status": {"state": "finished", "return_code": 0}}

    def acknowledge_submission(execution):
        acknowledgements.append(("acknowledge_submission", execution.submission_key))
        return True

    def acknowledge(execution):
        acknowledgements.append(("acknowledge", execution.backend_id))
        return True

    monkeypatch.setattr(manager, "client_for", client_for)
    monkeypatch.setattr(type(client.target), "call", recover)
    monkeypatch.setattr(client, "acknowledge_submission", acknowledge_submission)
    monkeypatch.setattr(client, "acknowledge", acknowledge)
    recovered, = manager.refresh((record,))
    assert recovered.state == RunState.FINISHED
    assert recovered.file_state == RunFileState.DONE
    assert clients == [record.id]
    assert acknowledgements == [
        ("acknowledge_submission", record.execution.submission_key),
        ("acknowledge", "recovered-job"),
    ]

    # Repeated completion, collection and stale refresh must not contact the
    # backend again merely because the already collected result is eligible.
    assert manager.complete(recovered, ExecutionStatus(RunState.FINISHED, return_code=0)) == recovered
    assert manager.collect_files(recovered.id) == recovered
    assert manager.refresh((record,)) == (recovered,)
    assert clients == [record.id]
    assert len(acknowledgements) == 2


@pytest.mark.parametrize("ack_error", [None, OSError, ValueError])
@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("explicit_run", [False, True])
def test_completion_uses_best_effort_receipt_operation(tmp_path, monkeypatch, ack_error, tracked, explicit_run):
    import sys
    from kkrunner.runs.base import ExecutionSpec

    client = ExecutionClient(SupervisedBackend)
    acknowledged = []
    run = None
    original = client.acknowledge

    def acknowledge(execution):
        assert execution.backend_id is not None
        assert execution.target == client.target
        assert execution.backend == client.backend
        if run is not None:
            assert run.record.file_state == RunFileState.DONE
        acknowledged.append(execution.backend_id)
        result = original(execution)
        if ack_error:
            raise ack_error("receipt acknowledgement failed")
        return result

    monkeypatch.setattr(client, "acknowledge", acknowledge)
    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else None
    argv = (sys.executable, "-c", "pass")
    if explicit_run:
        run = client.create_run(ExecutionSpec(argv, file_plan=FilePlan(directory=tmp_path)), tracked=manager if tracked else False)
        result = run.run()
        assert run.wait().return_code == result.return_code
    else:
        result = client.run(argv, directory=tmp_path, tracked=manager if tracked else False)
    assert result.return_code == 0
    assert len(acknowledged) == 1
    if tracked:
        record, = manager.store.runs()
        assert record.return_code == 0
        assert record.file_state == RunFileState.DONE


@pytest.mark.parametrize("operation, method, field", [
    ("acknowledge", "acknowledge_async", "backend_id"),
    ("acknowledge_submission", "acknowledge_submission_async", "submission_key"),
])
@pytest.mark.parametrize("supported", [True, False])
@pytest.mark.parametrize("present", [True, False])
def test_acknowledgement_dispatches_only_supported_saved_identity(
    tmp_path, monkeypatch, operation, method, field, supported, present,
):
    from dataclasses import replace

    client = ExecutionClient("kkrunner" if supported else "direct")
    execution = RunManager().new_record(
        directory=tmp_path, target=client.target, backend=client.backend,
        submission_key="submission",
    ).execution.submitted("native")
    if not present:
        execution = replace(execution, **{field: None})
    invoke = AsyncMock(return_value=True)
    monkeypatch.setattr(client, "_invoke", invoke)
    assert asyncio.run(getattr(client, method)(execution)) is (supported and present)
    if supported and present:
        invoke.assert_awaited_once_with(operation, getattr(execution, field))
    else:
        invoke.assert_not_awaited()


@pytest.mark.parametrize("backend, identity, state, file_state", [
    ("direct", "native", RunState.FINISHED, RunFileState.DONE),
    ("kkrunner", None, RunState.SUBMITTING, RunFileState.WAITING),
    ("kkrunner", "native", RunState.RUNNING, RunFileState.WAITING),
])
def test_no_eligible_historical_receipts_need_no_client_loop(
    tmp_path, monkeypatch, backend, identity, state, file_state,
):
    from threading import get_ident
    from kkrunner import MemoryRunStore
    from kkrunner.backends.config import BackendConfig

    store = MemoryRunStore()
    manager = RunManager(store)
    record = store.save(manager.new_record(
        directory=tmp_path, backend=BackendConfig(backend), submission_key=None,
    ))
    execution = record.execution if identity is None else record.execution.submitted(identity)
    current = save_snapshot(record, state=state, file_state=file_state, execution=execution)
    caller = get_ident()
    get = store.get
    reads = []

    def read(run_id):
        assert get_ident() == caller
        reads.append(run_id)
        return get(run_id)

    monkeypatch.setattr(store, "get", read)
    monkeypatch.setattr(manager, "client_for", lambda *_: pytest.fail("No eligible receipt"))
    monkeypatch.setattr("kkrunner.runs.manager.run_on_client_loop_sync",
                        lambda *a, **k: pytest.fail("No receipt operation needs the client loop"))
    assert manager.reconcile_acknowledgements(record) is False
    assert reads == [record.id]
    assert get(record.id) == current


@pytest.mark.parametrize("operation, field", [("acknowledge", "backend_id"),
                                                ("acknowledge_submission", "submission_key")])
@pytest.mark.parametrize("supported", [True, False])
@pytest.mark.parametrize("present", [True, False])
def test_sync_acknowledgement_dispatches_only_supported_saved_identity(
    tmp_path, monkeypatch, operation, field, supported, present,
):
    from dataclasses import replace
    from threading import get_ident

    client = ExecutionClient("kkrunner" if supported else "direct")
    execution = RunManager().new_record(
        directory=tmp_path, target=client.target, backend=client.backend,
        submission_key="submission",
    ).execution.submitted("native")
    if not present:
        execution = replace(execution, **{field: None})
    calls = []
    caller = get_ident()

    def invoke(target, selected, identity):
        assert get_ident() == caller
        calls.append((selected.method, identity))
        return True

    monkeypatch.setattr(type(client.target), "call", invoke)
    assert getattr(client, operation)(execution) is (supported and present)
    assert calls == ([(operation, getattr(execution, field))] if supported and present else [])
