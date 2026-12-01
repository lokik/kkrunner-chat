from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from tests._helpers import named_outputs
from tests._helpers import execution_configuration
from kkrunner.client.backend_execution import recover_submission

import pytest
from kkrunner.files import OutputFiles

from kkrunner import RunState, RunStore
from kkrunner.backends import DirectBackend, SupervisedBackend
from kkrunner.backends.contracts import UnsupportedCapability

from kkrunner.files import FileEntry, FileManifest
from kkrunner.runs import DuplicateSubmissionError
from kkrunner.execution import ExecutionStatus
from kkrunner.runs.manager import RunManager

from ._helpers import use_test_native


class _RecoveringExecutor:
    def __init__(self, recovered):
        self.__dict__.update(vars(execution_configuration(SupervisedBackend)))
        self.recovered = recovered
        self.recovery_calls = []

    def acknowledge_submission(self, execution):
        pass

    def status(self, *executions):
        return tuple(
            ExecutionStatus(RunState.QUEUED)
            for item in executions
        )

    def recover_submission(self, execution, *, submitted_at=None):
        self.recovery_calls.append((execution.submission_key, execution, submitted_at))
        if isinstance(self.recovered, Exception):
            raise self.recovered
        if self.recovered is None:
            return None
        return {"remote_id": self.recovered}


def _record(manager, client, tmp_path):
    return RunRecord.new(store=manager.store,
        directory=tmp_path, target=client.target, backend=client.backend,
        files=FileManifest(outputs=OutputFiles((FileEntry(str(tmp_path / "shared.out")),), stdout_index=0)),
        submission_key="submission-key",
    )


def test_missing_receipt_is_indeterminate(tmp_path, monkeypatch):
    client = execution_configuration(SupervisedBackend)
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = _record(manager, client, tmp_path)

    from threading import get_ident
    caller = get_ident()

    def no_receipt(target, operation, *args, **kwargs):
        assert get_ident() == caller
        assert operation.method == "recover"
        return None

    monkeypatch.setattr(type(client.target), "call", no_receipt)
    recovery = recover_submission(record.execution)
    assert recovery is None


@pytest.mark.parametrize("reply", [{}, {"remote_id": ""}, {"remote_id": True},
                                  {"remote_id": 42}, [], "invalid"])
def test_malformed_receipt_does_not_confirm_submission(tmp_path, monkeypatch, reply):
    client = execution_configuration(SupervisedBackend)
    record = _record(RunManager(), client, tmp_path)

    def recover(*args, **kwargs):
        return reply

    monkeypatch.setattr(type(client.target), "call", recover)
    with pytest.raises(RuntimeError, match="no valid remote_id"):
        recover_submission(record.execution)


def test_unsupported_recovery_uses_existing_capability_error(tmp_path, monkeypatch):
    client = execution_configuration(SupervisedBackend)
    record = _record(RunManager(), client, tmp_path)

    def recover(*args, **kwargs):
        raise NotImplementedError("scheduler cannot recover")

    monkeypatch.setattr(type(client.target), "call", recover)
    with pytest.raises(UnsupportedCapability, match="scheduler cannot recover"):
        recover_submission(record.execution)


@pytest.mark.parametrize(
    "recovered, expected_state, expected_backend",
    [
        ("existing-job", RunState.QUEUED, "existing-job"),
        (UnsupportedCapability("unsupported"), RunState.UNKNOWN, None),
        (None, RunState.SUBMITTING, None),
    ],
)
def test_unresolved_or_recovered_submission_keeps_duplicate_protection(
    tmp_path, recovered, expected_state, expected_backend, monkeypatch):
    client = _RecoveringExecutor(recovered)
    manager = RunManager(RunStore(tmp_path / "runs"))
    use_test_native(monkeypatch, client)
    uncertain = reserve_submitting(manager, _record(manager, client, tmp_path))
    replacement = _record(manager, client, tmp_path)

    with pytest.raises(DuplicateSubmissionError):
        reserve_submitting(manager, replacement)
    assert client.recovery_calls == []
    assert manager.store.get(uncertain.id) == uncertain

    manager.refresh((uncertain,))
    with pytest.raises(DuplicateSubmissionError):
        reserve_submitting(manager, replacement)

    stored = manager.store.get(uncertain.id)
    assert stored.state == expected_state
    assert stored.execution.backend_id == expected_backend
    assert client.recovery_calls == [
        (uncertain.execution.submission_key, uncertain.execution, uncertain.updated_at)
    ]


def test_recovery_waits_for_owner_not_elapsed_time(tmp_path, monkeypatch):
    client = _RecoveringExecutor(None)
    manager = RunManager(RunStore(tmp_path / "runs"))
    peer = RunManager(RunStore(tmp_path / "runs"))
    use_test_native(monkeypatch, client)
    record = _record(manager, client, tmp_path)
    with manager.store.observation_lock(record):
        reserved = reserve_submitting(manager, record)
        assert peer.refresh((reserved,)) == (reserved,)
        assert client.recovery_calls == []

    assert peer.refresh((reserved,)) == (reserved,)
    client.recovered = "late-job"
    recovered, = peer.refresh((reserved,))
    assert recovered.execution.backend_id == "late-job"
    assert recovered.state == RunState.QUEUED
    assert len(client.recovery_calls) == 2


def test_recovered_identity_survives_failed_status_query(tmp_path, monkeypatch):
    client = _RecoveringExecutor("late-job")
    manager = RunManager(RunStore(tmp_path / "runs"))
    use_test_native(monkeypatch, client)
    reserved = reserve_submitting(manager, _record(manager, client, tmp_path))

    def fail_status(*executions):
        saved = manager.store.get(reserved.id)
        assert saved.execution.backend_id == "late-job"
        raise ConnectionError("status unavailable")

    monkeypatch.setattr(client, "status", fail_status, raising=False)
    with pytest.raises(ConnectionError, match="status unavailable"):
        manager.refresh((reserved,))
    saved = manager.store.get(reserved.id)
    assert saved.execution.backend_id == "late-job"
    owner = manager.store.observation_lock(saved)
    assert owner.acquire(blocking=False)
    owner.release()


@pytest.mark.parametrize("backend,key,message", [
    (DirectBackend, "submission-key", "The selected backend has no submission recovery"),
    (DirectBackend, None, "The selected backend has no submission recovery"),
    (SupervisedBackend, None, "No saved submission key"),
])
def test_unavailable_recovery_is_not_a_missing_receipt(tmp_path, monkeypatch, backend, key, message):
    client = execution_configuration(backend)
    manager = RunManager(RunStore(tmp_path / "runs"))
    use_test_native(monkeypatch, client)
    record = reserve_submitting(manager, RunRecord.new(store=manager.store,
        directory=tmp_path, target=client.target, backend=client.backend,
        submission_key=key,
    ))

    def unexpected(*args, **kwargs):
        pytest.fail("Recovery is unavailable; no backend operation should run")

    monkeypatch.setattr(type(client.target), "call", unexpected)
    with pytest.raises(UnsupportedCapability, match=message):
        recover_submission(record.execution)
    recovered, = manager.refresh((record,))
    assert recovered.state == RunState.UNKNOWN
    assert recovered.message == message
    assert recovered.execution.backend_id is None
    assert recovered.is_active
    assert manager.store.get(record.id) == recovered


@pytest.mark.parametrize("reply, error", [
    ({"state": "invalid"}, ValueError),
    ({"state": "queued", "error": 123}, TypeError),
])
def test_invalid_recovered_status_preserves_identity_before_ack(tmp_path, monkeypatch, reply, error):
    client = _RecoveringExecutor("late-job")
    manager = RunManager(RunStore(tmp_path / "runs"))
    use_test_native(monkeypatch, client)
    record = reserve_submitting(manager, _record(manager, client, tmp_path))
    acknowledged = []

    def recover(*args, **kwargs):
        return {"remote_id": "late-job", "status": reply}

    def acknowledge(execution):
        assert manager.store.get(record.id).execution.backend_id == "late-job"
        acknowledged.append(execution.backend_id)

    def unexpected(*args):
        pytest.fail("A malformed status must not trigger another backend query")

    monkeypatch.setattr(client, "recover_submission", recover, raising=False)
    monkeypatch.setattr(client, "acknowledge_submission", acknowledge, raising=False)
    monkeypatch.setattr(client, "status", unexpected, raising=False)
    with pytest.raises(error):
        manager.refresh((record,))
    saved = manager.store.get(record.id)
    assert saved.execution.backend_id == "late-job"
    assert saved.state == RunState.SUBMITTING
    assert acknowledged == ["late-job"]


@pytest.mark.parametrize("with_status", [False, True])
def test_recovery_only_establishes_identity_and_preserves_saved_paths(tmp_path, monkeypatch, with_status):
    from kkrunner.backends import SlurmBackend
    from kkrunner.backends.support.messages import status_reply
    from kkrunner.targets import SshTarget
    from kkrunner.files.manifest import FileMapping
    from kkrunner.runs.model import WorkingDirectory

    client = execution_configuration(SlurmBackend, target=SshTarget("cluster"), backend_options={"cluster": "test"})
    manager = RunManager(RunStore(tmp_path / "runs"))
    use_test_native(monkeypatch, client)
    files = FileManifest(
        outputs=named_outputs(stdout=FileEntry(str(tmp_path / "out"), remote_path="/scratch/case/out"), stderr=FileEntry(str(tmp_path / "err"), remote_path="/scratch/case/err")),
        mapping=FileMapping(str(tmp_path), "/scratch/case"),
    )
    record = reserve_submitting(manager, RunRecord.new(store=manager.store,
        directory=WorkingDirectory(str(tmp_path), "/scratch/case"),
        target=client.target, backend=client.backend, files=files,
        submission_key="submission-key",
    ))
    calls = []
    writes = []
    write = manager.store._write_unlocked

    def counted(record, **kwargs):
        writes.append((record.execution.backend_id, record.state))
        return write(record, **kwargs)

    monkeypatch.setattr(manager.store, "_write_unlocked", counted)

    def invoke(target, operation, key, backend_options, **kwargs):
        assert operation.method == "recover"
        assert key == record.execution.submission_key
        assert backend_options == {"cluster": "test"}
        assert kwargs["submitted_at"] == record.updated_at
        result = {"remote_id": "native-job"}
        if with_status:
            result["status"] = status_reply(RunState.QUEUED)
        return result

    def status(*executions):
        saved = manager.store.get(record.id)
        assert saved.execution.backend_id == "native-job"
        calls.extend(executions)
        return (ExecutionStatus(RunState.QUEUED),)

    monkeypatch.setattr(type(client.target), "call", invoke)
    monkeypatch.setattr(client, "acknowledge_submission", lambda execution: True, raising=False)
    monkeypatch.setattr(client, "status", status, raising=False)
    recovered, = manager.refresh((record,))
    assert recovered.state == RunState.QUEUED
    assert recovered.execution.backend_id == "native-job"
    assert recovered.execution.directory == record.execution.directory
    assert recovered.files == record.files
    assert manager.store.get(record.id).files == record.files
    assert len(calls) == (0 if with_status else 1)
    assert writes == (
        [("native-job", RunState.QUEUED)] if with_status
        else [("native-job", RunState.SUBMITTING), ("native-job", RunState.QUEUED)]
    )


@pytest.mark.parametrize("busy", [False, True])
def test_unresolved_submission_reads_history_only_in_ownership_scope(tmp_path, monkeypatch, busy):
    client = _RecoveringExecutor(None)
    manager = RunManager(RunStore(tmp_path / "runs"))
    use_test_native(monkeypatch, client)
    record = reserve_submitting(manager, _record(manager, client, tmp_path))
    reads = []
    get = manager.store.get

    def read(run_id):
        reads.append(run_id)
        return get(run_id)

    monkeypatch.setattr(manager.store, "get", read)
    owner = manager.store.observation_lock(record)
    if busy:
        assert owner.acquire(blocking=False)
    try:
        assert manager.refresh((record,)) == (record,)
        assert reads == [record.id]
        assert len(client.recovery_calls) == (0 if busy else 1)
    finally:
        if busy:
            owner.release()
    assert owner.acquire(blocking=False)
    owner.release()


@pytest.mark.parametrize("busy", [False, True])
def test_stale_preprocessing_refresh_reuses_ownership_for_submission_recovery(tmp_path, monkeypatch, busy):
    client = _RecoveringExecutor("late-job")
    manager = RunManager(RunStore(tmp_path / "runs"))
    use_test_native(monkeypatch, client)
    stale = manager.reserve(_record(manager, client, tmp_path))
    owner = manager.store.observation_lock(stale)
    with owner:
        submitting = stale.begin_submission()
    get = manager.store.get
    reads = []

    def read(run_id):
        reads.append(run_id)
        return get(run_id)

    monkeypatch.setattr(manager.store, "get", read)
    if busy:
        assert owner.acquire(blocking=False)
    try:
        recovered, = manager.refresh((stale,))
        assert reads == [stale.id]
        if busy:
            assert recovered == submitting
            assert client.recovery_calls == []
        else:
            assert recovered.execution.backend_id == "late-job"
            assert recovered.state == RunState.QUEUED
            assert len(client.recovery_calls) == 1
        assert recovered == get(stale.id)
    finally:
        if busy:
            owner.release()
    assert owner.acquire(blocking=False)
    owner.release()


@pytest.mark.parametrize("with_status", [False, True])
@pytest.mark.parametrize("retrieve_ended", [False, True])
def test_refresh_collects_recovered_remote_completion_according_to_policy(
    tmp_path, monkeypatch, with_status, retrieve_ended,
):
    from kkrunner import RunFileState
    from kkrunner.client import file_session
    from kkrunner.targets import SshTarget
    from kkrunner.files import FileMapping
    from kkrunner.files.availability import snapshot_result_files

    client = execution_configuration(SupervisedBackend, target=SshTarget("cluster"))
    manager = RunManager(RunStore(tmp_path / "runs"))
    use_test_native(monkeypatch, client)
    output = tmp_path / "out"
    record = reserve_submitting(manager, RunRecord.new(store=manager.store,
        directory=tmp_path, remote_directory="/remote/job",
        target=client.target, backend=client.backend,
        submission_key="submission-key",
        files=FileManifest(
            outputs=OutputFiles((FileEntry(output, "/remote/job/out"),), stdout_index=0),
            mapping=FileMapping(tmp_path, "/remote/job"),
        ),
    ))
    calls = []
    terminal = {"state": "finished", "return_code": 0}

    def invoke(target, operation, identity, *args, **kwargs):
        assert target == client.target
        method = operation.method
        calls.append(method)
        if method == "recover":
            assert identity == record.execution.submission_key
            result = {"remote_id": "native-job"}
            if with_status:
                result["status"] = terminal
            return result
        saved = manager.store.get(record.id)
        assert saved.execution.backend_id == "native-job"
        if method == "acknowledge_submission":
            assert identity == record.execution.submission_key
        elif method == "status":
            assert identity == ["native-job"]
            return [terminal]
        elif method == "acknowledge":
            assert identity == "native-job"
            assert saved.file_state == RunFileState.DONE
            assert saved.files.outputs.captured_at is not None
        else:
            pytest.fail(f"Unexpected remote operation: {method}")
        return True

    def collect(target, files, **kwargs):
        assert target == client.target
        saved = manager.store.get(record.id)
        assert saved.state == RunState.FINISHED
        assert saved.file_state == RunFileState.COLLECTING
        assert saved.files == files
        calls.append("collect")
        output.write_text("result")
        files = files.with_outputs(files.outputs.publish_results(availability={str(output): ("available", None)}))
        return snapshot_result_files(files, **kwargs), None

    monkeypatch.setattr(SshTarget, "call", invoke)
    monkeypatch.setattr(file_session, "collect_results", collect)

    recovered, = manager.refresh((record,), retrieve_ended=retrieve_ended)
    assert recovered.state == RunState.FINISHED
    assert recovered.execution.backend_id == "native-job"
    expected = ["recover", "acknowledge_submission"]
    if not with_status:
        expected.append("status")
    if retrieve_ended:
        expected += ["collect", "acknowledge"]
        assert recovered.file_state == RunFileState.DONE
    else:
        assert recovered.file_state == RunFileState.DISCOVERING
        assert not output.exists()
        assert recovered.files.outputs.captured_at is None
        assert calls == expected
        recovered, = manager.refresh((recovered,), retrieve_ended=True)
        expected += ["collect", "acknowledge"]
    assert recovered.file_state == RunFileState.DONE
    assert recovered.files.outputs.captured_at is not None
    assert output.read_text() == "result"
    assert manager.store.get(record.id) == recovered
    assert calls == expected


def test_recovered_identities_without_status_join_the_normal_refresh_batch(tmp_path, monkeypatch):
    manager = RunManager(RunStore(tmp_path / "runs"))
    client = execution_configuration(SupervisedBackend)

    def reserve(key):
        return reserve_submitting(manager, RunRecord.new(store=manager.store,
            directory=tmp_path, target=client.target, backend=client.backend,
            submission_key=key,
        ))

    known = reserve("a" * 32).update_native(ExecutionStatus(RunState.RUNNING), backend_id="known")
    missing = reserve("b" * 32)
    supplied = reserve("c" * 32)
    calls = []

    def invoke(target, operation, identity, *args, **kwargs):
        calls.append(operation.method)
        if operation.method == "recover":
            if identity == missing.execution.submission_key:
                return {"remote_id": "missing"}
            assert identity == supplied.execution.submission_key
            return {"remote_id": "supplied", "status": {"state": "running"}}
        if operation.method == "acknowledge_submission":
            record, backend_id = ((missing, "missing") if identity == missing.execution.submission_key
                                  else (supplied, "supplied"))
            assert manager.store.get(record.id).execution.backend_id == backend_id
            return True
        assert operation.method == "status"
        assert identity == ["known", "missing"]
        saved = manager.store.get(missing.id)
        assert saved.execution.backend_id == "missing"
        owner = manager.store.observation_lock(saved)
        assert owner.acquire(blocking=False)
        owner.release()
        return [{"state": "running"}, {"state": "queued"}]

    monkeypatch.setattr(type(client.target), "call", invoke)
    current = manager.refresh((known, missing, supplied, missing))
    assert tuple(record.execution.backend_id for record in current) == (
        "known", "missing", "supplied", "missing",
    )
    assert tuple(record.state for record in current) == (
        RunState.RUNNING, RunState.QUEUED, RunState.RUNNING, RunState.QUEUED,
    )
    assert current[1] is current[3]
    assert calls == ["recover", "acknowledge_submission", "recover", "acknowledge_submission", "status"]
