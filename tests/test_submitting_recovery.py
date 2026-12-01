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

def _record(manager, client, tmp_path):
    return RunRecord.new(store=manager.store,
        directory=tmp_path, target=client.target, backend=client.backend,
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(str(tmp_path / "shared.out")),), stdout_index=0)),
        submission_key="submission-key",
    )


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


@pytest.mark.parametrize("stale_preprocessing", [False, True])
@pytest.mark.parametrize("recovery", ["known", "missing", "unsupported"])
def test_submission_recovery_respects_ownership_and_duplicate_protection(
    tmp_path, monkeypatch, stale_preprocessing, recovery,
):
    from threading import get_ident

    client = execution_configuration(SupervisedBackend)
    manager = RunManager(RunStore(tmp_path / "runs"))
    peer = RunManager(RunStore(tmp_path / "runs"))
    record = _record(manager, client, tmp_path)
    stale = manager.reserve(record)
    owner = manager.store.observation_lock(stale)
    with owner:
        submitting = stale.begin_submission()
        reference = stale if stale_preprocessing else submitting
        replacement = _record(manager, client, tmp_path)
        calls = []
        caller = get_ident()
        reply = recovery

        def invoke(target, operation, identity, *args, **kwargs):
            assert get_ident() == caller
            assert target == client.target
            calls.append(operation.method)
            if operation.method == "recover":
                assert identity == submitting.execution.submission_key
                assert kwargs["submitted_at"] == submitting.updated_at
                if reply == "unsupported":
                    raise NotImplementedError("unsupported")
                return None if reply == "missing" else {"remote_id": "existing-job"}
            saved = manager.store.get(submitting.id)
            assert saved.execution.backend_id == "existing-job"
            if operation.method == "acknowledge_submission":
                assert identity == submitting.execution.submission_key
                return True
            assert operation.method == "status"
            assert identity == ["existing-job"]
            return [{"state": "queued"}]

        monkeypatch.setattr(type(client.target), "call", invoke)
        assert peer.refresh((reference,)) == (submitting,)
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(peer, replacement)
        assert not calls

    refreshed, = peer.refresh((reference,))
    expected = {"known": RunState.QUEUED, "missing": RunState.SUBMITTING,
                "unsupported": RunState.UNKNOWN}[recovery]
    assert refreshed.state == expected
    assert refreshed.execution.backend_id == ("existing-job" if recovery == "known" else None)
    assert calls == (["recover", "acknowledge_submission", "status"] if recovery == "known" else ["recover"])
    assert manager.store.get(submitting.id) == refreshed
    with pytest.raises(DuplicateSubmissionError):
        reserve_submitting(peer, replacement)
    if recovery == "missing":
        reply = "known"
        recovered, = peer.refresh((refreshed,))
        assert (recovered.state, recovered.execution.backend_id) == (RunState.QUEUED, "existing-job")
        assert calls == ["recover", "recover", "acknowledge_submission", "status"]
    assert owner.acquire(blocking=False)
    owner.release()


@pytest.mark.parametrize("backend,key,message", [
    (DirectBackend, "submission-key", "The selected backend has no submission recovery"),
    (DirectBackend, None, "The selected backend has no submission recovery"),
    ("psij", "submission-key", "The selected backend has no submission recovery"),
    (SupervisedBackend, None, "No saved submission key"),
])
def test_unavailable_recovery_is_not_a_missing_receipt(tmp_path, monkeypatch, backend, key, message):
    client = execution_configuration(backend, backend_options={"executor_name": "pbs"} if backend == "psij" else None)
    manager = RunManager(RunStore(tmp_path / "runs"))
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
    (None, None),
])
def test_recovered_identity_is_durable_before_ack_and_failed_status(tmp_path, monkeypatch, reply, error):
    client = execution_configuration(SupervisedBackend)
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = reserve_submitting(manager, _record(manager, client, tmp_path))
    calls = []

    def invoke(target, operation, identity, *args, **kwargs):
        calls.append(operation.method)
        if operation.method == "recover":
            assert identity == record.execution.submission_key
            result = {"remote_id": "late-job"}
            if reply is not None:
                result["status"] = reply
            return result
        saved = manager.store.get(record.id)
        assert saved.execution.backend_id == "late-job"
        if operation.method == "acknowledge_submission":
            assert identity == record.execution.submission_key
            return True
        assert operation.method == "status" and identity == ["late-job"]
        assert reply is None
        raise ConnectionError("status unavailable")

    monkeypatch.setattr(type(client.target), "call", invoke)
    if error is not None:
        with pytest.raises(error):
            manager.refresh((record,))
        assert calls == ["recover", "acknowledge_submission"]
        assert manager.store.get(record.id).state == RunState.SUBMITTING
    else:
        recovered, = manager.refresh((record,))
        assert recovered.state == RunState.UNKNOWN
        assert "status unavailable" in recovered.message
        assert calls == ["recover", "acknowledge_submission", "status"]
        assert manager.store.get(record.id) == recovered
    saved = manager.store.get(record.id)
    assert saved.execution.backend_id == "late-job"
    owner = manager.store.observation_lock(saved)
    assert owner.acquire(blocking=False)
    owner.release()


@pytest.mark.parametrize("with_status", [False, True])
def test_recovery_only_establishes_identity_and_preserves_saved_paths(tmp_path, monkeypatch, with_status):
    from kkrunner.backends import SlurmBackend
    from kkrunner.backends.support.messages import status_reply
    from kkrunner.targets import SshTarget
    from kkrunner.files.manifest import FileMapping
    from kkrunner.runs.model import WorkingDirectory

    client = execution_configuration(SlurmBackend, target=SshTarget("cluster"), backend_options={"cluster": "test"})
    manager = RunManager(RunStore(tmp_path / "runs"))
    files = FileManifest(
        outputs=named_outputs(stdout=FileEntry(str(tmp_path / "out"), remote_path="/scratch/case/out"), stderr=FileEntry(str(tmp_path / "err"), remote_path="/scratch/case/err")),
        mapping=FileMapping(str(tmp_path), "/scratch/case"))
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

    async def status(target, identities):
        assert target == client.target
        assert identities == ["native-job"]
        saved = manager.store.get(record.id)
        assert saved.execution.backend_id == "native-job"
        calls.extend(identities)
        return (ExecutionStatus(RunState.QUEUED),)

    monkeypatch.setattr(type(client.target), "call", invoke)
    monkeypatch.setattr("kkrunner.client.slurm.status_slurm", status)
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
    output = tmp_path / "out"
    record = reserve_submitting(manager, RunRecord.new(store=manager.store,
        directory=tmp_path, remote_directory="/remote/job",
        target=client.target, backend=client.backend,
        submission_key="submission-key",
        files=FileManifest(
            outputs=OutputFiles(declarations=(FileEntry(output, "/remote/job/out"),), stdout_index=0),
            mapping=FileMapping(tmp_path, "/remote/job")),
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
