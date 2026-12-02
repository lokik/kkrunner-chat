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


@pytest.mark.parametrize("reply, error, message", [
    *[(reply, RuntimeError, "no valid remote_id") for reply in ({}, {"remote_id": ""}, {"remote_id": True},
                                                               {"remote_id": 42}, [], "invalid")],
    (NotImplementedError("scheduler cannot recover"), UnsupportedCapability, "scheduler cannot recover"),
])
def test_recovery_rejects_malformed_or_unsupported_receipts(tmp_path, monkeypatch, reply, error, message):
    client = execution_configuration(SupervisedBackend)
    record = _record(RunManager(), client, tmp_path)

    def recover(*args, **kwargs):
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(type(client.target), "call", recover)
    with pytest.raises(error, match=message):
        recover_submission(record.execution)


@pytest.mark.parametrize("stale_preprocessing, recovery", [
    (True, "known"), (False, "missing"), (True, "unsupported"), (False, "unavailable"), (False, "corrupt"),
])
def test_submission_recovery_respects_ownership_and_duplicate_protection(tmp_path, monkeypatch, stale_preprocessing, recovery):
    client = execution_configuration(SupervisedBackend)
    manager = RunManager(RunStore(tmp_path / "runs"))
    peer = RunManager(RunStore(manager.store.directory))
    stale = manager.reserve(_record(manager, client, tmp_path))
    replacement = _record(manager, client, tmp_path)
    calls = []

    def invoke(target, operation, identity, *args, **kwargs):
        calls.append(operation.method)
        if operation.method == "status":
            assert manager.store.get(stale.id).execution.backend_id == "existing-job"
            assert identity == ["existing-job"]
            return [{"state": "queued"}]
        assert operation.method == "recover"
        assert identity == submitting.execution.submission_key
        error = {"unsupported": NotImplementedError, "unavailable": ConnectionError, "corrupt": ValueError}.get(recovery)
        if error:
            raise error(recovery)
        return None if recovery == "missing" else {"remote_id": "existing-job"}

    monkeypatch.setattr(type(client.target), "call", invoke)
    with manager.store.observation_lock(stale):
        submitting = stale.begin_submission()
        reference = stale if stale_preprocessing else submitting
        assert peer.refresh((reference,)) == (submitting,)
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(peer, replacement)
        assert not calls

    refreshed, = peer.refresh((reference,))
    expected = {"known": RunState.QUEUED, "unsupported": RunState.UNKNOWN}.get(recovery, RunState.SUBMITTING)
    assert refreshed.state == expected
    assert refreshed.execution.backend_id == ("existing-job" if recovery == "known" else None)
    assert calls == (["recover", "status"] if recovery == "known" else ["recover"])
    assert manager.store.get(submitting.id) == refreshed
    with pytest.raises(DuplicateSubmissionError):
        reserve_submitting(peer, replacement)
    if expected == RunState.SUBMITTING:
        if recovery != "missing":
            assert refreshed.message
        recovery = "known"
        recovered, = peer.refresh((refreshed,))
        assert (recovered.state, recovered.execution.backend_id) == (RunState.QUEUED, "existing-job")
        assert calls == ["recover", "recover", "status"]


@pytest.mark.parametrize("backend,key,message", [
    (DirectBackend, "submission-key", "The selected backend has no submission recovery"),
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


@pytest.mark.parametrize("reply", [{"state": "invalid"}, {"state": "running"}, None])
def test_recovered_identity_is_durable_before_failed_status(tmp_path, monkeypatch, reply):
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
        assert operation.method == "status" and identity == ["late-job"]
        assert reply is None
        raise ConnectionError("status unavailable")

    monkeypatch.setattr(type(client.target), "call", invoke)
    if reply == {"state": "running"}:
        def interrupt(_):
            raise KeyboardInterrupt("decoder interrupted")
        monkeypatch.setattr("kkrunner.client.backend_execution.decode_job_status", interrupt)
        with pytest.raises(KeyboardInterrupt, match="decoder interrupted"):
            manager.refresh((record,))
        assert manager.store.get(record.id).state == RunState.SUBMITTING
    else:
        recovered, = manager.refresh((record,))
        assert recovered.state == RunState.UNKNOWN and recovered.message
    assert calls == (["recover"] if reply is not None else ["recover", "status"])
    saved = manager.store.get(record.id)
    assert saved.execution.backend_id == "late-job"
    owner = manager.store.observation_lock(saved)
    assert owner.acquire(blocking=False)
    owner.release()


def test_slurm_recovery_preserves_saved_paths_and_configuration(tmp_path, monkeypatch):
    from kkrunner.backends import SlurmBackend
    from kkrunner.targets import SshTarget
    from kkrunner.files.manifest import FileMapping
    from kkrunner.runs.model import WorkingDirectory

    client = execution_configuration(SlurmBackend, target=SshTarget("cluster"), backend_options={"cluster": "test"})
    manager = RunManager(RunStore(tmp_path / "runs"))
    files = FileManifest(
        outputs=named_outputs(stdout=FileEntry(tmp_path / "out", "/scratch/case/out"),
                              stderr=FileEntry(tmp_path / "err", "/scratch/case/err")),
        mapping=FileMapping(tmp_path, "/scratch/case"))
    record = reserve_submitting(manager, RunRecord.new(store=manager.store,
        directory=WorkingDirectory(str(tmp_path), "/scratch/case"), target=client.target,
        backend=client.backend, files=files, submission_key="submission-key"))

    def invoke(target, operation, key, backend_options, **kwargs):
        assert operation.method == "recover"
        assert key == record.execution.submission_key
        assert backend_options == {"cluster": "test"}
        assert kwargs["submitted_at"] == record.created_at
        return {"remote_id": "native-job", "status": {"state": "queued"}}

    monkeypatch.setattr(type(client.target), "call", invoke)
    recovered, = manager.refresh((record,))
    assert recovered.state == RunState.QUEUED
    assert recovered.execution.backend_id == "native-job"
    assert recovered.execution.directory == record.execution.directory
    assert recovered.files == record.files
    assert manager.store.get(record.id) == recovered


def test_recovered_identities_without_status_join_the_normal_refresh_batch(tmp_path, monkeypatch):
    manager = RunManager(RunStore(tmp_path / "runs"))
    client = execution_configuration(SupervisedBackend)
    known, busy, missing, supplied, unavailable = (
        reserve_submitting(manager, RunRecord.new(store=manager.store, directory=tmp_path,
            target=client.target, backend=client.backend, submission_key=key * 32))
        for key in "abcde")
    known.update_native(ExecutionStatus(RunState.QUEUED), backend_id="known")
    busy.update_native(ExecutionStatus(RunState.QUEUED), backend_id="busy")
    calls = []

    def invoke(target, operation, identity, *args, **kwargs):
        calls.append(operation.method)
        if operation.method == "recover":
            if identity == unavailable.execution.submission_key:
                raise ConnectionError("recovery unavailable")
            return ({"remote_id": "missing"} if identity == missing.execution.submission_key
                    else {"remote_id": "supplied", "status": {"state": "running"}})
        assert operation.method == "status" and identity == ["known", "busy", "missing"]
        for record, job in ((supplied, "supplied"), (missing, "missing")):
            assert manager.store.get(record.id).execution.backend_id == job
        return [{"state": "running"}, {"state": "running"}, {"state": "queued"}]

    monkeypatch.setattr(type(client.target), "call", invoke)
    with manager.store.observation_lock(busy):
        current = manager.refresh((unavailable, known, busy, missing, supplied, missing))
    assert [(record.execution.backend_id, record.state.value) for record in current] == [
        (None, "submitting"), ("known", "running"), ("busy", "running"), ("missing", "queued"),
        ("supplied", "running"), ("missing", "queued")]
    assert current[3] is current[5]
    assert all(record == manager.store.get(record.id) for record in current)
    assert calls == ["recover", "recover", "recover", "status"]
