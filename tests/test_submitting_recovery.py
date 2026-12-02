from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from tests._helpers import named_outputs
from tests._helpers import execution_configuration

import pytest
from kkrunner.files import OutputFiles

from kkrunner import RunState, RunStore
from kkrunner.backends import DirectBackend, SupervisedBackend

from kkrunner.files import FileEntry, FileManifest
from kkrunner.runs import DuplicateSubmissionError
from kkrunner.execution import ExecutionStatus
from kkrunner.runs.manager import RunManager

def _record(manager, client, tmp_path, *, key="submission-key"):
    return RunRecord.new(store=manager.store,
        directory=tmp_path, target=client.target, backend=client.backend,
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(str(tmp_path / "shared.out")),), stdout_index=0)),
        submission_key=key,
    )


@pytest.mark.parametrize("stale_preprocessing, recovery", [
    (True, "known"), (False, "missing"), (True, "unsupported"), (False, "unavailable"), (False, "corrupt"),
    (False, "no_key"), (False, "no_backend_recovery"),
    *((False, reply) for reply in ({}, {"remote_id": ""}, {"remote_id": True}, {"remote_id": 42}, [], "invalid")),
])
def test_submission_recovery_respects_ownership_and_duplicate_protection(tmp_path, monkeypatch, stale_preprocessing, recovery):
    unavailable = {
        "no_key": "No saved submission key", "no_backend_recovery": "The selected backend has no submission recovery",
    }.get(recovery) if isinstance(recovery, str) else None
    client = execution_configuration(DirectBackend if recovery == "no_backend_recovery" else SupervisedBackend)
    manager = RunManager(RunStore(tmp_path / "runs"))
    peer = RunManager(RunStore(manager.store.directory))
    stale = manager.reserve(_record(manager, client, tmp_path, key=None if recovery == "no_key" else "submission-key"))
    replacement = _record(manager, client, tmp_path)
    calls = []

    def invoke(target, operation, identity, *args, **kwargs):
        assert unavailable is None, "Unsupported recovery must not perform a native call"
        calls.append(operation.method)
        if operation.method == "status":
            assert manager.store.get(stale.id).execution.backend_id == "existing-job"
            assert identity == ["existing-job"]
            return [{"state": "queued"}]
        assert operation.method == "recover"
        assert identity == submitting.execution.submission_key
        if not isinstance(recovery, str) or recovery == "invalid":
            return recovery
        error = {"unsupported": NotImplementedError, "unavailable": ConnectionError, "corrupt": ValueError}.get(recovery)
        if error:
            raise error(recovery)
        return None if recovery == "missing" else {"remote_id": "existing-job"}

    monkeypatch.setattr(type(client.target), "call", invoke)
    with manager.store.observation_lock(stale):
        submitting = stale.begin_submission()
        reference = stale if stale_preprocessing else submitting
        assert peer.refresh((reference,)) == (submitting,)
        with monkeypatch.context() as patch:
            patch.setattr(peer.store, "runs", lambda *a, **k: pytest.fail("Selected receipt needs no history scan"))
            for selected in (submitting, submitting.id):
                assert not peer.reconcile_acknowledgements(selected)
        assert peer.store.get(submitting.id) == submitting
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(peer, replacement)
        assert not calls

    malformed = not isinstance(recovery, str) or recovery == "invalid"
    refreshed, = peer.refresh((reference,))
    expected = RunState.QUEUED if recovery == "known" else RunState.UNKNOWN if unavailable or recovery == "unsupported" else RunState.SUBMITTING
    assert refreshed.state == expected
    assert refreshed.execution.backend_id == ("existing-job" if recovery == "known" else None)
    assert calls == ([] if unavailable else ["recover", "status"] if recovery == "known" else ["recover"])
    if unavailable:
        assert refreshed.message == unavailable and refreshed.is_active
    elif malformed:
        assert "no valid remote_id" in refreshed.message
    elif recovery == "unsupported":
        assert "unsupported" in refreshed.message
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


@pytest.mark.parametrize("reply, slurm", [
    ({"state": "invalid"}, False), ({"state": "running"}, False), (None, False),
    ({"state": "queued"}, True),
])
def test_recovery_commits_identity_without_changing_configuration(tmp_path, monkeypatch, reply, slurm):
    from kkrunner.backends import SlurmBackend
    from kkrunner.targets import SshTarget
    from kkrunner.files.manifest import FileMapping
    from kkrunner.runs.model import WorkingDirectory

    manager = RunManager(RunStore(tmp_path / "runs"))
    if slurm:
        client = execution_configuration(SlurmBackend, target=SshTarget("cluster"), backend_options={"cluster": "test"})
        files = FileManifest(outputs=named_outputs(stdout=FileEntry(tmp_path / "out", "/scratch/case/out"),
            stderr=FileEntry(tmp_path / "err", "/scratch/case/err")), mapping=FileMapping(tmp_path, "/scratch/case"))
        candidate = RunRecord.new(store=manager.store, directory=WorkingDirectory(str(tmp_path), "/scratch/case"),
            target=client.target, backend=client.backend, files=files, submission_key="submission-key")
    else:
        client = execution_configuration(SupervisedBackend)
        candidate = _record(manager, client, tmp_path)
    record = reserve_submitting(manager, candidate)
    calls = []

    def invoke(target, operation, identity, *args, **kwargs):
        calls.append(operation.method)
        if operation.method == "recover":
            assert identity == record.execution.submission_key
            assert args == (dict(client.backend.options),)
            assert kwargs["submitted_at"] == record.created_at
            return {"remote_id": "late-job", **({"status": reply} if reply is not None else {})}
        assert manager.store.get(record.id).execution.backend_id == "late-job"
        assert operation.method == "status" and identity == ["late-job"] and reply is None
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
        assert recovered.state == (RunState.QUEUED if slurm else RunState.UNKNOWN)
        if not slurm:
            assert recovered.message
        assert manager.store.get(record.id) == recovered
    assert calls == (["recover"] if reply is not None else ["recover", "status"])
    saved = manager.store.get(record.id)
    assert saved.execution == record.execution.submitted("late-job") and saved.files == record.files
    owner = manager.store.observation_lock(saved)
    assert owner.acquire(blocking=False)
    owner.release()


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
