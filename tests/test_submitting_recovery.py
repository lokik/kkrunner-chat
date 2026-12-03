from tests._helpers import assert_observation_available
from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from tests._helpers import named_outputs
from tests._helpers import execution_configuration

import pytest

from kkrunner import RunState, RunStore
from kkrunner.backends import DirectBackend, SupervisedBackend, SlurmBackend
from kkrunner.targets import SshTarget
from kkrunner.files import FileMapping

from kkrunner.files import FileEntry, FileManifest
from kkrunner.runs import DuplicateSubmissionError
from kkrunner.execution import ExecutionStatus
from kkrunner.runs.manager import RunManager

def _record(manager, client, tmp_path, *, key="submission-key"):
    remote = None if client.target.is_local else "/scratch/case"
    path = FileEntry(tmp_path / "shared.out", remote + "/shared.out" if remote else None)
    return RunRecord.new(store=manager.store, directory=tmp_path, remote_directory=remote,
        target=client.target, backend=client.backend, submission_key=key,
        files=FileManifest(outputs=named_outputs(stdout=path),
            mapping=FileMapping(tmp_path, remote) if remote else None))


@pytest.mark.parametrize("stale_preprocessing, recovery", [
    (True, "known"), (False, "missing"), (True, "unsupported"), (False, "unavailable"), (False, "corrupt"),
    (False, "no_key"), (False, "no_backend_recovery"),
    *((False, mode) for mode in ("invalid_status", "interrupt_status", "status_unavailable", "slurm")),
    *((False, reply) for reply in ({}, {"remote_id": ""}, {"remote_id": True}, {"remote_id": 42}, [], "invalid")),
])
def test_submission_recovery_respects_ownership_and_duplicate_protection(tmp_path, monkeypatch, stale_preprocessing, recovery):
    unavailable = {
        "no_key": "No saved submission key", "no_backend_recovery": "The selected backend has no submission recovery",
    }.get(recovery) if isinstance(recovery, str) else None
    client = (execution_configuration(SlurmBackend, target=SshTarget("cluster"), backend_options={"cluster": "test"})
              if recovery == "slurm" else execution_configuration(
                  DirectBackend if recovery == "no_backend_recovery" else SupervisedBackend))
    manager = RunManager(RunStore(tmp_path / "runs"))
    peer = RunManager(RunStore(manager.store.directory))
    stale = manager.reserve(_record(manager, client, tmp_path, key=None if recovery == "no_key" else "submission-key"))
    replacement = _record(manager, client, tmp_path)
    calls = []

    def invoke(target, operation, identity, *args, **kwargs):
        assert unavailable is None, "Unsupported recovery must not perform a native call"
        calls.append(operation.method)
        if operation.method == "cancel":
            assert recovery == "known" and identity == "existing-job"
            return {"state": "cancelled"}
        if operation.method == "status":
            assert manager.store.get(stale.id).execution.backend_id == "existing-job"
            assert identity == ["existing-job"]
            if recovery == "status_unavailable":
                raise ConnectionError("status unavailable")
            return [{"state": "queued"}]
        assert operation.method == "recover"
        assert identity == submitting.execution.submission_key
        assert args == (dict(client.backend.options),)
        assert kwargs["submitted_at"] == submitting.created_at
        if not isinstance(recovery, str) or recovery == "invalid":
            return recovery
        error = {"unsupported": NotImplementedError, "unavailable": ConnectionError, "corrupt": ValueError}.get(recovery)
        if error:
            raise error(recovery)
        if recovery == "missing":
            return None
        reply = {"remote_id": "existing-job"}
        if recovery in ("invalid_status", "interrupt_status", "slurm"):
            reply["status"] = {"state": {"invalid_status": "invalid", "interrupt_status": "running", "slurm": "queued"}[recovery]}
        return reply

    monkeypatch.setattr(type(client.target), "call", invoke)
    with manager.store.observation_lock(stale):
        submitting = stale.begin_submission()
        reference = stale if stale_preprocessing else submitting
        assert peer.refresh((reference,)) == (submitting,)
        assert not peer.reconcile_acknowledgements(submitting)
        assert peer.store.get(submitting.id) == submitting
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(peer, replacement)
        assert not calls

    malformed = not isinstance(recovery, str) or recovery == "invalid"
    accepted = recovery in ("known", "slurm", "invalid_status", "interrupt_status", "status_unavailable")
    if recovery == "interrupt_status":
        def interrupt(_):
            raise KeyboardInterrupt("decoder interrupted")
        monkeypatch.setattr("kkrunner.client.backend_execution.decode_job_status", interrupt)
        with pytest.raises(KeyboardInterrupt, match="decoder interrupted"):
            peer.refresh((reference,))
        refreshed = peer.store.get(reference.id)
        expected = RunState.SUBMITTING
    else:
        refreshed, = peer.refresh((reference,))
        expected = (RunState.QUEUED if recovery in ("known", "slurm") else RunState.UNKNOWN
                    if accepted or unavailable or recovery == "unsupported" else RunState.SUBMITTING)
    assert refreshed.state == expected
    assert refreshed.execution == (submitting.execution.submitted("existing-job") if accepted else submitting.execution)
    assert refreshed.files == submitting.files
    assert calls == ([] if unavailable else ["recover", "status"]
                     if recovery in ("known", "status_unavailable") else ["recover"])
    assert_observation_available(manager.store, refreshed)
    if recovery in ("invalid_status", "status_unavailable"):
        assert refreshed.message
    if unavailable:
        assert refreshed.message == unavailable and refreshed.is_active
    elif malformed:
        assert "no valid remote_id" in refreshed.message
    elif recovery == "unsupported":
        assert "unsupported" in refreshed.message
    assert manager.store.get(submitting.id) == refreshed
    with pytest.raises(DuplicateSubmissionError):
        reserve_submitting(peer, replacement)
    if expected == RunState.SUBMITTING and not accepted:
        if recovery != "missing":
            assert refreshed.message
        retry_through_run = recovery == "missing"
        recovery = "known"
        if retry_through_run:
            run = peer.attach(refreshed)
            assert run.refresh() == RunState.QUEUED
            recovered = run.record
            assert recovered == peer.store.get(run.id)
            assert calls == ["recover", "recover", "status"]
            run.cancel()
            assert run.state == RunState.CANCELLED and calls[-1] == "cancel"
            run.close()
        else:
            recovered, = peer.refresh((refreshed,))
            assert calls == ["recover", "recover", "status"]
        assert (recovered.state, recovered.execution.backend_id) == (RunState.QUEUED, "existing-job")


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
