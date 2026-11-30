"""Backend execution status and recovery remain separate from client file transfer."""

import asyncio

import pytest

from ._helpers import dated_id

from kkrunner import RunFileState
from kkrunner import RunState
from kkrunner.client import ExecutionClient, SshTarget
from kkrunner.backends.config import BackendConfig
from kkrunner.files import FileManifest
from kkrunner.runs import ExecutionMetadata, FailurePhase, RunRecord, WorkingDirectory


def _run(native_id, *, backend="psij", submission_key=None):
    transport = SshTarget("cluster")
    return RunRecord(
        id=dated_id(created_at="2026-10-13T08:00:00+00:00"),
        state=RunState.RUNNING, file_state=RunFileState.WAITING,
        created_at="2026-10-13T08:00:00+00:00",
        updated_at="2026-10-13T08:00:00+00:00",
        execution=ExecutionMetadata(transport, WorkingDirectory("/local/case", "/work/case"), native_id,
                                    submission_key=submission_key, backend=BackendConfig(backend)),
        files=FileManifest(),
        metadata={"test": {"task": "DOS"}},
        processing_required=True,
    )


def test_remote_endpoint_status_queries_opaque_handles_in_one_batch(monkeypatch):
    executor = ExecutionClient("psij", target=SshTarget("cluster"))
    calls = []
    replies = {
        "job-1": {"state": "running", "return_code": None},
        "job-2": {
            "state": "failed",
            "failure_phase": "launch",
            "error": "missing executable",
        },
    }

    def request(self, operation, *args, **kwargs):
        calls.append((operation.method, args, kwargs))
        return [replies[identity] for identity in args[0]]

    monkeypatch.setattr(SshTarget, "call_sync", request)
    statuses = executor.status(*(_run(ref).execution for ref in ("job-1", "job-2")))
    assert calls == [("status", (["job-1", "job-2"],), {})]
    assert [status.state for status in statuses] == [RunState.RUNNING, RunState.FAILED]
    assert statuses[1].failure_phase == FailurePhase.LAUNCH
    assert "missing executable" in statuses[1].message


def test_remote_terminal_status_does_not_claim_client_completion(monkeypatch):
    executor = ExecutionClient("kkrunner", target=SshTarget("cluster"))
    calls = []

    def request(self, operation, *args, **kwargs):
        calls.append((operation.method, args, kwargs))
        return [{"state": "finished", "return_code": 0}]

    monkeypatch.setattr(SshTarget, "call_sync", request)
    (status,) = executor.status(_run("opaque-process", backend="kkrunner").execution)
    assert status.state == RunState.FINISHED
    assert calls == [("status", (["opaque-process"],), {})]


def test_remote_endpoint_status_rejects_reference_for_other_backend():
    executor = ExecutionClient("kkrunner", target=SshTarget("cluster"))
    with pytest.raises(ValueError, match="different transport or backend"):
        executor.status(_run("job", backend="psij").execution)


def test_recovery_proves_identity_without_claiming_execution_status(monkeypatch):
    executor = ExecutionClient("kkrunner", target=SshTarget("cluster"))
    calls = []

    async def request(action, *args, **kwargs):
        calls.append((action, args, kwargs))
        return {
            "state": "running", "remote_id": "opaque-job", "directory": "/work/case",
            "output_file": "/work/case/run.out", "error_file": "/work/case/run.err",
        }

    async def resolve_path(*args, **kwargs):
        pytest.fail("Recovery must use the persisted target directory")

    monkeypatch.setattr(type(executor.target), "resolve_path", resolve_path)
    executor._invoke = request
    result = asyncio.run(executor.recover_submission_async(
        _run(None, backend="kkrunner", submission_key="submission-1").execution,
        submitted_at="2026-10-13T08:00:00+02:00",
    ))
    assert calls == [(
        "recover",
        ("submission-1", {"backend_options": {}, "directory": "/work/case"}),
        {"submitted_at": "2026-10-13T08:00:00+02:00"},
    )]
    assert result == {
        "remote_id": "opaque-job",
        "directory": "/work/case",
        "output_file": "/work/case/run.out",
        "error_file": "/work/case/run.err",
    }


@pytest.mark.parametrize(
    "facts, expected_state",
    [
        ({"state": "running"}, RunState.RUNNING),
        ({"state": "finished", "return_code": 0}, RunState.FINISHED),
        ({"state": "failed", "return_code": 7, "failure_phase": "execution"}, RunState.FAILED),
        ({"state": "failed", "failure_phase": "launch"}, RunState.FAILED),
        ({"state": "failed", "failure_phase": "submission"}, RunState.FAILED),
        ({"state": "cancelled", "return_code": 130}, RunState.CANCELLED),
        ({"state": "unknown"}, RunState.UNKNOWN),
    ],
)
def test_status_reports_backend_facts_without_claiming_client_transfer(facts, expected_state, monkeypatch):
    executor = ExecutionClient("kkrunner", target=SshTarget("cluster"))

    def request(self, operation, *args, **kwargs):
        assert operation.method == "status"
        assert args == (["opaque-job"],)
        return [dict(facts)]

    monkeypatch.setattr(SshTarget, "call_sync", request)
    (status,) = executor.status(_run("opaque-job", backend="kkrunner").execution)
    assert status.state == expected_state
    assert status.return_code == facts.get("return_code")
    assert status.failure_phase == (
        None if facts.get("failure_phase") is None else FailurePhase(facts["failure_phase"])
    )


def test_read_only_status_keeps_native_and_file_failures_separate():
    from dataclasses import replace
    from kkrunner.execution import ExecutionStatus
    from kkrunner.runs.observation import record_facts

    record = replace(
        _run("native"), state=RunState.FAILED, return_code=7,
        failure_phase=FailurePhase.EXECUTION, message="execution failed",
        file_state=RunFileState.FAILED, file_failure_phase=FailurePhase.DOWNLOAD,
        file_message="download failed",
    )
    facts = record_facts(record)
    assert facts == {
        "state": "failed", "return_code": 7, "failure_phase": "execution",
        "error": "execution failed", "file_state": "failed",
        "file_failure_phase": "download", "file_error": "download failed",
    }
    observed = ExecutionStatus(RunState.FAILED, return_code=8,
                               failure_phase=FailurePhase.OUTPUT, message="native observation",
                               file_error="uncommitted publication failure")
    assert record_facts(record, status=observed) == {
        **facts, "return_code": 8, "failure_phase": "output", "error": "native observation",
    }


def test_read_only_terminal_status_does_not_query_backend(monkeypatch):
    from dataclasses import replace
    from kkrunner.runs.observation import status_record

    record = replace(_run("native"), state=RunState.FINISHED, return_code=0)

    def unexpected(*args, **kwargs):
        pytest.fail("A recorded terminal result must not query the backend")

    monkeypatch.setattr(type(record.execution.target), "call_sync", unexpected)
    facts = status_record(record)
    assert facts["state"] == "finished"
    assert facts["return_code"] == 0
    assert facts["file_state"] == record.file_state.value


def test_slurm_explicit_and_historical_status_join_live_poll(monkeypatch):
    from kkrunner.client import slurm
    from kkrunner.runs.observation import status_record

    monkeypatch.setattr(slurm, "_INITIAL_BATCH_DELAY", 0.1)
    executor = ExecutionClient("slurm", target=SshTarget("cluster"))
    from tests.test_slurm import handle

    first = _run(handle("1"), backend="slurm")
    second = _run(handle("2"), backend="slurm")
    calls = []

    async def request(self, operation, identities):
        assert operation.method == "status"
        calls.append(set(identities))
        return [{"state": "finished", "return_code": 0} for _ in identities]

    monkeypatch.setattr(SshTarget, "call", request)

    async def exercise():
        polled, explicit, historical = await asyncio.gather(
            slurm.wait_slurm(executor.target, first.execution.backend_id),
            executor.status_async(second.execution, first.execution, second.execution),
            asyncio.to_thread(status_record, first),
        )
        assert polled["state"] == historical["state"] == "finished"
        assert [status.state for status in explicit] == [RunState.FINISHED] * 3

    asyncio.run(asyncio.wait_for(exercise(), 3))
    assert calls == [{first.execution.backend_id, second.execution.backend_id}]
