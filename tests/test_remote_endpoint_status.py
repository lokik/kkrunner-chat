"""Backend execution status and recovery remain separate from client file transfer."""

from tests._helpers import execution_configuration
from kkrunner.client.backend_execution import status_executions, recover_submission

import asyncio

import pytest

from ._helpers import dated_id

from kkrunner import RunFileState
from kkrunner import RunState
from kkrunner.targets import SshTarget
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
    executor = execution_configuration("psij", target=SshTarget("cluster"))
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

    monkeypatch.setattr(SshTarget, "call", request)
    statuses = status_executions(*(_run(ref).execution for ref in ("job-1", "job-2")))
    assert calls == [("status", (["job-1", "job-2"],), {})]
    assert [status.state for status in statuses] == [RunState.RUNNING, RunState.FAILED]
    assert statuses[1].failure_phase == FailurePhase.LAUNCH
    assert "missing executable" in statuses[1].message


def test_recovery_proves_identity_without_claiming_execution_status(monkeypatch):
    executor = execution_configuration("kkrunner", target=SshTarget("cluster"))
    calls = []

    def request(target, operation, *args, **kwargs):
        calls.append((operation.method, args, kwargs))
        return {"remote_id": "opaque-job"}

    def resolve_path(*args, **kwargs):
        pytest.fail("Recovery must use the persisted target directory")

    monkeypatch.setattr(type(executor.target), "resolve_path", resolve_path)
    monkeypatch.setattr(type(executor.target), "call", request)
    result = recover_submission(
        _run(None, backend="kkrunner", submission_key="submission-1").execution,
        submitted_at="2026-10-13T08:00:00+02:00",
    )
    assert calls == [(
        "recover",
        ("submission-1", {}),
        {"submitted_at": "2026-10-13T08:00:00+02:00"},
    )]
    assert result == {"remote_id": "opaque-job"}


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
    executor = execution_configuration("kkrunner", target=SshTarget("cluster"))

    def request(self, operation, *args, **kwargs):
        assert operation.method == "status"
        assert args == (["opaque-job"],)
        assert kwargs == {}
        return [dict(facts)]

    monkeypatch.setattr(SshTarget, "call", request)
    (status,) = status_executions(_run("opaque-job", backend="kkrunner").execution)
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

    monkeypatch.setattr(type(record.execution.target), "call", unexpected)
    facts = status_record(record)
    assert facts["state"] == "finished"
    assert facts["return_code"] == 0
    assert facts["file_state"] == record.file_state.value


def test_slurm_explicit_and_historical_status_join_live_poll(monkeypatch):
    from kkrunner.client import slurm
    from kkrunner.support.client_loop import run_on_client_loop_sync
    from kkrunner.runs.observation import status_record

    monkeypatch.setattr(slurm, "_INITIAL_BATCH_DELAY", 0.1)
    executor = execution_configuration("slurm", target=SshTarget("cluster"))
    from tests.test_slurm import handle

    first = _run(handle("1"), backend="slurm")
    second = _run(handle("2"), backend="slurm")
    calls = []

    async def request(self, operation, identities):
        assert operation.method == "status"
        calls.append(set(identities))
        return [{"state": "finished", "return_code": 0} for _ in identities]

    monkeypatch.setattr(SshTarget, "call_async", request)

    async def exercise():
        polled, explicit, historical = await asyncio.gather(
            slurm.wait_slurm(executor.target, first.execution.backend_id),
            asyncio.to_thread(status_executions, second.execution, first.execution, second.execution),
            asyncio.to_thread(status_record, first),
        )
        assert polled["state"] == historical["state"] == "finished"
        assert [status.state for status in explicit] == [RunState.FINISHED] * 3
        assert explicit[0] is explicit[2]

    run_on_client_loop_sync(asyncio.wait_for, exercise(), 3)
    assert calls == [{first.execution.backend_id, second.execution.backend_id}]


@pytest.mark.parametrize("merged,changed", [
    (True, None), (False, None), (False, "before"), (False, "during_open"),
])
def test_historical_replay_pins_distinct_captured_streams_before_delivery(tmp_path, monkeypatch, merged, changed):
    from dataclasses import replace
    from kkrunner.files.manifest import FileEntry, OutputFiles
    from kkrunner.files.versions import FileVersion
    from kkrunner.runs.observation import follow_record

    out = tmp_path / "out"
    err = out if merged else tmp_path / "err"
    out.write_bytes(b"stdout")
    if not merged:
        err.write_bytes(b"stderr")
    stdout = FileEntry(out, version=FileVersion.capture(out), availability_state="available")
    stderr = stdout if merged else FileEntry(err, version=FileVersion.capture(err), availability_state="available")
    original = _run("native")
    record = replace(
        original, state=RunState.FINISHED, return_code=0,
        file_state=RunFileState.DONE, finished_at=original.updated_at,
        files=FileManifest(outputs=OutputFiles(stdout=stdout, stderr=stderr,
                                               captured_at=original.updated_at, materialized=True)),
    )
    if changed == "before":
        err.write_bytes(b"changed stderr")
    elif changed == "during_open":
        from kkrunner.runs import observation

        original_open = observation.open_regular_file

        def replace_before_open(path, **options):
            if path == str(err):
                replacement = err.with_suffix(".replacement")
                replacement.write_bytes(b"stderr")
                replacement.replace(err)
            return original_open(path, **options)

        monkeypatch.setattr(observation, "open_regular_file", replace_before_open)
    received = []
    monkeypatch.setattr(type(record.execution.target), "call",
                        lambda *args, **kwargs: pytest.fail("Historical replay must not contact the target"))

    if changed:
        with pytest.raises(ValueError, match="Captured output has changed"):
            follow_record(record, lambda data, kind: received.append((kind, data)), from_start=True)
        assert not received
    else:
        facts = follow_record(record, lambda data, kind: received.append((kind, data)), from_start=True)
        assert facts["state"] == "finished"
        assert received == ([("out", b"stdout")] if merged else
                            [("out", b"stdout"), ("err", b"stderr")])


@pytest.mark.parametrize("backend", ["psij", "slurm"])
def test_transport_failure_reports_unknown_for_every_requested_identity(monkeypatch, backend):
    from tests.test_slurm import handle

    ids = [handle("1"), handle("2")] if backend == "slurm" else ["one", "two"]
    calls = []

    def fail(self, operation, identities):
        assert operation.method == "status"
        calls.append(identities)
        raise OSError("transport unavailable")

    async def fail_async(self, operation, identities):
        return fail(self, operation, identities)

    monkeypatch.setattr(SshTarget, "call", fail)
    monkeypatch.setattr(SshTarget, "call_async", fail_async)
    first, second = (_run(identity, backend=backend).execution for identity in ids)
    replies = status_executions(first, second, first)
    assert len(replies) == 3
    assert all(reply.state == RunState.UNKNOWN and reply.return_code is None for reply in replies)
    assert all(reply.message == "Cannot query execution status: transport unavailable" for reply in replies)
    assert calls == [ids]


@pytest.mark.parametrize("from_start", [False, True])
def test_read_only_live_follow_uses_saved_execution_and_streams(monkeypatch, from_start):
    from dataclasses import replace
    from kkrunner.files.manifest import FileEntry
    from kkrunner.runs.observation import follow_record

    record = _run("native")
    stream = FileEntry(local_path="/local/case/out", remote_path="/work/case/out")
    record = replace(record, files=replace(
        record.files, outputs=replace(record.files.outputs, stdout=stream),
    ))
    received = []

    async def follow(target, operation, identity, on_output, **options):
        assert target is record.execution.target
        assert operation.method == "follow"
        assert identity == record.execution.backend_id
        assert options == {
            "subscription": None, "stdout_path": "/work/case/out", "stderr_path": None,
            "stdout_offset": 0 if from_start else None, "stderr_offset": None,
        }
        on_output(b"output", "out")
        return {"state": "finished", "return_code": 0}

    monkeypatch.setattr(SshTarget, "follow", follow)
    facts = follow_record(record, lambda data, kind: received.append((kind, data)), from_start=from_start)
    assert facts == {"state": "finished", "return_code": 0}
    assert received == [("out", b"output")]
    assert record.state == RunState.RUNNING

