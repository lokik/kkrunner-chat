"""Backend execution status and recovery remain separate from client file transfer."""

from kkrunner.backends.contracts import decode_reply
from kkrunner.files import FileMapping

from tests._helpers import named_outputs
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
        files=FileManifest(mapping=FileMapping("/local/case", "/work/case")),
        metadata={"test": {"task": "DOS"}},
        processing_required=True,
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


@pytest.mark.parametrize("merged,changed", [(True, False), (False, False), (False, True)])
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
        files=FileManifest(outputs=named_outputs(stdout=stdout, stderr=stderr,
                                               captured_at=original.updated_at, concrete=True)),
    )
    if changed:
        err.write_bytes(b"changed stderr")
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


@pytest.mark.parametrize("from_start", [False, True])
def test_read_only_live_follow_uses_saved_execution_and_streams(monkeypatch, from_start):
    from dataclasses import replace
    from kkrunner.files.manifest import FileEntry
    from kkrunner.runs.observation import follow_record

    record = _run("native")
    stream = FileEntry(local_path="/local/case/out", remote_path="/work/case/out")
    record = replace(record, files=replace(
        record.files, outputs=replace(record.files.outputs, entries=(stream,), stdout_index=0),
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
        return decode_reply({"state": "finished", "return_code": 0, "output_drained": True})

    monkeypatch.setattr(SshTarget, "follow", follow)
    facts = follow_record(record, lambda data, kind: received.append((kind, data)), from_start=from_start)
    assert facts == {"state": "finished", "return_code": 0, "failure_phase": None,
                     "error": None, "output_drained": True}
    assert received == [("out", b"output")]
    assert record.state == RunState.RUNNING
