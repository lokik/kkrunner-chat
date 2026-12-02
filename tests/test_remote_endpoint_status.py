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
            asyncio.to_thread(lambda: dict(status_executions(second.execution, first.execution, second.execution))),
            asyncio.to_thread(status_record, first),
        )
        assert polled["state"] == historical["state"] == "finished"
        assert [status.state for status in explicit.values()] == [RunState.FINISHED] * 3
        assert explicit[0] is explicit[2]

    run_on_client_loop_sync(asyncio.wait_for, exercise(), 3)
    assert calls == [{first.execution.backend_id, second.execution.backend_id}]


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


@pytest.mark.parametrize("reason", ["terminal", "unsubmitted", "unavailable", "unsupported"])
def test_status_without_native_observation_uses_saved_facts(monkeypatch, reason):
    from dataclasses import replace
    from kkrunner.runs.observation import status_record
    from kkrunner.targets import target_from_dict

    record = _run(None if reason == "unsubmitted" else "native",
                  backend="old-backend" if reason == "unsupported" else "psij")
    if reason == "terminal":
        record = replace(record, state=RunState.FINISHED, return_code=0)
    if reason == "unavailable":
        record = replace(record, execution=replace(record.execution, target=target_from_dict({"kind": "old-transport"})))
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions",
                        lambda *_: pytest.fail("Saved status must not query a native backend"))
    facts = status_record(record)
    assert facts["state"] == record.state.value
    assert facts["return_code"] == record.return_code
    assert facts["file_state"] == record.file_state.value


@pytest.mark.parametrize("streams", ["none", "shared", "uncaptured", "stderr-only", "replace-during-replay", "replace-before-open", "same-content", "metadata-only", "metadata-only-stale"])
def test_historical_replay_only_uses_captured_named_streams(tmp_path, monkeypatch, streams):
    from dataclasses import replace
    from kkrunner.runs.observation import follow_record
    from kkrunner.support import client_loop

    def unexpected(*args, **kwargs):
        pytest.fail("Captured replay must not enter the client loop")

    monkeypatch.setattr(client_loop, "run_on_client_loop_sync", unexpected)
    monkeypatch.setattr(SshTarget, "call", unexpected)
    monkeypatch.setattr(SshTarget, "call_stream", unexpected)

    out, err, other = (tmp_path / name for name in ("out", "err", "result"))
    out.write_bytes(b"stdout")
    err.write_bytes(b"stderr")
    other.write_bytes(b"not a stream")
    from kkrunner.files import FileEntry, FileManifest, FileVersion

    other_entry = FileEntry(other, version=FileVersion.capture(other))
    out_entry = FileEntry(out, version=FileVersion.capture(out))
    err_entry = FileEntry(err, version=None if streams == "uncaptured" else FileVersion.capture(
        err, digest=not streams.startswith("metadata-only"),
    ))
    other.write_bytes(b"overwritten non-stream result")
    if streams == "metadata-only-stale":
        err.write_bytes(b"overwritten stderr")
    if streams == "same-content":
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"stderr")
        replacement.replace(err)
    if streams == "replace-before-open":
        from kkrunner.runs import observation

        original = observation.open_regular_file

        def open_replaced(path, **kwargs):
            if path == str(err):
                replacement = tmp_path / "replacement"
                replacement.write_bytes(b"newerr")
                replacement.replace(err)
            return original(path, **kwargs)

        monkeypatch.setattr(observation, "open_regular_file", open_replaced)
    original = _run("native")
    record = replace(original, state=RunState.FINISHED, return_code=0,
        file_state=RunFileState.READY if streams == "shared" else RunFileState.DONE,
        files=FileManifest(outputs=named_outputs(
            (other_entry,), captured_at="captured", concrete=True,
            stdout=None if streams in ("none", "stderr-only") else out_entry,
            stderr=None if streams == "none" else out_entry if streams == "shared" else err_entry,
        )))
    seen = []

    def receive(data, kind):
        seen.append((data, kind))
        if streams == "replace-during-replay" and len(seen) == 1:
            with out.open("ab") as stream:
                stream.write(b"later output")
            replacement = tmp_path / "replacement"
            replacement.write_bytes(b"other execution")
            replacement.replace(err)

    def replay():
        return follow_record(record, receive, from_start=True)
    if streams in ("replace-before-open", "metadata-only-stale"):
        with pytest.raises(ValueError, match="Captured output has changed"):
            replay()
        assert seen == []
    else:
        facts = replay()
        assert facts["state"] == "finished"
        assert facts["file_state"] == record.file_state.value
        assert seen == {
            "none": [],
            "stderr-only": [(b"stderr", "err")],
            "shared": [(b"stdout", "out")],
            "same-content": [(b"stdout", "out"), (b"stderr", "err")],
            "metadata-only": [(b"stdout", "out"), (b"stderr", "err")],
            "replace-during-replay": [(b"stdout", "out"), (b"stderr", "err")],
            "uncaptured": [(b"stdout", "out")],
        }[streams]
