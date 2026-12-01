from kkrunner.runs.records import RunRecord
from tests._helpers import named_outputs
from kkrunner.files import OutputFiles
from kkrunner import FilePlan
import argparse
import json
from types import SimpleNamespace

import pytest


def test_client_parser_uses_persisted_run_id_or_explicit_handle():
    from kkrunner_cli.client import parser
    root = argparse.ArgumentParser()
    parser(root)
    parsed = root.parse_args(["--store", "/tmp/runs", "status", "run-abc"])
    assert parsed.run_id == "run-abc"
    assert parsed.remote_id is None
    parsed = root.parse_args(["--host", "cluster", "follow", "--remote-id", "opaque", "--from-start"])
    assert parsed.remote_id == "opaque"
    assert parsed.from_start
    with pytest.raises(SystemExit):
        root.parse_args(["status", "run-abc", "--remote-id", "opaque"])


def test_client_status_from_persisted_record(monkeypatch, capsys):
    from kkrunner_cli import client
    from kkrunner import RunFileState, RunState
    record = SimpleNamespace(id="run-abc", state=RunState.FINISHED,
                             file_state=RunFileState.COLLECTING,
                             return_code=0, message=None, failure_phase=None,
                             file_failure_phase=None, file_message=None)
    monkeypatch.setattr(client, "_record", lambda args: record)
    client.main(["--store", "/runs", "status", "run-abc"])
    assert json.loads(capsys.readouterr().out) == {
        "state": "finished", "file_state": "collecting", "return_code": 0, "error": None,
        "failure_phase": None, "file_failure_phase": None, "file_error": None,
    }


def test_client_status_for_active_run_does_not_need_file_manifest(monkeypatch, capsys, tmp_path):
    from kkrunner import RunFileState, RunState
    from kkrunner.backends import SupervisedBackend
    from kkrunner.backends.config import BackendConfig
    from kkrunner.targets import LocalTarget
    from kkrunner.runs import ExecutionMetadata, WorkingDirectory
    from kkrunner_cli import client

    execution = ExecutionMetadata(
        LocalTarget(), WorkingDirectory(str(tmp_path)), "native-job",
        backend=BackendConfig("kkrunner"),
    )
    record = SimpleNamespace(
        id="run-abc", state=RunState.QUEUED, file_state=RunFileState.WAITING,
        return_code=None, message=None, failure_phase=None,
        file_failure_phase=None, file_message=None, execution=execution,
    )
    monkeypatch.setattr(client, "_record", lambda args: record)

    def status(identity):
        assert identity == "native-job"
        return {"state": "running", "return_code": None}

    monkeypatch.setattr(SupervisedBackend, "status", staticmethod(lambda identities: [status(i) for i in identities]))
    client.main(["--store", "/runs", "status", "run-abc"])
    assert json.loads(capsys.readouterr().out) == {
        "state": "running", "file_state": "waiting", "return_code": None,
        "error": None, "failure_phase": None, "file_failure_phase": None,
        "file_error": None,
    }


@pytest.mark.parametrize("finished", [False, True])
def test_client_cancel_uses_authoritative_history(tmp_path, monkeypatch, capsys, finished):
    from kkrunner import RunManager, RunState, RunStore, RunFileState
    from kkrunner.backends.contracts import UnsupportedCapability
    from kkrunner_cli import client
    from ._helpers import save_snapshot

    store = RunStore(tmp_path / "runs")
    record = store.save(RunRecord.new(store=store, directory=tmp_path))
    # Simulate another observer completing the run after the CLI reads it.
    if finished:
        current = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                                file_state=RunFileState.DONE)
    else:
        current = record
    monkeypatch.setattr(client, "_record", lambda args: record)
    args = ["--store", str(store.directory), "cancel", record.id]
    if finished:
        assert client.main(args)["state"] == "finished"
        assert json.loads(capsys.readouterr().out)["return_code"] == 0
    else:
        with pytest.raises(UnsupportedCapability, match="No independent cancellation"):
            client.main(args)
    assert store.get(record.id) == current


def test_client_direct_handle_is_not_a_run_id(monkeypatch, capsys):
    from kkrunner_cli import client
    monkeypatch.setattr(client, "_direct", lambda args: {
        "state": "running", "action": args.action, "id": args.remote_id,
    })
    client.main(["status", "--remote-id", "opaque"])
    assert json.loads(capsys.readouterr().out) == {
        "state": "running", "action": "status", "id": "opaque",
    }


def test_client_help_is_lightweight():
    import subprocess
    import sys
    code = """
import sys
from kkrunner_cli.client import main
try:
    main(["--help"])
except SystemExit as exc:
    assert exc.code == 0
else:
    raise AssertionError("help should exit")
assert not any(name == "kkrunner" or name.startswith("kkrunner.") for name in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("host", [None, "example"])
@pytest.mark.parametrize("action", ["status", "cancel", "follow"])
@pytest.mark.parametrize("from_start", [False, True])
@pytest.mark.parametrize("kind", ["psij", "direct", "ps"])
def test_client_handle_uses_standard_target_operations(monkeypatch, host, action, from_start, kind):
    import asyncio
    from kkrunner.support.client_loop import run_on_client_loop_sync
    from kkrunner_cli import client
    from kkrunner.backends import DirectBackend, PsijBackend
    from kkrunner.remote.handles import encode_handle
    import kkrunner.targets as targets
    from kkrunner.targets.contracts import Operation

    selected = []
    original = Operation.for_backend

    def select(backend, method):
        selected.append((backend, method))
        return original(backend, method)

    monkeypatch.setattr(Operation, "for_backend", staticmethod(select))
    seen = []
    if kind == "psij":
        handle = encode_handle("psij", {"executor_name": "slurm", "native_id": "42"})
        backend = PsijBackend
    else:
        handle = {"direct": "direct:linux:42:123:00000000-0000-0000-0000-000000000000",
                  "ps": "direct:ps:42:Sun_Nov_29_17-00-00_2026:42"}[kind]
        backend = DirectBackend

    async def current_loop():
        return asyncio.get_running_loop()

    shared_loop = run_on_client_loop_sync(current_loop)

    class FakeTarget(targets.Target):
        is_local = host is None

        def __init__(self, *args, **kwargs):
            seen.append(("target", args, kwargs))

        def call(self, operation, identity):
            with pytest.raises(RuntimeError, match="no running event loop"):
                asyncio.get_running_loop()
            assert operation.backend is backend
            seen.append((operation.method, identity))
            if operation.method == "status":
                return [{"state": "running"} for _ in identity]
            assert operation.method == "cancel"
            return {"state": "running"}

        async def follow(self, operation, identity, callback, **options):
            assert asyncio.get_running_loop() is shared_loop
            assert operation.backend is backend
            assert operation.method == "follow"
            assert callback is client._emit_output
            seen.append(("follow", identity, options))
            return {"state": "finished"}

    monkeypatch.setattr(targets, "SshTarget", FakeTarget)
    monkeypatch.setattr(targets, "LocalTarget", FakeTarget)
    args = SimpleNamespace(host=host, ssh_option=["-p", "2222"], remote_id=handle,
                           action=action, from_start=from_start, stdout_path="/work/out", stderr_path=None)
    result = client._direct(args)
    assert selected == [(backend, action)]
    expected_target = ("target", (host,), {"options": ["-p", "2222"]}) if host else ("target", (), {})
    assert seen[0] == expected_target
    if action == "follow":
        offset = 0 if from_start else None
        assert seen[1] == ("follow", handle, {
            "stdout_offset": offset, "stderr_offset": offset,
            "stdout_path": "/work/out", "stderr_path": None, "subscription": None,
        })
        assert result == {"state": "finished"}
    else:
        assert seen[1] == (action, [handle] if action == "status" else handle)
        assert result == ({"state": "running", "return_code": None, "failure_phase": None, "error": None}
                          if action == "status" else {"state": "running"})


def test_client_follows_a_stored_run_without_finalizing_it(tmp_path, monkeypatch, capsys):
    import sys

    from kkrunner import ExecutionSpec, Run, RunFileState, RunManager, RunStore, RunState
    from kkrunner.backends import SupervisedBackend
    from kkrunner_cli.client import main

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "mailbox"))
    store = RunStore(tmp_path / "runs")
    run = Run.create(
        ExecutionSpec(
            [sys.executable, "-c", "print('saved output')"],
            file_plan=FilePlan(directory=tmp_path, output_file="stdout"),
        ),
        backend=SupervisedBackend, tracked=RunManager(store),
    )
    run.submit()
    before = store.get(run.id)
    result = main(["--store", str(store.directory), "follow", run.id, "--from-start"])
    assert result["state"] == RunState.FINISHED
    assert capsys.readouterr().out == "saved output\n"
    assert store.get(run.id) == before
    assert before.file_state == RunFileState.WAITING
    assert run.wait().return_code == 0

    finished = store.get(run.id)
    assert finished.file_state.is_terminal
    assert main(["--store", str(store.directory), "follow", run.id, "--from-start"])["state"] == "finished"
    assert capsys.readouterr().out == "saved output\n"
    assert store.get(run.id) == finished

    (tmp_path / "stdout").write_text("another calculation\n")
    with pytest.raises(SystemExit) as exc:
        main(["--store", str(store.directory), "follow", run.id, "--from-start"])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Captured output has changed" in captured.err
    assert store.get(run.id) == finished


def test_follow_captured_output_does_not_depend_on_pending_postprocessing(tmp_path):
    from types import SimpleNamespace
    from kkrunner import RunState
    from kkrunner.runs.observation import follow_record

    stream = tmp_path / "stdout"
    stream.write_bytes(b"finished output")
    from kkrunner.files import FileEntry, FileManifest, FileVersion

    record = SimpleNamespace(
        state=RunState.FINISHED, is_active=True,
        files=FileManifest(
            outputs=OutputFiles((FileEntry(stream, version=FileVersion.capture(stream)),), stdout_index=0, captured_at="captured", materialized=True),
        ),
        file_state=SimpleNamespace(value="ready"), return_code=0,
        message=None, failure_phase=None, file_failure_phase=None, file_message=None,
    )
    seen = []
    facts = follow_record(record, lambda data, kind: seen.append((data, kind)), from_start=True)
    assert seen == [(b"finished output", "out")]
    assert facts["state"] == "finished"
    assert facts["file_state"] == "ready"


def test_invalid_explicit_handle_does_not_select_a_backend():
    from kkrunner.backends import backend_for_handle

    with pytest.raises(ValueError, match="Invalid remote execution id"):
        backend_for_handle("not-a-handle")


@pytest.mark.parametrize("reason", ["unsubmitted", "unavailable", "unsupported"])
def test_status_without_native_observation_uses_saved_facts(monkeypatch, tmp_path, reason):
    from kkrunner import RunFileState, RunState
    from kkrunner.backends.config import BackendConfig
    from kkrunner.runs import ExecutionMetadata, WorkingDirectory
    from kkrunner.runs.observation import status_record
    from kkrunner.targets import LocalTarget, target_from_dict
    from kkrunner.client import backend_execution

    execution = ExecutionMetadata(
        target_from_dict({"kind": "old-transport"}) if reason == "unavailable" else LocalTarget(),
        WorkingDirectory(str(tmp_path)),
        backend_id=None if reason == "unsubmitted" else "native",
        backend=BackendConfig("old-backend" if reason == "unsupported" else "direct"),
    )
    record = SimpleNamespace(
        state=RunState.QUEUED, file_state=RunFileState.WAITING,
        return_code=None, message=None, failure_phase=None,
        file_failure_phase=None, file_message=None, execution=execution,
    )
    monkeypatch.setattr(backend_execution, "query_native_status",
                        lambda *args: pytest.fail("Saved status must not query a native backend"))
    facts = status_record(record)
    assert facts["state"] == "queued"
    assert facts["file_state"] == "waiting"


@pytest.mark.parametrize("streams", ["none", "shared", "separate", "uncaptured", "stale", "stderr-only", "replace-during-replay", "replace-before-open", "same-content", "metadata-only", "metadata-only-stale"])
def test_historical_replay_only_uses_captured_named_streams(tmp_path, monkeypatch, streams):
    import os
    from kkrunner import RunState, RunFileState
    from kkrunner.runs.observation import follow_record
    from kkrunner.support import client_loop

    def unexpected(*args, **kwargs):
        pytest.fail("Captured replay must not enter the client loop")

    monkeypatch.setattr(client_loop, "run_on_client_loop_sync", unexpected)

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
    if streams in ("stale", "metadata-only-stale"):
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
    record = SimpleNamespace(
        state=RunState.FINISHED, is_active=False,
        files=FileManifest(
            outputs=named_outputs((other_entry,), captured_at="captured", stdout=None if streams in ("none", "stderr-only") else out_entry, stderr=None if streams == "none" else out_entry if streams == "shared" else err_entry, materialized=True),
        ),
        file_state=RunFileState.DONE, return_code=0,
        message=None, failure_phase=None, file_failure_phase=None, file_message=None,
    )
    seen = []

    def receive(data, kind):
        seen.append((data, kind))
        if streams == "replace-during-replay" and len(seen) == 1:
            with out.open("ab") as stream:
                stream.write(b"later output")
            replacement = tmp_path / "replacement"
            replacement.write_bytes(b"other execution")
            replacement.replace(err)

    stats, opens = [], []
    original_stat, original_open = os.stat, os.open

    def observe_stat(path, *args, **kwargs):
        if path in (out, err, str(out), str(err)):
            stats.append(os.fspath(path))
        return original_stat(path, *args, **kwargs)

    def observe_open(path, *args, **kwargs):
        if path in (out, err, str(out), str(err)):
            opens.append(os.fspath(path))
        return original_open(path, *args, **kwargs)

    def replay():
        with monkeypatch.context() as patch:
            patch.setattr(os, "stat", observe_stat)
            patch.setattr(os, "open", observe_open)
            return follow_record(record, receive, from_start=True)
    if streams in ("stale", "replace-before-open", "metadata-only-stale"):
        with pytest.raises(ValueError, match="Captured output has changed"):
            replay()
        assert seen == []
    else:
        assert replay()["state"] == "finished"
        assert seen == {
            "none": [],
            "stderr-only": [(b"stderr", "err")],
            "shared": [(b"stdout", "out")],
            "separate": [(b"stdout", "out"), (b"stderr", "err")],
            "same-content": [(b"stdout", "out"), (b"stderr", "err")],
            "metadata-only": [(b"stdout", "out"), (b"stderr", "err")],
            "replace-during-replay": [(b"stdout", "out"), (b"stderr", "err")],
            "uncaptured": [(b"stdout", "out")],
        }[streams]
    if streams in ("separate", "metadata-only", "metadata-only-stale"):
        assert stats == [str(out), str(err)]
        assert opens == ([str(out)] if streams == "metadata-only-stale" else [str(out), str(err)])
    elif streams == "same-content":
        assert stats == opens == [str(out), str(err), str(err)]


def test_direct_handle_selection_does_not_load_managed_handle_decoder():
    import subprocess
    import sys

    code = """
import sys
from kkrunner.backends import backend_for_handle
for handle in ("direct:linux:42:123:00000000-0000-0000-0000-000000000000", "direct:ps:42", "direct:session:opaque"):
    assert backend_for_handle(handle).name == "direct"
assert "kkrunner.remote.handles" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("unreachable", [False, True])
def test_record_status_needs_no_client_or_backend_instance(monkeypatch, tmp_path, unreachable):
    from kkrunner import RunState, RunFileState
    from kkrunner.backends import SupervisedBackend
    from kkrunner.backends.config import BackendConfig
    from kkrunner.targets import LocalTarget
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
    from kkrunner.runs.observation import status_record
    from kkrunner.support import client_loop

    execution = ExecutionMetadata(
        target=LocalTarget(), backend=BackendConfig("kkrunner"),
        directory=WorkingDirectory(tmp_path), backend_id="native-id",
    )
    record = SimpleNamespace(
        state=RunState.UNKNOWN, return_code=None, message="previous observation failed", failure_phase=None,
        file_state=RunFileState.WAITING, file_failure_phase=None, file_message=None,
        execution=execution,
    )
    calls = []

    def status(identities):
        calls.extend(identities)
        if unreachable:
            raise OSError("host unreachable")
        return [{"state": "finished", "return_code": 0} for _ in identities]

    def unexpected(*args, **kwargs):
        pytest.fail("Native status needs no client or backend instance")

    monkeypatch.setattr(SupervisedBackend, "__new__", unexpected)
    monkeypatch.setattr(SupervisedBackend, "status", staticmethod(status))
    monkeypatch.setattr(client_loop, "_client_loop", unexpected)
    facts = status_record(record)
    assert calls == ["native-id"]
    assert facts["state"] == ("unknown" if unreachable else "finished")
    assert facts["file_state"] == "waiting"
    assert facts["return_code"] == (None if unreachable else 0)
    assert facts["error"] == ("Cannot query execution status: host unreachable" if unreachable else None)
    assert facts["failure_phase"] is None
    assert facts["file_failure_phase"] is None
    assert facts["file_error"] is None
    assert record.state == RunState.UNKNOWN
    assert record.message == "previous observation failed"


def test_explicit_handle_status_reports_transport_failure_as_unknown(monkeypatch, capsys):
    from kkrunner.backends import DirectBackend
    from kkrunner.support import client_loop
    from kkrunner_cli.client import main

    def status(identities):
        assert identities == ["direct:linux:42:123:00000000-0000-0000-0000-000000000000"]
        raise OSError("disconnected")

    monkeypatch.setattr(DirectBackend, "status", staticmethod(status))
    monkeypatch.setattr(client_loop, "_client_loop",
                        lambda: pytest.fail("Local status must not enter the client loop"))
    result = main(["status", "--remote-id", "direct:linux:42:123:00000000-0000-0000-0000-000000000000"])
    assert result["state"] == "unknown"
    assert result["error"] == "Cannot query execution status: disconnected"
    assert json.loads(capsys.readouterr().out) == result


def test_cli_persisted_follow_uses_shared_loop(monkeypatch):
    import asyncio
    from kkrunner import RunState
    from kkrunner.client import backend_execution
    from kkrunner.support.client_loop import run_on_client_loop_sync
    from kkrunner_cli import client

    async def current_loop():
        return asyncio.get_running_loop()

    shared = run_on_client_loop_sync(current_loop)
    backend, target = object(), SimpleNamespace(is_local=True)
    record = SimpleNamespace(
        state=RunState.RUNNING,
        execution=SimpleNamespace(backend=SimpleNamespace(implementation=backend),
                                  target=target, backend_id="native-id", available=True),
        files=SimpleNamespace(outputs=SimpleNamespace(stream_paths=lambda **kwargs: ("out", None))),
    )
    monkeypatch.setattr(client, "_record", lambda args: record)

    async def observe(execution, callback, **kwargs):
        assert execution is record.execution
        assert callback is client._emit_output
        assert asyncio.get_running_loop() is shared
        assert kwargs == {"stdout_path": "out", "stderr_path": None,
                          "stdout_offset": 0, "stderr_offset": None, "subscription": None}
        return {"state": "finished"}

    monkeypatch.setattr(backend_execution, "follow_native", observe)
    assert client._persisted(SimpleNamespace(host=None, action="follow", stdout_path=None,
                                               stderr_path=None, from_start=True)) == {"state": "finished"}


def test_explicit_slurm_status_reuses_shared_polling(monkeypatch, capsys):
    from kkrunner.client import slurm
    from kkrunner.remote.handles import encode_handle
    from kkrunner_cli.client import main

    identity = encode_handle("slurm", {"native_id": "123",
                              "cluster": None, "name": "kkrunner:" + "a" * 32})
    seen = []

    from kkrunner.execution import ExecutionStatus, RunState

    async def status(target, identities):
        seen.extend(identities)
        return [ExecutionStatus(RunState.RUNNING)]

    monkeypatch.setattr(slurm, "status_slurm", status)
    expected = {"state": "running", "return_code": None, "failure_phase": None, "error": None}
    assert main(["status", "--remote-id", identity]) == expected
    assert seen == [identity]
    assert json.loads(capsys.readouterr().out) == expected


@pytest.mark.parametrize("terminal", [False, True])
def test_saved_status_does_not_enter_client_loop(monkeypatch, capsys, terminal):
    from kkrunner import RunState, RunFileState
    from kkrunner.support import client_loop
    from kkrunner_cli import client

    def unexpected(*args, **kwargs):
        pytest.fail("Reading saved status must not enter the client loop")

    monkeypatch.setattr(client_loop, "run_on_client_loop_sync", unexpected)
    record = SimpleNamespace(
        state=RunState.FINISHED if terminal else RunState.NEW,
        return_code=0 if terminal else None, message=None, failure_phase=None,
        file_state=RunFileState.DONE if terminal else RunFileState.WAITING,
        file_failure_phase=None, file_message=None,
        execution=SimpleNamespace(backend_id=None),
    )
    monkeypatch.setattr(client, "_record", lambda args: record)
    facts = client.main(["--store", "/runs", "status", "record"])
    assert facts["state"] == record.state.value
    assert json.loads(capsys.readouterr().out) == facts


def test_historical_replay_freezes_multichunk_range_before_callback(tmp_path, monkeypatch):
    from kkrunner import RunFileState, RunState
    from kkrunner.files import FileEntry, FileManifest, FileVersion
    from kkrunner.support import client_loop
    from kkrunner_cli import client

    def unexpected(*args, **kwargs):
        pytest.fail("Captured replay must not enter the client loop")

    monkeypatch.setattr(client_loop, "run_on_client_loop_sync", unexpected)
    out = tmp_path / "out"
    data = b"x" * (65536 + 10)
    out.write_bytes(data)
    record = SimpleNamespace(
        state=RunState.FINISHED, is_active=False,
        files=FileManifest(outputs=OutputFiles((FileEntry(out, version=FileVersion.capture(out)),), stdout_index=0, captured_at="captured", materialized=True)),
        file_state=RunFileState.DONE, return_code=0, message=None, failure_phase=None,
        file_failure_phase=None, file_message=None,
    )
    monkeypatch.setattr(client, "_record", lambda args: record)
    seen = []

    def receive(chunk, kind):
        assert kind == "out"
        seen.append(chunk)
        if len(seen) == 1:
            with out.open("ab") as stream:
                stream.write(b"later output")

    monkeypatch.setattr(client, "_emit_output", receive)
    assert client.main(["--store", "/runs", "follow", "record"])["state"] == "finished"
    assert seen == []
    assert client.main(["--store", "/runs", "follow", "record", "--from-start"])["state"] == "finished"
    assert len(seen) == 2
    assert b"".join(seen) == data
