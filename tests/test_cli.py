from kkrunner.runs.records import RunRecord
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
    assert client.main(["--store", "/runs", "status", "run-abc"])["state"] == "running"
    assert json.loads(capsys.readouterr().out) == {
        "state": "running", "file_state": "waiting", "return_code": None,
        "error": None, "failure_phase": None, "file_failure_phase": None,
        "file_error": None,
    }
    record.state, record.return_code, record.file_state = RunState.FINISHED, 0, RunFileState.COLLECTING
    monkeypatch.setattr(SupervisedBackend, "status", staticmethod(
        lambda *_: pytest.fail("A saved result needs no observation")))
    client.main(["--store", "/runs", "status", "run-abc"])
    assert json.loads(capsys.readouterr().out) == {
        "state": "finished", "file_state": "collecting", "return_code": 0, "error": None,
        "failure_phase": None, "file_failure_phase": None, "file_error": None,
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


@pytest.mark.parametrize("from_start", [False, True])
def test_explicit_ssh_follow_delivers_named_output(monkeypatch, capsys, from_start):
    from kkrunner import RunState
    from kkrunner.execution import ExecutionStatus
    from kkrunner_cli.client import main
    import kkrunner.targets as targets

    handle = "direct:linux:42:123:00000000-0000-0000-0000-000000000000"
    offset = 0 if from_start else None

    class FakeTarget(targets.Target):
        def __init__(self, host, *, options):
            assert host == "example" and options == ["-p", "2222"]

        async def follow(self, operation, identity, receive, **options):
            assert operation.backend.name == "direct" and operation.method == "follow"
            assert identity == handle
            assert options == {
                "stdout_path": "/work/out", "stderr_path": None,
                "stdout_offset": offset, "stderr_offset": None, "subscription": None,
            }
            receive(b"output\n", "out", offset=offset if offset is not None else 10)
            return ExecutionStatus(RunState.FINISHED, return_code=0), {"output_drained": True}

    monkeypatch.setattr(targets, "SshTarget", FakeTarget)
    args = ["--host", "example", "--ssh-option=-p", "--ssh-option=2222", "follow",
            "--remote-id", handle, "--stdout-path", "/work/out"]
    if from_start:
        args.append("--from-start")
    result = main(args)
    assert result["state"] == "finished" and result["output_drained"]
    assert capsys.readouterr().out == "output\n"


def test_explicit_handle_cancel_uses_native_result(monkeypatch, capsys):
    from kkrunner.backends import DirectBackend
    from kkrunner_cli.client import main

    handle = "direct:linux:42:123:00000000-0000-0000-0000-000000000000"

    def cancel(identity):
        assert identity == handle
        return {"state": "cancelled", "return_code": -15}

    monkeypatch.setattr(DirectBackend, "cancel", staticmethod(cancel))
    result = main(["cancel", "--remote-id", handle])
    assert result["state"] == "cancelled" and result["return_code"] == -15
    assert json.loads(capsys.readouterr().out) == result


def test_client_follows_a_stored_run_without_finalizing_it(tmp_path, monkeypatch, capsys):
    import sys

    from kkrunner import ExecutionSpec, Run, RunFileState, RunManager, RunStore, RunState
    from kkrunner.backends import SupervisedBackend
    from kkrunner_cli.client import main

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "mailbox"))
    store = RunStore(tmp_path / "runs")
    run = Run.create(
        ExecutionSpec.from_declarations(
            [sys.executable, "-c", "print('saved output')"],directory=tmp_path, output_file="stdout"),
        backend=SupervisedBackend, tracked=RunManager(store),
    )
    run.submit()
    before = store.get(run.id)
    result = main(["--store", str(store.directory), "follow", run.id, "--from-start"])
    assert result["state"] == RunState.FINISHED
    assert capsys.readouterr().out == "saved output\n"
    assert store.get(run.id) == before
    assert before.file_state == RunFileState.WAITING

    # The same read-only observation also works without the RunStore, including
    # replay after the first observer has received the terminal outcome.
    result = main(["follow", "--remote-id", before.execution.backend_id,
                   "--stdout-path", str(tmp_path / "stdout"), "--from-start"])
    assert result["state"] == "finished"
    assert capsys.readouterr().out == "saved output\n"
    assert store.get(run.id) == before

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


def test_invalid_explicit_handle_does_not_select_a_backend():
    from kkrunner.backends import backend_for_handle

    with pytest.raises(ValueError, match="Invalid remote execution id"):
        backend_for_handle("not-a-handle")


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


