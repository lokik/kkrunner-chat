from kkrunner.runs.records import RunRecord
import argparse
import json
from types import SimpleNamespace

import pytest


def test_client_parser_rejects_ambiguous_or_invalid_identity(capsys):
    from kkrunner_cli.client import main, parser
    root = argparse.ArgumentParser()
    parser(root)
    with pytest.raises(SystemExit):
        root.parse_args(["status", "run-abc", "--remote-id", "opaque"])
    with pytest.raises(SystemExit) as exc:
        main(["status", "--remote-id", "not-a-handle"])
    assert exc.value.code == 2
    assert "Invalid remote execution id" in capsys.readouterr().err


@pytest.mark.parametrize("failed", [False, True])
def test_client_status_for_active_run_does_not_need_file_manifest(monkeypatch, capsys, tmp_path, failed):
    from kkrunner import RunFileState, RunState
    from kkrunner.backends import SupervisedBackend
    from kkrunner.backends.config import BackendConfig
    from kkrunner.targets import LocalTarget
    from kkrunner.runs import ExecutionMetadata, WorkingDirectory, FailurePhase
    from kkrunner_cli import client

    execution = ExecutionMetadata(LocalTarget(), WorkingDirectory(str(tmp_path)), "native-job",
                                  backend=BackendConfig("kkrunner"))
    record = SimpleNamespace(id="run-abc", state=RunState.QUEUED, native_query="status",
        file_state=RunFileState.FAILED if failed else RunFileState.WAITING,
        return_code=None, message=None, failure_phase=None,
        file_failure_phase=FailurePhase.DOWNLOAD if failed else None,
        file_message="download failed" if failed else None, execution=execution)
    monkeypatch.setattr(client, "_record", lambda args: record)
    observed = {"state": "failed", "return_code": 7, "error": "execution failed",
                "failure_phase": "execution", "file_error": "uncommitted failure"} if failed else {"state": "running"}
    monkeypatch.setattr(SupervisedBackend, "status", staticmethod(lambda identities: [observed]))
    result = client.main(["--store", "/runs", "status", "run-abc"])
    assert result["state"] == observed["state"]
    assert result["file_state"] == record.file_state.value
    if failed:
        assert (result["return_code"], result["error"], result["failure_phase"]) == (7, "execution failed", "execution")
        assert (result["file_error"], result["file_failure_phase"]) == ("download failed", "download")
    assert json.loads(capsys.readouterr().out) == result


@pytest.mark.parametrize("from_start, error", [(False, None), (True, None), (True, "receiver failed"), (False, "lost")])
def test_explicit_ssh_follow_delivers_named_output(monkeypatch, capsys, from_start, error):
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
            if error == "lost":
                from kkrunner.backends.contracts import ObservationUnavailable
                failure = ObservationUnavailable("disconnected")
                failure.output_error = "receiver failed"
                raise failure
            return ExecutionStatus(RunState.FINISHED, 0), {"output_error": error} if error else {"output_drained": True}

    monkeypatch.setattr(targets, "SshTarget", FakeTarget)
    args = ["--host", "example", "--ssh-option=-p", "--ssh-option=2222", "follow",
            "--remote-id", handle, "--stdout-path", "/work/out"]
    if from_start:
        args.append("--from-start")
    if error == "lost":
        with pytest.raises(SystemExit) as caught:
            main(args)
        assert caught.value.code == 1
        assert "disconnected; output delivery failed: receiver failed" in capsys.readouterr().err
        return
    result = main(args)
    assert (result["state"], result["return_code"]) == ("finished", 0)
    captured = capsys.readouterr()
    assert captured.out == "output\n" and captured.err == (f"Output delivery failed: {error}\n" if error else "")


@pytest.mark.parametrize("supported", [True, False])
def test_explicit_handle_cancel_uses_native_result(monkeypatch, capsys, supported):
    from kkrunner.backends.contracts import UnsupportedCapability
    from kkrunner.backends import DirectBackend
    from kkrunner_cli.client import main

    handle = "direct:linux:42:123:00000000-0000-0000-0000-000000000000"

    def cancel(identity):
        assert identity == handle
        if not supported:
            raise NotImplementedError("native cancellation unavailable")
        return {"state": "cancelled", "return_code": -15}

    monkeypatch.setattr(DirectBackend, "cancel", staticmethod(cancel))
    if not supported:
        with pytest.raises(UnsupportedCapability, match="native cancellation unavailable"):
            main(["cancel", "--remote-id", handle])
        return
    result = main(["cancel", "--remote-id", handle])
    assert result["state"] == "cancelled" and result["return_code"] == -15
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


@pytest.mark.parametrize("confirmation, deleted", [(None, False), ("no", False), ("yes", True), ("auto", True), ("noninteractive", False)])
def test_store_archive(tmp_path, monkeypatch, confirmation, deleted):
    from zipfile import ZipFile
    from kkrunner_cli.client import main
    import sys

    source = tmp_path / "runs"
    source.mkdir()
    (source / ".active-layout").write_text("old")
    (source / "active").mkdir()
    (source / "active" / "old.json").write_text("unreadable")
    destination = tmp_path / "backup.zip"
    args = ["--store", str(source), "store", "archive", str(destination)]
    if confirmation is not None:
        args.append("--delete")
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: confirmation != "noninteractive"))
        monkeypatch.setattr("builtins.input", lambda: confirmation)
    if confirmation == "auto":
        args.append("--yes")
    if confirmation == "noninteractive":
        with pytest.raises(SystemExit):
            main(args)
    else:
        assert main(args)["deleted"] is deleted
    assert source.exists() is not deleted
    with ZipFile(destination) as archive:
        assert archive.read(".active-layout") == b"old"
        assert archive.read("active/old.json") == b"unreadable"


def test_store_archive_failure_preserves_source_and_existing_zip(tmp_path, monkeypatch):
    from kkrunner_cli import store
    from kkrunner_cli.client import main

    source = tmp_path / "runs"
    source.mkdir()
    (source / "record").write_text("data")
    (source / ".active-layout").touch()
    with pytest.raises(SystemExit) as exc:
        main(["--store", str(source), "store", "check"])
    assert exc.value.code == 1
    existing = tmp_path / "existing.zip"
    existing.write_bytes(b"existing")
    args = ["--store", str(source), "store", "archive"]
    with pytest.raises(SystemExit):
        main(args + [str(tmp_path / "unused.zip"), "--yes"])
    assert not (tmp_path / "unused.zip").exists()
    for destination in (existing, source / "inside.zip"):
        with pytest.raises(SystemExit):
            main(args + [str(destination), "--delete", "--yes"])
        assert (source / "record").exists()
    assert existing.read_bytes() == b"existing"
    destination = tmp_path / "failed.zip"
    def fail(*args):
        raise OSError("write failed")
    monkeypatch.setattr(store, "_write_tree", fail)
    with pytest.raises(SystemExit):
        main(args + [str(destination), "--delete", "--yes"])
    assert (source / "record").exists() and not destination.exists()


def test_store_check_and_forget(tmp_path, monkeypatch, capsys):
    from kkrunner import RunStore, RunManager
    from kkrunner_cli.client import main

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    store = RunStore()
    manager = RunManager(store)
    record = manager.reserve(RunRecord.new(store=store, directory=tmp_path))
    broken = store.directory / "active" / "broken.json"
    broken.write_text("invalid json")
    with pytest.raises(SystemExit) as exc:
        main(["store", "check"])
    assert exc.value.code == 1
    assert "broken.json" in capsys.readouterr().out
    main(["store", "forget", broken.name, "--force"])
    assert not broken.exists()
    assert main(["store", "check"])["active"] == [{"id": record.id, "state": record.state.value}]
    with pytest.raises(SystemExit):
        main(["store", "forget", record.id])
    main(["store", "forget", record.id, "--force"])
    assert main(["store", "check"])["active"] == []
