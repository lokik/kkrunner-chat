from tests._helpers import named_outputs
from tests._helpers import execution_configuration, configured_run
from kkrunner.client.backend_execution import status_executions

from kkrunner.backends.contracts import decode_reply
from tests._helpers import native_run
from dataclasses import replace
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from kkrunner import RunFileState
from kkrunner.backends import SupervisedBackend
from kkrunner.targets import SshTarget
from kkrunner.files import FileMapping, FileManifest
from kkrunner.runs.base import ExecutionSpec, RunState
from kkrunner.runs.records import RunRecord


@pytest.fixture(autouse=True)
def loopback_ssh(monkeypatch):
    # Use a persistable SSH transport while exercising its wire commands locally.
    def command(self, argv, cwd=None):
        assert cwd is None
        return tuple(argv)

    monkeypatch.setattr(SshTarget, "_command", command)


def _executor(*, backend=SupervisedBackend):
    return execution_configuration(backend, target=SshTarget("loopback", python_command=(sys.executable,)))


def _launch(local_root, remote_root):
    return FileMapping(local_root=local_root, remote_root=remote_root)


def _record(runner):
    return replace(runner.record, processing_required=True)


def _processed(status, client, *, record, output_listener=None):

    def process(outcome):
        return SimpleNamespace(
            return_code=outcome.return_code,
            output=b"" if outcome.output_file is None else Path(outcome.output_file).read_bytes(),
            error=b"" if outcome.error_file is None else Path(outcome.error_file).read_bytes(),
        )


    return native_run(client=client, record=record, process_result=process,
                      initial_status=status, output_listener=output_listener)


def _wait_for_state(runner, expected, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if runner.state == expected:
            return
        time.sleep(0.01)
    pytest.fail(f"remote run did not reach {expected.value}; current state={runner.state.value}")


def test_remote_attachment_replays_named_streams_from_start(tmp_path, monkeypatch):
    from kkrunner import RunStore
    from kkrunner.files import FileEntry
    from kkrunner.runs.manager import RunManager
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    path = local / "stdout"
    path.write_bytes(b"partial")
    endpoint = _executor()
    files = FileManifest(
        mapping=FileMapping(local, remote),
        outputs=named_outputs(
            stdout=FileEntry(local_path=path, remote_path=remote / "stdout"),
            stderr=FileEntry(remote_path=remote / "stderr"),
        ),
    )
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = RunRecord.new(directory=local, remote_directory=str(remote),
                           target=endpoint.target, backend=endpoint.backend,
                           files=files, detached=True, store=manager.store)
    record = manager.store.save(replace(record, file_state=RunFileState.WAITING))
    record = record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="opaque-handle")
    output, follows = [], []

    def unexpected(*args, **kwargs):
        pytest.fail("Attachment must not submit, query or transfer files")

    async def follow(target, operation, identity, receive, **options):
        assert operation.method == "follow"
        assert identity == "opaque-handle"
        for role in ("stdout", "stderr"):
            assert options[role + "_path"] == str(remote / role)
            assert options[role + "_offset"] == 0
        follows.append(identity)
        receive(b"complete output\n", "out")
        receive(b"complete error\n", "err")
        return decode_reply({"state": "unknown", "error": "observer disconnected"})

    monkeypatch.setattr(SshTarget, "call", unexpected)
    monkeypatch.setattr(SshTarget, "call_stream", unexpected)
    monkeypatch.setattr(SshTarget, "follow", follow)
    attached = manager.attach(record, output_listener=lambda text, kind: output.append((text, kind)))
    assert attached.record == record
    assert not follows and not output
    assert attached.wait().state == RunState.UNKNOWN
    assert follows == ["opaque-handle"]
    assert output == [("complete output\n", "out"), ("complete error\n", "err")]
    assert attached.record.files == record.files
    assert manager.store.get(record.id) == attached.record
    assert path.read_bytes() == b"partial"
    assert not (local / "stderr").exists()


@pytest.mark.parametrize("attach_after_exit", [False, True])
def test_remote_attach_replays_output_and_restores_stage_out(tmp_path, monkeypatch, attach_after_exit):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    local_root, remote_root = tmp_path / "local", tmp_path / "remote"
    workdir = local_root / "calculation"
    workdir.mkdir(parents=True)
    input_file = (workdir / "run.inp").open("w+b")
    input_file.write(b"input")
    input_file.seek(0)
    output_file, error_file = workdir / "run.out", workdir / "run.err"
    output_file.write_bytes(b"old local output")
    generated, cache = workdir / "generated.dat", workdir / "cache.dat"
    cache.write_text("before")
    release = remote_root / "calculation" / "release"
    original_ready, attached_ready = Event(), Event()
    command = (
        "import pathlib,time\n"
        "print('ready', flush=True)\n"
        "while not pathlib.Path('release').exists(): time.sleep(.01)\n"
        "pathlib.Path('generated.dat').write_text('generated')\n"
        "pathlib.Path('cache.dat').write_text('after')\n"
        "print('done')\n"
    )
    spec = ExecutionSpec.from_declarations((sys.executable, "-c", command),
        input_file=input_file, output_file=output_file, error_file=error_file, directory=str(workdir),
        stdin=input_file, input_files=(input_file,), output_files=(output_file, generated),
        cache_files=(cache,), mapping=_launch(local_root, remote_root),
    )
    original = configured_run(_executor(), spec, tracked=False, detached=True,
                              process_result=lambda outcome: outcome,
                              output_listener=lambda text, kind: original_ready.set() if "ready" in text else None)
    seen = []
    def receive(text, kind):
        seen.append((text, kind))
        if "ready" in text:
            attached_ready.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            if attach_after_exit:
                original.submit()
                run = _record(original)
                release.touch()
                deadline = time.monotonic() + 10
                while True:
                    status, = status_executions(run.execution)
                    if status.state.is_terminal and not status.output_pending:
                        break
                    if time.monotonic() >= deadline:
                        pytest.fail(f"Remote execution did not publish completion: {status}")
                    time.sleep(.01)
                assert status.state == RunState.FINISHED and status.return_code == 0
            else:
                original_result = pool.submit(original.run)
                assert original_ready.wait(5)
                _wait_for_state(original, RunState.RUNNING)
                run = _record(original)
                status, = status_executions(run.execution)

            assert run.execution.backend_id is not None
            attached = _processed(status, _executor(), record=run, output_listener=receive)
            if attach_after_exit:
                monkeypatch.setattr("kkrunner.client.backend_execution.follow_native",
                                    lambda *a, **k: pytest.fail("Confirmed exit must not re-enter native observation"))
            attached_result = pool.submit(attached.wait)
            if not attach_after_exit:
                assert attached_ready.wait(5)
                assert output_file.read_bytes() == b"old local output"
                assert not error_file.exists()
                assert (release.parent / "run.out").read_bytes() == b"ready\n"
                original.stop_observation()
                original_result.result(timeout=5)
                assert original.state == RunState.UNKNOWN
                assert output_file.read_bytes() == b"old local output"
                assert not error_file.exists()
        finally:
            release.parent.mkdir(parents=True, exist_ok=True)
            release.touch()
        result = attached_result.result(timeout=10)

    assert attached.backend_id == run.execution.backend_id
    assert attached.state == RunState.FINISHED and result.return_code == 0
    assert "".join(text for text, kind in seen if kind == "out") == "ready\ndone\n"
    assert result.output == output_file.read_bytes() == b"ready\ndone\n"
    assert result.error == error_file.read_bytes() == b""
    assert generated.read_text() == "generated"
    assert cache.read_text() == "after"
    status, = status_executions(run.execution)
    assert status.state == RunState.UNKNOWN
    assert attached.record.state == RunState.FINISHED
    assert attached.record.return_code == 0
