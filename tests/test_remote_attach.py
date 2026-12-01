from tests._helpers import named_outputs
from tests._helpers import execution_configuration, configured_run
from kkrunner.client.backend_execution import status_executions

from kkrunner import FilePlan
from kkrunner.files import OutputFiles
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
from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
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


def test_remote_executor_attach_reconnects_running_run_and_restores_stage_out(tmp_path):
    local_root = tmp_path / "local"
    remote_root = tmp_path / "remote"
    workdir = local_root / "calculation"
    workdir.mkdir(parents=True)
    input_file = (workdir / "run.inp").open("w+b")
    input_file.write(b"input")
    input_file.seek(0)
    output_file = workdir / "run.out"
    from threading import Event
    original_ready, attached_ready = Event(), Event()
    generated = workdir / "generated.dat"
    cache = workdir / "cache.dat"
    cache.write_text("before")
    first_executor = _executor()
    spec = ExecutionSpec(
        argv=(
            sys.executable,
            "-c",
            "import pathlib,time\nrelease=pathlib.Path('release')\nprint('ready', flush=True)\nwhile not release.exists():\n    time.sleep(0.01)\npathlib.Path('generated.dat').write_text('generated')\npathlib.Path('cache.dat').write_text('after')\nprint('done')\n",
        ),
        file_plan=FilePlan(
        input_file=input_file,
        output_file=output_file,
        directory=str(workdir),
        stdin=input_file,
        input_files=(input_file,),
        output_files=(output_file, generated),
        cache_files=(cache,),
        mapping=_launch(local_root, remote_root),
    ),
    )
    original = configured_run(first_executor, 
        spec, tracked=False, detached=True, process_result=lambda outcome: outcome,
        output_listener=lambda text, kind: original_ready.set() if "ready" in text else None,
    )
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as pool:
        original_result = pool.submit(original.run)
        try:
            assert original_ready.wait(5)
            _wait_for_state(original, RunState.RUNNING)
            run = _record(original)
            assert run.execution.backend_id is not None
            executor = _executor()
            status, = status_executions(run.execution)
            attached = _processed(status, executor, record=run,
                                  output_listener=lambda text, kind: attached_ready.set() if "ready" in text else None)
            attached_result = pool.submit(attached.wait)
            assert attached_ready.wait(5)
            assert not output_file.exists()
            original.stop_observation()
            original_result.result(timeout=5)
            assert original.state == RunState.UNKNOWN
            assert not output_file.exists()
        finally:
            (remote_root / "calculation" / "release").write_text("go")
        assert attached.backend_id == run.execution.backend_id
        result = attached_result.result(timeout=10)
    assert attached.state == RunState.FINISHED
    assert result.return_code == 0
    assert result.output == b"ready\ndone\n"
    assert (workdir / "run.out").read_bytes() == b"ready\ndone\n"
    assert (workdir / "generated.dat").read_text() == "generated"
    assert (workdir / "cache.dat").read_text() == "after"
    # The observer has consumed and acknowledged the native receipt.
    # An obsolete running snapshot cannot reconstruct that result.
    status, = _executor().status(run.execution)
    assert status.state == RunState.UNKNOWN
    assert attached.record.state == RunState.FINISHED
    assert attached.record.return_code == 0


def test_remote_executor_first_attach_after_completion_replays_finished_run(tmp_path):
    local_root = tmp_path / "local"
    remote_root = tmp_path / "remote"
    workdir = local_root / "calculation"
    workdir.mkdir(parents=True)
    input_file = (workdir / "run.inp").open("w+b")
    input_file.write(b"input")
    input_file.seek(0)
    output_file = (workdir / "run.out").open("wb")
    first_executor = _executor()
    spec = ExecutionSpec(
        argv=(sys.executable, "-c", "print('finished')"),
        file_plan=FilePlan(
        input_file=input_file,
        output_file=output_file,
        directory=str(workdir),
        stdin=input_file,
        input_files=(input_file,),
        output_files=(output_file,),
        mapping=_launch(local_root, remote_root),
    ),
    )
    original = configured_run(first_executor, spec, tracked=False, detached=True)
    original.submit()
    run = _record(original)
    assert run.execution.backend_id is not None
    executor = _executor()
    deadline = time.monotonic() + 10
    while True:
        status, = status_executions(run.execution)
        if status.state.is_terminal and not status.output_pending:
            break
        if time.monotonic() >= deadline:
            pytest.fail(f"Remote execution did not publish completion: {status}")
        time.sleep(0.01)
    assert status.state == RunState.FINISHED
    assert status.return_code == 0
    seen = []
    attached = _processed(status, executor, record=run,
                          output_listener=lambda text, kind: seen.append((text, kind)))
    result = attached.wait()
    assert "".join(text for text, kind in seen if kind == "out") == "finished\n"
    assert attached.state == RunState.FINISHED
    assert result.return_code == 0
    assert result.output == b"finished\n"
    assert (workdir / "run.out").read_bytes() == b"finished\n"


@pytest.mark.parametrize("role, kind", [("stdout", "out"), ("stderr", "err")])
@pytest.mark.parametrize("local_copy", [False, True])
def test_remote_attachment_replays_named_stream_from_start(tmp_path, monkeypatch, role, kind, local_copy):
    from kkrunner import RunStore
    from kkrunner.files import FileEntry
    from kkrunner.runs.manager import RunManager
    from kkrunner.execution import ExecutionStatus

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    path = local / role
    if local_copy:
        path.write_bytes(b"partial")
    endpoint = _executor()
    files = FileManifest(
        mapping=FileMapping(local, remote),
        outputs=named_outputs(**{role: FileEntry(
            local_path=path if local_copy else None, remote_path=remote / role,
        )}),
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
        assert options[role + "_path"] == str(remote / role)
        assert options[role + "_offset"] == 0
        other = "stderr" if role == "stdout" else "stdout"
        assert options[other + "_path"] is None
        assert options[other + "_offset"] is None
        follows.append(identity)
        receive(b"complete output\n", kind)
        return {"state": "unknown", "message": "observer disconnected"}

    monkeypatch.setattr(SshTarget, "call", unexpected)
    monkeypatch.setattr(SshTarget, "call_stream", unexpected)
    monkeypatch.setattr(SshTarget, "follow", follow)
    attached = manager.attach(record, output_listener=lambda text, kind: output.append((text, kind)))
    assert attached.record == record
    assert not follows and not output
    assert attached.wait().state == RunState.UNKNOWN
    assert follows == ["opaque-handle"]
    assert output == [("complete output\n", kind)]
    assert attached.record.files == record.files
    assert manager.store.get(record.id) == attached.record
    if local_copy:
        assert path.read_bytes() == b"partial"
    else:
        assert not path.exists()
