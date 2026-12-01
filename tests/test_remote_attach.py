from kkrunner import FilePlan
from kkrunner.files import OutputDeclarations
from tests._helpers import native_run, open_native_run_parts
from dataclasses import replace
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from kkrunner import RunFileState
from kkrunner.backends import SupervisedBackend, PsijBackend
from kkrunner.client import ExecutionClient, SshTarget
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
    return ExecutionClient(backend, target=SshTarget("loopback", python_command=(sys.executable,)))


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

    from kkrunner.client.backend_execution import ExecutionBinding

    return native_run(ExecutionBinding(client.backend, client.target), client=client, record=record, process_result=process,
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
    original = first_executor.create_run(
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
            status, = executor.status(run.execution)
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
    original = first_executor.create_run(spec, tracked=False, detached=True)
    original.submit()
    run = _record(original)
    assert run.execution.backend_id is not None
    executor = _executor()
    deadline = time.monotonic() + 10
    while True:
        status, = executor.status(run.execution)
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


def test_remote_executor_attach_rejects_reference_for_other_backend(tmp_path):
    executor = _executor()
    run = RunRecord(
        id="20261013-wrong-backend",
        state=RunState.RUNNING, file_state=RunFileState.WAITING,
        created_at="2026-10-13T08:00:00+00:00",
        updated_at="2026-10-13T08:00:00+00:00",
        execution=ExecutionMetadata(
            executor.target,
            WorkingDirectory(str(tmp_path), "/remote/calculation"),
            "job",
            backend=_executor(backend=PsijBackend).backend,
        ),
        files=FileManifest(),
        metadata={"example": {"task": "SCF"}},
        processing_required=True,
    )
    with pytest.raises(ValueError, match="different transport or backend"):
        executor.status(run.execution)


def test_remote_attach_does_not_use_existing_local_file_as_observation_offset(tmp_path, monkeypatch):
    from kkrunner.files.manifest import FileEntry

    local_root = tmp_path / "local"
    remote_root = tmp_path / "remote"
    local_root.mkdir()
    remote_root.mkdir()
    local_output = local_root / "run.out"
    local_output.write_bytes(b"partial")
    endpoint = _executor()
    run = RunRecord(
        id="20261013-partial",
        state=RunState.RUNNING, file_state=RunFileState.WAITING,
        created_at="2026-10-13T08:00:00+00:00",
        updated_at="2026-10-13T08:00:00+00:00",
        execution=ExecutionMetadata(
            endpoint.target, WorkingDirectory(str(local_root), str(remote_root)), "opaque-handle",
            backend=endpoint.backend
        ),
        files=FileManifest(
            outputs=OutputDeclarations(stdout=FileEntry(local_path=str(local_output), remote_path=str(remote_root / "run.out"))),
            mapping=FileMapping(str(local_root), str(remote_root)),
        ),
        metadata={"example": {"task": "SCF"}},
        processing_required=True,
    )

    calls = []

    def status(target, operation, backend_ids):
        assert target == endpoint.target
        assert operation.method == "status"
        calls.extend(backend_ids)
        return [{"state": "running"} for _ in backend_ids]

    monkeypatch.setattr(type(endpoint.target), "call", status)
    attached = open_native_run_parts(endpoint, run.execution, run.files)
    assert calls == ["opaque-handle"]
    assert attached.record.observed_status().state == RunState.RUNNING
    assert attached.spec is None
    assert not hasattr(attached, "_file_session")
    assert attached.files == run.files
    assert attached.execution.directory == run.execution.directory
    assert attached._configure_observation()["stdout_offset"] == 0
    assert local_output.read_bytes() == b"partial"


@pytest.mark.parametrize("role,kind", [("stdout", "out"), ("stderr", "err")])
def test_remote_only_named_stream_is_replayed_from_start(tmp_path, role, kind):
    from kkrunner.files.manifest import FileEntry

    endpoint = _executor()
    path = "/remote/calculation/" + role
    execution = ExecutionMetadata(
        endpoint.target, WorkingDirectory(str(tmp_path), "/remote/calculation"),
        "opaque-handle", backend=endpoint.backend,
    )
    files = FileManifest(outputs=OutputDeclarations(**{role: FileEntry(remote_path=path)}))
    from kkrunner.client.backend_execution import ExecutionBinding
    from dataclasses import replace

    record = RunRecord.new(directory=execution.directory, target=endpoint.target,
                           backend=endpoint.backend, files=files, detached=True)
    record = replace(record, execution=execution, file_state=RunFileState.WAITING)
    run = native_run(ExecutionBinding(endpoint.backend, endpoint.target),
                     client=endpoint, record=record, initial_status=None)
    expected_paths = (path, None) if role == "stdout" else (None, path)
    assert not hasattr(run, "_file_session")
    assert files.stream_paths(remote=True) == expected_paths
    assert files.stream_paths() == (None, None)
    assert run._configure_observation() == {
        "stdout_path": expected_paths[0], "stderr_path": expected_paths[1],
        "stdout_offset": 0 if kind == "out" else None,
        "stderr_offset": 0 if kind == "err" else None,
    }
