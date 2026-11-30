"""Application output streams belong to the active submission, not file sessions."""

from ._helpers import mapped_file_session
import kkrunner.client.file_session as file_session_module
from kkrunner import FilePlan
from tests._helpers import native_run, drive_native

import asyncio

import pytest

from kkrunner import RunFileState
from kkrunner import ExecutionSpec, RunState
from kkrunner.backends import DirectBackend, SupervisedBackend
from kkrunner.execution import ExecutionStatus
from kkrunner.client import ExecutionClient
from kkrunner.runs.base import FailurePhase, SubmissionNotStarted


class _TrackedOutput:
    def __init__(self, name=None, error=None):
        self.name = name
        self.error = error
        self.close_calls = 0

    def close(self):
        self.close_calls += 1
        if self.error is not None:
            raise self.error

    def flush(self):
        pass


@pytest.mark.parametrize("backend", (DirectBackend, SupervisedBackend))
@pytest.mark.parametrize("merged", (False, True))
@pytest.mark.parametrize("acquire", (False, True))
def test_run_closes_only_acquired_output_handles(tmp_path, backend, merged, acquire, monkeypatch):
    stdout = _TrackedOutput(str(tmp_path / "stdout.out"))
    stderr = stdout if merged else _TrackedOutput(str(tmp_path / "stderr.err"))
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(directory=tmp_path, output_file=stdout, error_file=stderr),
    )
    run = ExecutionClient(backend).create_run(spec)
    assert stdout.close_calls == stderr.close_calls == 0

    def submit(*args, **kwargs):
        from pathlib import Path
        Path(stdout.name).write_text("output")
        Path(stderr.name).write_text("output")
        return "job-1", ExecutionStatus(RunState.RUNNING), None

    async def observe(*args, **kwargs):
        return ExecutionStatus(RunState.FINISHED, return_code=0), None

    monkeypatch.setattr(run._binding, "submit", submit)
    monkeypatch.setattr(run._binding, "_observe", observe)
    if acquire:
        run.run()
    run.close()
    run.close()
    assert stdout.close_calls == stderr.close_calls == int(acquire)


@pytest.mark.parametrize("other", ("handle", "path", "absent"))
def test_submission_closes_all_owned_handles_after_error(tmp_path, other, monkeypatch):
    first = _TrackedOutput(str(tmp_path / "out"), error=OSError("cannot close output"))
    second = _TrackedOutput(str(tmp_path / "err"))
    stderr = {"handle": second, "path": str(tmp_path / "err"), "absent": None}[other]
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(directory=tmp_path, output_file=first, error_file=stderr),
    )
    run = ExecutionClient(SupervisedBackend).create_run(spec)

    def submit(*args, **kwargs):
        return "job-1", ExecutionStatus(RunState.RUNNING), None

    async def observe(*args, **kwargs):
        return ExecutionStatus(RunState.FINISHED, return_code=0), None

    monkeypatch.setattr(run._binding, "submit", submit)
    monkeypatch.setattr(run._binding, "_observe", observe)
    with pytest.raises(OSError, match="cannot close output"):
        run.run()
    run.close()
    assert first.close_calls == 1
    assert second.close_calls == int(other == "handle")


def _managed_job():
    from kkrunner.client.backend_execution import ExecutionBinding

    client = ExecutionClient(SupervisedBackend)
    binding = ExecutionBinding(
        client.backend, client.target,
    )
    return native_run(binding, client=client, backend_id="job-1", initial_status=ExecutionStatus(RunState.RUNNING), detached=True)


def test_native_observation_does_not_close_caller_handles(tmp_path, monkeypatch):
    output = _TrackedOutput(str(tmp_path / "output.out"))
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(directory=tmp_path, output_file=output, error_file=output),
    )
    staging_directory, files = mapped_file_session(ExecutionClient(), spec.file_plan)
    file_session_module.prepare_submission(files.target, files.files, staging_directory, spec=spec, allow_live_streams=True)
    job = _managed_job()

    async def disconnected(backend_id, _on_output, *, output_requested=None, follow_options=None, detached=None):
        raise ConnectionError("remote FOLLOW interrupted")

    async def unavailable(backend_id):
        raise ConnectionError("remote STATUS unavailable")

    monkeypatch.setattr(job._binding, "_observe", disconnected)
    monkeypatch.setattr(job.client, "status_async", unavailable)
    drive_native(job)
    assert job.state is RunState.UNKNOWN
    assert output.close_calls == 0
    output.close()
    assert output.close_calls == 1


@pytest.mark.parametrize("monitor_fails,finish_fails", [
    (True, False), (False, True), (True, True),
])
def test_managed_job_cleanup_attempts_all_stages(tmp_path, monkeypatch, caplog, monitor_fails, finish_fails):
    """Output decoder closure runs even when backend observation fails."""
    calls = []
    errors = (asyncio.CancelledError("observation interrupted"), OSError("decoder failed"))
    job = _managed_job()

    async def observe(*args, **kwargs):
        calls.append("observe")
        if monitor_fails:
            raise errors[0]
        return ExecutionStatus(RunState.FINISHED, return_code=0), None

    def finish_bytes():
        calls.append("finish")
        if finish_fails:
            raise errors[1]

    monkeypatch.setattr(job._binding, "_observe", observe)
    monkeypatch.setattr(job._output_observers, "finish_bytes", finish_bytes)
    if monitor_fails:
        # Task cancellation is not guaranteed to preserve exception identity.
        with pytest.raises(asyncio.CancelledError):
            drive_native(job)
        assert job.state is RunState.UNKNOWN
    else:
        result = drive_native(job)
        assert result.state is RunState.FINISHED
        assert result is job.record
    assert calls == ["observe", "finish"]
    assert ("Output decoder cleanup failed: decoder failed" in caplog.messages) is finish_fails


def test_confirmed_native_completion_survives_client_cleanup_error(tmp_path, monkeypatch, caplog):
    """A failed output decoder must not replace a confirmed backend outcome."""
    error = OSError("output decoder failed")
    job = _managed_job()

    async def finished(*args, **kwargs):
        return ExecutionStatus(RunState.FINISHED, return_code=0), None

    def close_decoder():
        raise error

    monkeypatch.setattr(job._binding, "_observe", finished)
    monkeypatch.setattr(job._output_observers, "finish_bytes", close_decoder)
    result = drive_native(job)
    assert result is job.record
    assert job.state is RunState.FINISHED
    assert job.record.observed_status().return_code == 0
    assert job.record.observed_status().failure_phase is None
    assert "Output decoder cleanup failed: output decoder failed" in caplog.messages


def test_delivery_and_binding_cleanup_failures_do_not_replace_native_result(monkeypatch, caplog):
    job = _managed_job()
    status = ExecutionStatus(RunState.FINISHED, return_code=0)

    async def finished(*args, **kwargs):
        return status, OSError("delivery interrupted")

    def close_binding():
        return OSError("close interrupted"), None

    monkeypatch.setattr(job._binding, "_observe", finished)
    monkeypatch.setattr(job._binding, "close", close_binding)
    result = drive_native(job)
    assert result is job.record
    assert result.state is RunState.FINISHED
    assert result.return_code == 0
    assert result.failure_phase is None
    assert "Output delivery failed: delivery interrupted" in caplog.messages
    assert "Backend observation cleanup failed: close interrupted" in caplog.messages


def test_run_reports_file_session_close_error_without_changing_native_outcome(tmp_path, monkeypatch):
    error = OSError("cannot close output")
    output = _TrackedOutput(str(tmp_path / "out.txt"), error=error)
    spec = ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path, output_file=output))
    client = ExecutionClient(SupervisedBackend)
    run = client.create_run(spec)
    job = run

    def submit(*args, **kwargs):
        return "job-1", ExecutionStatus(RunState.RUNNING), None

    async def finished(*args, **kwargs):
        return ExecutionStatus(RunState.FINISHED, return_code=0), None

    monkeypatch.setattr(job._binding, "submit", submit)
    monkeypatch.setattr(job._binding, "_observe", finished)
    with pytest.raises(OSError, match="cannot close output"):
        run.run()
    assert job.state is RunState.FINISHED
    assert job.record.observed_status().return_code == 0
    assert job.record.observed_status().failure_phase is None
    assert run.state is RunState.FINISHED
    assert run.file_state is RunFileState.FAILED
    assert run.file_failure_phase is FailurePhase.DISCOVERY
    assert output.close_calls == 1
    run.close()
    assert output.close_calls == 1


@pytest.mark.parametrize("backend", (DirectBackend, SupervisedBackend))
def test_staging_failure_closes_acquired_outputs_once(tmp_path, backend, monkeypatch):
    from kkrunner.client.file_session import FileSession

    output = _TrackedOutput(str(tmp_path / "out"))
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(directory=tmp_path, output_file=output, error_file=output),
    )
    run = ExecutionClient(backend).create_run(spec)

    def fail(spec):
        raise OSError("flush failed")

    monkeypatch.setattr(file_session_module, "_flush_declared_handles", fail)
    with pytest.raises(SubmissionNotStarted, match="flush failed"):
        run.run()
    run.close()
    run.close()
    assert output.close_calls == 1


@pytest.mark.parametrize("symlink", [False, True])
def test_new_output_is_a_new_artifact_without_truncating_previous_reader(tmp_path, symlink):
    from kkrunner.files.streams import open_new_output

    original = tmp_path / "out"
    original.write_bytes(b"old")
    path = original
    if symlink:
        path = tmp_path / "alias"
        path.symlink_to(original)
    with path.open("rb") as previous, open_new_output(path, "w+b", buffering=0) as current:
        current.write(b"new")
        current.seek(0)
        assert current.read() == b"new"
        assert path.read_bytes() == b"new"
        assert previous.read() == b"old"
    assert path.is_symlink() is symlink
    assert original.read_bytes() == b"new"


def test_failed_new_output_replacement_leaves_original_artifact(tmp_path, monkeypatch):
    import os
    from kkrunner.files.streams import open_new_output

    path = tmp_path / "out"
    path.write_bytes(b"old")

    def denied(*args):
        raise PermissionError("cannot publish new output")

    monkeypatch.setattr(os, "replace", denied)
    with pytest.raises(PermissionError, match="cannot publish new output"):
        open_new_output(path)
    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]


def test_file_session_borrows_handles_without_owning_them(tmp_path):
    path = tmp_path / "out"
    output = _TrackedOutput(str(path))
    spec = ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path, output_file=output))
    staging_directory, session = mapped_file_session(ExecutionClient(), spec.file_plan)
    _, staged_files = file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec, allow_live_streams=True)
    from kkrunner.client.file_session import FileSession
    session = FileSession.from_attachment(session.target, staged_files)
    path.write_text("result")
    status = ExecutionStatus(RunState.FINISHED, return_code=0)

    assert not hasattr(session, "_streams")
    assert output.close_calls == 0

    output.close()
    session.discover(status)
    result = session.finalize(status)
    assert result.captured_at is not None
    assert output.close_calls == 1


@pytest.mark.parametrize("remote", [False, True])
def test_submission_releases_session_before_attempting_close(tmp_path, monkeypatch, remote):
    from kkrunner.client import SshTarget
    from kkrunner.files import FileMapping
    from kkrunner.client.file_session import FileSession

    target = SshTarget("cluster") if remote else None
    error = OSError("close failed")
    output = _TrackedOutput(str(tmp_path / "out"), error=error)
    run = ExecutionClient(SupervisedBackend, target=target).create_run(
        ExecutionSpec(
            ("true",),
            file_plan=FilePlan(
            directory=tmp_path,
            output_file=output,
            mapping=FileMapping(local_root=tmp_path, remote_root="/remote"),
        ),
        ),
        detached=True,
    )
    submitted = []

    if remote:
        def prepare(endpoint, manifest, directory, **kwargs):
            return {"directory": directory.target}, manifest

        monkeypatch.setattr(file_session_module, "prepare_submission", prepare)

    def submit(*args, **kwargs):
        submitted.append(True)
        return "native-1", ExecutionStatus(RunState.RUNNING), None

    monkeypatch.setattr(run._binding, "submit", submit)

    with pytest.raises(SubmissionNotStarted if remote else OSError, match="close failed"):
        run.submit()
    assert output.close_calls == 1
    assert submitted == ([] if remote else [True])
    assert not hasattr(run, "_file_session")
    if remote:
        assert run.execution.directory.remote == "/remote"
        assert run.files.stdout.remote_path == "/remote/out"
        assert run.file_state == RunFileState.FAILED
    else:
        assert run.backend_id == "native-1"
        assert run.state == RunState.RUNNING
        assert run.file_state == RunFileState.WAITING
