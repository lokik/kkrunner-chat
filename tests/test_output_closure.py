"""Output streams belong to FileSession, not backend Job state."""

from tests._helpers import native_job, native_run, drive_native

import asyncio

import pytest

from kkrunner import RunFileState
from kkrunner import ExecutionSpec, RunState
from kkrunner.backends import DirectBackend, SupervisedBackend
from kkrunner.execution import ExecutionStatus
from kkrunner.client import ExecutionClient
from kkrunner.client.job import Job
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
def test_local_file_session_closes_only_acquired_output_handles(tmp_path, backend, merged, acquire):
    stdout = _TrackedOutput(str(tmp_path / "stdout.out"))
    stderr = stdout if merged else _TrackedOutput(str(tmp_path / "stderr.err"))
    spec = ExecutionSpec(("true",), directory=tmp_path, output_file=stdout, error_file=stderr)
    part_job, part_files = ExecutionClient(backend).create_run_parts(spec)
    # Creating an unstarted session only borrows application streams.
    assert stdout.close_calls == stderr.close_calls == 0
    if acquire:
        asyncio.run(part_files.prepare_submission_async())
        assert stdout.close_calls == stderr.close_calls == 0
    part_files.close()
    part_files.close()
    assert stdout.close_calls == stderr.close_calls == int(acquire)


@pytest.mark.parametrize("other", ("handle", "path", "absent"))
def test_file_session_close_releases_owned_handles_after_error(tmp_path, other):
    first = _TrackedOutput(str(tmp_path / "out"), error=OSError("cannot close output"))
    second = _TrackedOutput(str(tmp_path / "err"))
    stderr = {"handle": second, "path": str(tmp_path / "err"), "absent": None}[other]
    files = ExecutionClient().file_session(ExecutionSpec(
        ("true",), directory=tmp_path, output_file=first, error_file=stderr,
    ))
    asyncio.run(files.prepare_submission_async())
    with pytest.raises(OSError, match="cannot close output"):
        files.close()
    files.close()
    assert first.close_calls == 1
    assert second.close_calls == int(other == "handle")


def _managed_job():
    from kkrunner.client.backend_execution import bind_execution

    client = ExecutionClient(SupervisedBackend)
    binding = bind_execution(
        client.backend, client.target,
        attachment=True,
    )
    return native_job(binding, client=client, backend_id="job-1", initial_status=ExecutionStatus(RunState.RUNNING))


def test_unknown_backend_monitor_leaves_stream_closure_to_file_session(tmp_path, monkeypatch):
    output = _TrackedOutput(str(tmp_path / "output.out"))
    spec = ExecutionSpec(("true",), directory=tmp_path, output_file=output, error_file=output)
    files = ExecutionClient().file_session(spec)
    asyncio.run(files.prepare_submission_async())
    job = _managed_job()

    async def disconnected(backend_id, _on_output, *, output_requested=None):
        raise ConnectionError("remote FOLLOW interrupted")

    async def unavailable(backend_id):
        raise ConnectionError("remote STATUS unavailable")

    monkeypatch.setattr(job.execution, "observe", disconnected)
    monkeypatch.setattr(job.execution, "status", unavailable)
    drive_native(job)
    assert job.state is RunState.UNKNOWN
    assert output.close_calls == 0
    files.close()
    assert output.close_calls == 1


@pytest.mark.parametrize("monitor_fails,finish_fails", [
    (True, False), (False, True), (True, True),
])
def test_managed_job_cleanup_attempts_all_stages(tmp_path, monkeypatch, monitor_fails, finish_fails):
    """Output decoder closure runs even when backend observation fails."""
    calls = []
    errors = (asyncio.CancelledError("observation interrupted"), OSError("decoder failed"))
    job = _managed_job()

    async def observe(*args, **kwargs):
        calls.append("observe")
        if monitor_fails:
            raise errors[0]
        return ExecutionStatus(RunState.FINISHED, return_code=0)

    def finish_bytes():
        calls.append("finish")
        if finish_fails:
            raise errors[1]

    monkeypatch.setattr(job.execution, "observe", observe)
    monkeypatch.setattr(job._output_observers, "finish_bytes", finish_bytes)
    if monitor_fails:
        # Task cancellation is not guaranteed to preserve exception identity.
        with pytest.raises(asyncio.CancelledError):
            drive_native(job)
        assert job.state is RunState.UNKNOWN
    else:
        result = drive_native(job)
        assert result.state is RunState.FINISHED
        assert job.status() == result
    assert calls == ["observe", "finish"]
    if finish_fails:
        assert job.output_error is errors[1]


def test_confirmed_native_completion_survives_client_cleanup_error(tmp_path, monkeypatch):
    """A failed output decoder must not replace a confirmed backend outcome."""
    error = OSError("output decoder failed")
    job = _managed_job()

    async def finished(*args, **kwargs):
        return ExecutionStatus(RunState.FINISHED, return_code=0)

    def close_decoder():
        raise error

    monkeypatch.setattr(job.execution, "observe", finished)
    monkeypatch.setattr(job._output_observers, "finish_bytes", close_decoder)
    result = drive_native(job)
    assert job.status() == result
    assert job.state is RunState.FINISHED
    assert job.status().return_code == 0
    assert job.status().failure_phase is None
    assert job.output_error is error


@pytest.mark.parametrize("binding_fails", [False, True])
def test_observation_retains_first_delivery_error(monkeypatch, binding_fails):
    job = _managed_job()
    delivery = OSError("native delivery failed")
    cleanup = OSError("transport cleanup failed")
    decoder = OSError("decoder cleanup failed")

    async def finished(*args, **kwargs):
        if binding_fails:
            job.execution.output_error = delivery
        return ExecutionStatus(RunState.FINISHED, return_code=0)

    async def close():
        raise cleanup

    def close_decoder():
        raise decoder

    monkeypatch.setattr(job.execution, "observe", finished)
    monkeypatch.setattr(job.execution, "close", close)
    monkeypatch.setattr(job._output_observers, "finish_bytes", close_decoder)
    assert drive_native(job).return_code == 0
    expected = delivery if binding_fails else cleanup
    assert job.output_error is job.execution.output_error is expected


def test_run_reports_file_session_close_error_without_changing_native_outcome(tmp_path, monkeypatch):
    error = OSError("cannot close output")
    output = _TrackedOutput(str(tmp_path / "out.txt"), error=error)
    spec = ExecutionSpec(("true",), directory=tmp_path, output_file=output)
    client = ExecutionClient(SupervisedBackend)
    files = client.file_session(spec)
    asyncio.run(files.prepare_submission_async())
    from kkrunner.client.backend_execution import bind_execution
    binding = bind_execution(client.backend, client.target, attachment=True)
    run = native_run(binding, files, client=client, backend_id="job-1", initial_status=ExecutionStatus(RunState.RUNNING))
    job = run._job

    async def finished(*args, **kwargs):
        return ExecutionStatus(RunState.FINISHED, return_code=0)

    monkeypatch.setattr(job.execution, "observe", finished)
    with pytest.raises(OSError, match="cannot close output"):
        run.wait()
    assert job.state is RunState.FINISHED
    assert job.status().return_code == 0
    assert job.status().failure_phase is None
    assert run.state is RunState.FINISHED
    assert run.file_state is RunFileState.FAILED
    assert run.file_failure_phase is FailurePhase.FILES
    assert output.close_calls == 1
    files.close()
    assert output.close_calls == 1


@pytest.mark.parametrize("backend", (DirectBackend, SupervisedBackend))
def test_staging_failure_closes_acquired_outputs_once(tmp_path, backend, monkeypatch):
    from kkrunner.client.file_session import FileSession

    output = _TrackedOutput(str(tmp_path / "out"))
    part_job, part_files = ExecutionClient(backend).create_run_parts(ExecutionSpec(
        ("true",), directory=tmp_path, output_file=output, error_file=output,
    ))

    def fail(_self):
        raise OSError("flush failed")

    monkeypatch.setattr(FileSession, "_flush_declared_handles", fail)
    with pytest.raises(SubmissionNotStarted, match="flush failed"):
        asyncio.run(part_files.prepare_submission_async())
    part_files.close()
    part_files.close()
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
