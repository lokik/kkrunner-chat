"""Application output streams belong to the active submission, not file sessions."""

from tests._helpers import execution_configuration, configured_run

from ._helpers import attached_file_fixture, collect_fixture, discover_fixture
from ._helpers import mapped_file_session
import kkrunner.client.file_session as file_session_module
from tests._helpers import native_run, drive_native


import pytest

from kkrunner import RunFileState
from kkrunner import ExecutionSpec, RunState
from kkrunner.backends import DirectBackend, SupervisedBackend
from kkrunner.execution import ExecutionStatus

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


def _managed_job():
    client = execution_configuration(SupervisedBackend)
    return native_run(client=client, backend_id="job-1", initial_status=ExecutionStatus(RunState.RUNNING), detached=True)


def test_delivery_and_binding_cleanup_failures_do_not_replace_native_result(monkeypatch, caplog):
    job = _managed_job()
    status = ExecutionStatus(RunState.FINISHED, return_code=0)

    async def finished(*args, **kwargs):
        return status, OSError("delivery interrupted"), None

    def close_binding():
        return OSError("close interrupted"), None

    monkeypatch.setattr(job, "_observe_native", finished)
    monkeypatch.setattr(job, "_close_call", close_binding)
    result = drive_native(job)
    assert result is job.record
    assert result.state is RunState.FINISHED
    assert result.return_code == 0
    assert result.failure_phase is None
    assert "Output delivery failed: delivery interrupted" in caplog.messages
    assert "Backend observation cleanup failed: close interrupted" in caplog.messages


@pytest.mark.parametrize("symlink, denied", [(False, False), (True, False), (False, True)])
def test_output_replacement_never_truncates_previous_reader(tmp_path, monkeypatch, symlink, denied):
    import os
    from kkrunner.files.streams import open_new_output

    original = tmp_path / "out"
    original.write_bytes(b"old")
    path = original
    if symlink:
        path = tmp_path / "alias"
        path.symlink_to(original)
    with path.open("rb") as previous:
        if denied:
            def fail(*args):
                raise PermissionError("cannot publish new output")
            monkeypatch.setattr(os, "replace", fail)
            with pytest.raises(PermissionError, match="cannot publish new output"):
                open_new_output(path)
            assert list(tmp_path.iterdir()) == [path]
        else:
            with open_new_output(path, "w+b", buffering=0) as current:
                current.write(b"new")
                current.seek(0)
                assert current.read() == b"new"
        assert previous.read() == b"old"
    assert path.is_symlink() is symlink
    assert original.read_bytes() == path.read_bytes() == (b"old" if denied else b"new")


def test_file_session_borrows_handles_without_owning_them(tmp_path):
    path = tmp_path / "out"
    output = _TrackedOutput(str(path))
    spec = ExecutionSpec.from_declarations(("true",),directory=tmp_path, output_file=output)
    staging_directory, session = mapped_file_session(execution_configuration(), spec)
    _, staged_files = file_session_module.prepare_submission(session.record, spec=spec)
    session = attached_file_fixture(session.target, staged_files)
    path.write_text("result")
    status = ExecutionStatus(RunState.FINISHED, return_code=0)

    assert output.close_calls == 0

    output.close()
    discover_fixture(session, status)
    result = collect_fixture(session, status)
    assert result.outputs.captured_at is not None
    assert output.close_calls == 1


@pytest.mark.parametrize("remote", [False, True])
def test_submission_releases_session_before_attempting_close(tmp_path, monkeypatch, remote):
    from kkrunner.targets import SshTarget
    from kkrunner import RunManager, MemoryRunStore
    from kkrunner.files import FileMapping

    target = SshTarget("cluster") if remote else None
    error = OSError("close failed")
    output = _TrackedOutput(str(tmp_path / "out"), error=error)
    manager = RunManager(MemoryRunStore())
    run = configured_run(execution_configuration(SupervisedBackend, target=target), 
        ExecutionSpec.from_declarations(
            ("true",),
            directory=tmp_path,
            output_file=output,
            mapping=FileMapping(local_root=tmp_path, remote_root="/remote"),
        ),
        detached=True, tracked=manager,
    )
    submitted = []

    if remote:
        def prepare(record, **kwargs):
            return {"directory": record.execution.directory.target}, record.files

        monkeypatch.setattr(file_session_module, "prepare_submission", prepare)

    def submit(*args, **kwargs):
        submitted.append(True)
        return "native-1", ExecutionStatus(RunState.RUNNING), None

    monkeypatch.setattr(run, "_submit_native", submit)

    with pytest.raises(SubmissionNotStarted if remote else OSError, match="close failed"):
        run.submit()
    assert output.close_calls == 1
    assert submitted == ([] if remote else [True])
    if remote:
        assert run.record.execution.directory.remote == "/remote"
        assert run.record.files.outputs.stdout.remote_path == "/remote/out"
        assert run.file_state == RunFileState.FAILED
    else:
        assert run.backend_id == "native-1"
        assert run.state == RunState.RUNNING
        assert run.file_state == RunFileState.WAITING
    assert manager.store.get(run.id) == run.record


@pytest.mark.parametrize("backend, mode, other", [
    (DirectBackend, "unused", "merged"),
    (SupervisedBackend, "unused", "handle"),
    (DirectBackend, "success", "handle"),
    (SupervisedBackend, "success", "merged"),
    (DirectBackend, "staging_error", "merged"),
    (SupervisedBackend, "close_error", "handle"),
    (SupervisedBackend, "close_error", "path"),
])
def test_run_releases_acquired_output_handles_once_even_on_failure(tmp_path, backend, mode, other, monkeypatch):
    from pathlib import Path
    from kkrunner import RunManager, RunStore

    error = OSError("cannot close output") if mode == "close_error" else None
    stdout = _TrackedOutput(str(tmp_path / "stdout.out"), error=error)
    separate = _TrackedOutput(str(tmp_path / "stderr.err"))
    stderr = {"merged": stdout, "handle": separate, "path": separate.name, "absent": None}[other]
    spec = ExecutionSpec.from_declarations(("true",), directory=tmp_path, output_file=stdout, error_file=stderr)
    manager = RunManager(RunStore(tmp_path / "history")) if mode == "close_error" else False
    run = configured_run(execution_configuration(backend), spec, tracked=manager)
    assert stdout.close_calls == separate.close_calls == 0

    def submit(*args, **kwargs):
        Path(stdout.name).write_text("output")
        if stderr is not None:
            Path(getattr(stderr, "name", stderr)).write_text("output")
        return "job-1", ExecutionStatus(RunState.RUNNING), None

    async def observe(*args, **kwargs):
        return ExecutionStatus(RunState.FINISHED, return_code=0), None, None

    monkeypatch.setattr(run, "_submit_native", submit)
    monkeypatch.setattr(run, "_observe_native", observe)
    if mode == "staging_error":
        def fail(spec):
            raise OSError("flush failed")
        monkeypatch.setattr(file_session_module, "_flush_declared_handles", fail)
        with pytest.raises(SubmissionNotStarted, match="flush failed"):
            run.run()
    elif mode == "close_error":
        monkeypatch.setattr(file_session_module, "collect_results",
                            lambda *a, **k: pytest.fail("Collection requires stream closure"))
        with pytest.raises(OSError, match="cannot close output"):
            run.run()
        assert run.state is RunState.FINISHED
        assert run.record.observed_status().return_code == 0
        assert run.record.observed_status().failure_phase is None
        assert run.file_state is RunFileState.FAILED
        assert run.record.file_failure_phase is FailurePhase.DISCOVERY
        assert manager.store.get(run.id) == run.record
    elif mode == "success":
        run.run()
    run.close()
    run.close()
    assert stdout.close_calls == int(mode != "unused")
    assert separate.close_calls == int(mode != "unused" and other == "handle")


def test_remote_submission_failure_releases_output_handle(tmp_path, monkeypatch):
    from kkrunner.files import FileMapping
    from .transfer_helpers import LoopbackSshTransport as _LoopbackSshTransport

    local = tmp_path / "local"
    local.mkdir()
    with (local / "stdout").open("wb") as output:
        run = configured_run(execution_configuration(DirectBackend, target=_LoopbackSshTransport()),
            ExecutionSpec.from_declarations(("unused",), directory=local, output_file=output,
                mapping=FileMapping(local, tmp_path / "remote")), tracked=False)

        def reject(*args, **kwargs):
            raise RuntimeError("lost submit response")

        monkeypatch.setattr(run, "_submit_native", reject)
        with pytest.raises(RuntimeError, match="lost submit response"):
            run.run()
        assert output.closed
