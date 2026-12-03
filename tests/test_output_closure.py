"""Application output streams belong to the active submission, not file sessions."""

from tests._helpers import execution_configuration, configured_run

import kkrunner.client.file_session as file_session_module


import pytest

from kkrunner import RunFileState
from kkrunner import ExecutionSpec, RunState
from kkrunner.backends import SupervisedBackend
from kkrunner.execution import ExecutionStatus

from kkrunner.runs.base import FailurePhase


@pytest.mark.parametrize("mode, other", [
    ("close_error", "handle"), ("close_error", "path"),
    ("submit_error", "absent"), ("remote_submit_error", "absent"), ("remote_cancelled", "absent"),
])
def test_run_releases_acquired_output_handles_once_even_on_failure(tmp_path, mode, other, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock
    from kkrunner import RunManager, RunStore, MemoryRunStore
    from kkrunner.targets import SshTarget
    from kkrunner.files import FileMapping

    import asyncio

    cancelled = mode == "remote_cancelled"
    submit_only = mode.endswith("submit_error") or cancelled
    remote = mode.startswith("remote_")
    stdout = SimpleNamespace(name=str(tmp_path / "stdout.out"), flush=Mock(),
                             close=Mock(side_effect=None if cancelled else OSError("cannot close output")))
    separate = SimpleNamespace(name=str(tmp_path / "stderr.err"), flush=Mock(), close=Mock())
    stderr = {"handle": separate, "path": separate.name, "absent": None}[other]
    spec = ExecutionSpec.from_declarations(("true",), directory=tmp_path, output_file=stdout, error_file=stderr,
        mapping=FileMapping(tmp_path, "/remote") if remote else None)
    manager = RunManager(RunStore(tmp_path / "history")) if mode == "close_error" else RunManager(MemoryRunStore()) if submit_only else False
    run = configured_run(execution_configuration(SupervisedBackend, target=SshTarget("cluster") if remote else None), spec,
                         tracked=manager, detached=True if submit_only else None)
    stdout.close.assert_not_called()
    separate.close.assert_not_called()

    def submit(*args, **kwargs):
        Path(stdout.name).write_text("output")
        if stderr is not None:
            Path(getattr(stderr, "name", stderr)).write_text("output")
        return "job-1", ExecutionStatus(RunState.RUNNING), None

    async def observe(*args, **kwargs):
        return ExecutionStatus(RunState.FINISHED, return_code=0), {}

    monkeypatch.setattr(run, "_send_submission", submit)
    monkeypatch.setattr("kkrunner.client.backend_execution.follow_native", observe)
    if submit_only:
        if remote:
            monkeypatch.setattr(file_session_module, "prepare_submission",
                lambda record, **kwargs: ({"directory": record.execution.directory.target}, record.files))
        validate = Mock()
        if cancelled:
            stdout.close.side_effect = run.cancel
        with pytest.raises(asyncio.CancelledError if cancelled else OSError):
            run.submit(validate_inputs=validate if cancelled else None)
        validate.assert_not_called()
        assert run.backend_id == (None if remote else "job-1")
        assert run.file_state == (RunFileState.DONE if cancelled else RunFileState.FAILED if remote else RunFileState.WAITING)
        if cancelled:
            assert run.state == RunState.CANCELLED and not Path(stdout.name).exists()
        assert manager.store.get(run.id) == run.record
    else:
        monkeypatch.setattr(file_session_module, "collect_results",
                            lambda *a, **k: pytest.fail("Collection requires stream closure"))
        with pytest.raises(OSError, match="cannot close output"):
            run.run()
        assert run.state is RunState.FINISHED
        assert run.record.return_code == 0
        assert run.record.failure_phase is None
        assert run.file_state is RunFileState.FAILED
        assert run.record.file_failure_phase is FailurePhase.DISCOVERY
        assert manager.store.get(run.id) == run.record
    run.close()
    run.close()
    assert run._preprocess is None
    stdout.close.assert_called_once_with()
    assert separate.close.call_count == int(other == "handle")


