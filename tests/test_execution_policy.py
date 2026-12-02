"""Execution and pathname contracts not already covered by file collection."""

import sys
from pathlib import Path

import pytest

from kkrunner import ExecutionSpec, Run, RunState
from kkrunner.backends import SupervisedBackend
from kkrunner.client.output import OutputObserverWarning
from kkrunner.execution import ExecutionStatus
from kkrunner.files.paths import file_path
from kkrunner.targets import SshTarget
from tests._helpers import execution_configuration, local_execution_request, mapped_file_session


def test_output_observer_failure_does_not_fail_run_or_other_listeners(tmp_path):
    runner = Run.create(ExecutionSpec.from_declarations(
        (sys.executable, "-c", "print('ok')"), directory=tmp_path, output_file="out.txt",
    ))
    received = []

    def broken(*args):
        raise ValueError("observer failed")

    runner.add_output_listener(broken)
    runner.add_output_listener(lambda text, kind: received.append(text))
    with pytest.warns(OutputObserverWarning, match="observer failed") as errors:
        result = runner.run()
    assert runner.state == RunState.FINISHED and result.return_code == 0
    assert len(errors) == 1
    assert "".join(received) == (tmp_path / "out.txt").read_text() == "ok\n"


def test_unknown_native_outcome_never_calls_processor(tmp_path, monkeypatch):
    processed = []
    runner = Run.create(ExecutionSpec.from_declarations(
        ("unused",), directory=tmp_path, output_file="out.txt",
    ), backend=SupervisedBackend, detached=True, process_result=processed.append)
    monkeypatch.setattr(runner, "_submit_native",
                        lambda *args, **kwargs: ("native", ExecutionStatus(RunState.QUEUED), None))

    async def observe(*args, **kwargs):
        return ExecutionStatus(RunState.UNKNOWN), None, None

    monkeypatch.setattr(runner, "_observe_native", observe)
    outcome = runner.run()
    assert outcome.return_code is None and outcome.files is None
    assert runner.state == RunState.UNKNOWN and runner.result is outcome
    assert runner.record.failure_phase is None and not processed


@pytest.mark.parametrize("required", [False, True])
def test_file_path_resolves_names_without_flushing(tmp_path, required):
    class Named:
        name = "output.dat"

        def flush(self):
            pytest.fail("Path resolution must not flush a borrowed file")

    absolute = tmp_path / "different" / "result.dat"
    for value, expected in ((None, None), ("relative.dat", tmp_path / "relative.dat"),
                            (Path("subdir/result.dat"), tmp_path / "subdir/result.dat"),
                            (absolute, absolute), (Named(), tmp_path / "output.dat")):
        assert file_path(value, tmp_path, required=required) == (str(expected) if expected is not None else None)
    with (tmp_path / "actual").open("wb") as stream:
        assert file_path(stream, tmp_path, required=required) == str(tmp_path / "actual")
    for value in (1, object()):
        if required:
            with pytest.raises(ValueError, match="named file"):
                file_path(value, tmp_path, required=True)
        else:
            assert file_path(value, tmp_path) is None


@pytest.mark.parametrize("value", [object(), 1])
def test_unnamed_input_and_nonlocal_stdin_are_rejected(tmp_path, value):
    with pytest.raises(ValueError, match="named file"):
        ExecutionSpec.from_declarations(("prog",), directory=tmp_path, input_file=value)
    spec = ExecutionSpec.from_declarations(("prog",), directory=tmp_path, stdin=value)
    with pytest.raises(ValueError, match="named file"):
        local_execution_request(spec)
    with pytest.raises(ValueError, match="Remote execution requires named files"):
        mapped_file_session(execution_configuration(target=SshTarget("example.org")), spec)


@pytest.mark.parametrize("argv, mpi_argv", [
    (None, None), ((), None), (("",), None), (("true",), ()), (("true",), ("",)),
])
def test_execution_spec_requires_nonempty_commands(tmp_path, argv, mpi_argv):
    with pytest.raises(ValueError, match="requires a command|commands must not be empty"):
        ExecutionSpec.from_declarations(argv, mpi_argv=mpi_argv, directory=tmp_path)
