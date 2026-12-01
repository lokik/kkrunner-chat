from kkrunner.runs.records import RunRecord
from tests._helpers import execution_configuration, configured_run

from kkrunner import FilePlan
from kkrunner.files import OutputFiles
import asyncio
import sys

import pytest

from ._helpers import mapped_file_session, native_run, save_snapshot

from kkrunner import RunFileState
from kkrunner.backends import DirectBackend
from kkrunner.targets import LocalTarget
from kkrunner.client.execution_request import target_request
from tests._helpers import local_execution_request
from kkrunner.execution import MpiSpec
from kkrunner.files.manifest import FileAvailabilityState, FileEntry, FileManifest
from kkrunner.files.paths import file_path
from kkrunner.runs.base import ExecutionSpec, FailurePhase, RunState
from kkrunner.runs.manager import RunManager
from kkrunner.runs.records import RunStore


def _local_spec(tmp_path, code="print('ok')"):
    return ExecutionSpec(
        argv=(sys.executable, "-c", code),
        file_plan=FilePlan(
        input_file=None,
        output_file=(tmp_path / "out.txt").open("w+b"),
        error_file=(tmp_path / "err.txt").open("w+b"),
        directory=str(tmp_path),
    ),
    )


def test_output_observer_failure_is_reported_but_does_not_fail_process(tmp_path):
    runner = configured_run(execution_configuration(DirectBackend), _local_spec(tmp_path), tracked=False)
    from kkrunner.client.output import OutputObserverWarning

    received = []

    def broken_observer(*_):
        raise ValueError("observer failed")

    runner.add_output_listener(broken_observer)
    runner.add_output_listener(lambda text, kind: received.append(text))
    with pytest.warns(OutputObserverWarning, match="observer failed") as errors:
        result = runner.run()
    assert runner.state == RunState.FINISHED
    assert result.return_code == 0
    assert len(errors) == 1
    assert "".join(received) == "ok\n"


@pytest.mark.parametrize("parser_fails", [False, True])
def test_completion_callback_failure_does_not_replace_execution_result(tmp_path, parser_fails):
    error = ValueError("parser failed")
    notified = []

    def fail(_):
        raise error

    def callback(result):
        notified.append(result)
        raise RuntimeError("callback failed")

    runner = configured_run(execution_configuration(DirectBackend),
        _local_spec(tmp_path), process_result=fail if parser_fails else None, callback=callback,
    )
    if parser_fails:
        with pytest.raises(ValueError) as caught:
            runner.run()
        assert caught.value is error
        assert runner.exception is error
        assert runner.file_state == RunFileState.FAILED
        assert runner.record.file_failure_phase == FailurePhase.POSTPROCESSING
    else:
        assert runner.run().return_code == 0
        assert runner.exception is None
        assert runner.file_state == RunFileState.DONE
    assert runner.state == RunState.FINISHED
    assert notified == [runner.result]


class _UnknownExecution:


    def submit(self, record, request, **options):
        from kkrunner.execution import ExecutionStatus
        return "native", ExecutionStatus(RunState.QUEUED), None

    async def _observe(self, record, **options):
        from kkrunner.execution import ExecutionStatus
        return ExecutionStatus(RunState.UNKNOWN), None, None

    def close(self):
        return None, None


def test_unknown_raw_state_is_preserved_and_not_postprocessed():
    raw = _UnknownExecution()
    processed = []
    client = execution_configuration(DirectBackend)
    spec = ExecutionSpec(argv=("unused",), file_plan=FilePlan(directory="."))
    runner = native_run(raw, mapped_file_session(client, spec.file_plan), client=client, spec=spec,
                 process_result=lambda outcome: processed.append(outcome))
    outcome = runner.run()
    assert outcome.return_code is None
    assert processed == []
    assert runner.result is outcome
    assert runner.state == RunState.UNKNOWN
    assert runner.record.failure_phase is None


def test_file_availability_failure_does_not_change_finished_state(tmp_path):
    from kkrunner.runs.files import _update_file_availabilities

    manager = RunManager(RunStore(tmp_path / "runs"))
    record = RunRecord.new(store=manager.store,
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles((FileEntry(local_path=str(tmp_path / "out")),), stdout_index=0)),
        metadata={"test": {"task": "SCF"}},
        processing_required=True,
    )
    record = manager.store.save(record)
    record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE)
    record = _update_file_availabilities(
        record, {str(tmp_path / "out"): (FileAvailabilityState.FAILED, "ssh disconnected")}
    )
    assert record.state == RunState.FINISHED
    assert record.files.outputs.availability_state == FileAvailabilityState.FAILED
    assert record.files.outputs.availability_message == "ssh disconnected"


def test_file_path_resolves_named_files_and_tolerates_unnamed(tmp_path):
    output = tmp_path / "output.dat"
    output.write_text("a")
    with output.open("rb") as stream:
        assert file_path(stream, tmp_path) == str(output)
    assert file_path("relative.dat", tmp_path) == str(tmp_path / "relative.dat")
    assert file_path(None, tmp_path) is None
    assert file_path(1, tmp_path) is None
    assert file_path(object(), tmp_path) is None


def test_file_path_preserves_pathlike_directory(tmp_path):
    from pathlib import Path

    absolute = tmp_path / "different" / "result.dat"
    assert file_path(absolute, tmp_path / "work") == str(absolute)
    assert file_path(Path("subdir/result.dat"), tmp_path) == str(tmp_path / "subdir" / "result.dat")


def test_file_path_resolution_does_not_flush(tmp_path):

    class FileLike:
        name = "output.dat"

        def __init__(self):
            self.flush_calls = 0

        def flush(self):
            self.flush_calls += 1

    value = FileLike()
    assert file_path(value, tmp_path) == str(tmp_path / value.name)
    assert value.flush_calls == 0
    assert file_path(value, tmp_path, required=True) == str(tmp_path / value.name)
    assert value.flush_calls == 0


def test_file_path_strict_contract_preserves_optional_none(tmp_path):
    from kkrunner.files.paths import file_path

    assert file_path(None, tmp_path, required=True) is None
    assert file_path("case.out", tmp_path, required=True) == str(tmp_path / "case.out")
    with pytest.raises(ValueError, match="named file"):
        file_path(1, tmp_path, required=True)
    with pytest.raises(ValueError, match="named file"):
        file_path(object(), tmp_path, required=True)


@pytest.mark.parametrize("value", [object(), 1])
def test_remote_session_requires_named_primary_streams(tmp_path, value):
    from kkrunner.targets import SshTarget

    client = execution_configuration(DirectBackend, target=SshTarget("example.org"))
    spec = ExecutionSpec(argv=("prog",), file_plan=FilePlan(directory=str(tmp_path), input_file=value))
    with pytest.raises(ValueError, match="Remote execution requires named files"):
        mapped_file_session(client, spec.file_plan)
    with pytest.raises(ValueError, match="named file"):
        local_execution_request(ExecutionSpec(argv=("prog",), file_plan=FilePlan(directory=str(tmp_path), stdin=value)))


def test_target_request_preserves_mpi_and_launch_contract(tmp_path):
    from kkrunner import ExecutionSpec

    spec = ExecutionSpec(
        argv=("serial", "input.inp"),
        mpi_argv=("parallel", "input.inp"),
        mpi_uses_stdin=False,
        mpi=MpiSpec(required=True, autodetect=True, process_count=2),
        file_plan=FilePlan(input_file="input.inp", directory=str(tmp_path)),
    )
    request = local_execution_request(spec)
    assert request["argv"] == ["serial", "input.inp"]
    assert request["mpi_argv"] == ["parallel", "input.inp"]
    assert request["mpi_uses_stdin"] is False
    from kkrunner.files import FileMapping
    from kkrunner.runs.model import WorkingDirectory

    directory = WorkingDirectory(str(tmp_path))
    mapping = FileMapping(directory.local, "/remote/job")
    from kkrunner.client.file_session import map_submission
    from kkrunner.targets import SshTarget

    directory, files = map_submission(
        SshTarget("cluster"), FileManifest.from_plan(spec.file_plan, directory=directory.local),
        directory, mapping,
    )
    transformed = target_request(
        spec, directory, files,
        selected_entries=(FileEntry(tmp_path / "input.inp", "/remote/job/input.inp"),),
    )
    assert transformed["argv"] == ["serial", "/remote/job/input.inp"]
    assert transformed["mpi_argv"] == ["parallel", "/remote/job/input.inp"]
    assert transformed["mpi"] == request["mpi"]
    assert transformed["mpi_uses_stdin"] is False
    assert spec.argv == ("serial", "input.inp")


def test_execution_spec_requires_command_but_allows_empty_argv(tmp_path):
    with pytest.raises(ValueError, match="requires a command"):
        ExecutionSpec(argv=None, file_plan=FilePlan(directory=tmp_path))
    assert local_execution_request(ExecutionSpec(argv=(), file_plan=FilePlan(directory=tmp_path)))["argv"] == []
