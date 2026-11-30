"""Missing MPI payloads must fail before an MPI launcher obscures the error."""

import asyncio
import json
import os
import subprocess
import sys

import pytest

from kkrunner.backends import SupervisedBackend
from kkrunner.backends.config import BackendConfig
from kkrunner.backends.contracts import SubmissionNotStarted
from kkrunner.backends.support.process import prepare_mpi, validate_executable
from kkrunner.targets.contracts import Operation
from kkrunner.client.backend_execution import ExecutionBinding
from kkrunner.targets import LocalTarget
from kkrunner.targets.implementations.ssh.rpc import operation_command
from kkrunner.targets.rpc import operation_result


def mpi_request(directory, executable):
    return {
        "argv": [sys.executable], "mpi_argv": [str(executable)],
        "directory": str(directory),
        "mpi": {"required": True, "launcher": [sys.executable]},
    }


def test_missing_mpi_binary_reports_target_and_working_directory(tmp_path):
    missing = tmp_path / "embscfMPI"
    with pytest.raises(FileNotFoundError, match="Executable not found") as error:
        prepare_mpi(mpi_request(tmp_path, missing))
    assert error.value.filename == str(missing)
    assert str(tmp_path) in str(error.value)


def test_missing_explicit_mpi_launcher_is_reported_before_submission(tmp_path):
    request = mpi_request(tmp_path, sys.executable)
    missing = tmp_path / "custom-mpirun"
    request["mpi"]["launcher"] = [str(missing)]
    with pytest.raises(FileNotFoundError, match="Executable not found") as error:
        prepare_mpi(request)
    assert error.value.filename == str(missing)


@pytest.mark.parametrize("relative", ["./program", "bin/program", "program"])
def test_relative_executable_uses_target_cwd_and_path(monkeypatch, tmp_path, relative):
    target = tmp_path / relative
    target.parent.mkdir(exist_ok=True)
    target.write_text("#!/bin/sh\nexit 0\n")
    target.chmod(0o755)
    monkeypatch.setenv("PATH", ".")
    validate_executable(relative, directory=tmp_path)


def test_bare_command_is_not_implicitly_searched_in_working_directory(monkeypatch, tmp_path):
    target = tmp_path / "program"
    target.write_text("program")
    target.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path / "elsewhere"))
    with pytest.raises(FileNotFoundError, match="Executable not found"):
        validate_executable("program", directory=tmp_path)


@pytest.mark.skipif(os.name != "posix", reason="POSIX executable permissions")
def test_existing_nonexecutable_file_is_reported_as_permission_error(tmp_path):
    target = tmp_path / "embscfMPI"
    target.write_text("not executable")
    target.chmod(0o644)
    with pytest.raises(PermissionError, match="not runnable") as error:
        prepare_mpi(mpi_request(tmp_path, target))
    assert error.value.filename == str(target)


def test_missing_mpi_program_survives_source_delivery_without_installed_kkrunner(tmp_path):
    missing = tmp_path / "remote-embscfMPI"
    command = operation_command(Operation.standalone(prepare_mpi),
                                python=(sys.executable,))
    result = subprocess.run(
        [sys.executable, "-I", *command[1:]],
        input=json.dumps({"args": [mpi_request(tmp_path, missing)], "kwargs": {}}),
        capture_output=True, text=True, check=True,
    )
    with pytest.raises(FileNotFoundError, match="Executable not found") as error:
        operation_result(result.stdout)
    assert str(missing) in str(error.value)


def test_local_transport_preserves_missing_program_message(tmp_path):
    operation = Operation.standalone(prepare_mpi)
    with pytest.raises(FileNotFoundError, match="Executable not found"):
        asyncio.run(LocalTarget().call_async(operation, mpi_request(tmp_path, "missing-program")))


def test_client_reports_missing_mpi_program_before_launch(monkeypatch, tmp_path):
    async def unexpected_launch(*args, **kwargs):
        pytest.fail("A missing MPI program must not be launched")

    from kkrunner.backends.implementations.direct import backend as direct_backend
    monkeypatch.setattr(direct_backend, "start_piped_process", unexpected_launch)
    def unexpected_rpc(*args, **kwargs):
        pytest.fail("Direct MPI preparation must not issue another RPC")

    monkeypatch.setattr(LocalTarget, "call_async", unexpected_rpc)
    execution = ExecutionBinding(BackendConfig("direct"), LocalTarget())
    missing = tmp_path / "embscfMPI"
    request = mpi_request(tmp_path, missing)
    stale = tmp_path / "old.out"
    stale.write_text("previous result")
    request["output_declarations"] = [[str(stale), "file"]]
    from kkrunner.support.client_loop import run_on_client_loop_sync

    def exercise():
        try:
            with pytest.raises(SubmissionNotStarted, match="Executable not found") as error:
                execution.submit(
                    request, lambda *_args: None, detached=False,
                    follow_options=dict(stdout_offset=0, stderr_offset=0, stdout_path=None, stderr_path=None),
                )
            assert str(missing) in str(error.value)
            assert stale.read_text() == "previous result"
        finally:
            run_on_client_loop_sync(execution.close)

    exercise()


@pytest.mark.parametrize("use_mpi", [False, True])
def test_supervised_missing_program_never_starts_supervisor(monkeypatch, tmp_path, use_mpi):
    def unexpected_launch(*_args, **_kwargs):
        pytest.fail("A missing MPI payload must be rejected before supervisor launch")

    monkeypatch.setattr(subprocess, "Popen", unexpected_launch)
    request = mpi_request(tmp_path, tmp_path / "embscfMPI")
    if not use_mpi:
        request.update(argv=[str(tmp_path / "embscf")], mpi_argv=None)
    with pytest.raises(SubmissionNotStarted, match="Executable not found"):
        SupervisedBackend.submit(request)


@pytest.mark.skipif(os.name != "posix", reason="POSIX PATH and executable permissions")
def test_path_search_distinguishes_unrunnable_from_missing_and_tries_later_entries(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    blocked = first / "program"
    blocked.write_text("not executable")
    blocked.chmod(0o644)
    executable = second / "program"
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join(("first", "second", "first")))

    validate_executable("program", directory=tmp_path)
    executable.unlink()
    with pytest.raises(PermissionError, match="not runnable"):
        validate_executable("program", directory=tmp_path)
    blocked.unlink()
    with pytest.raises(FileNotFoundError, match="Executable not found"):
        validate_executable("program", directory=tmp_path)
