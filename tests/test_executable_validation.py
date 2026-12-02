"""Missing MPI payloads must fail before an MPI launcher obscures the error."""

import os
import subprocess
import sys

import pytest

from kkrunner.backends import SupervisedBackend
from kkrunner.backends.contracts import SubmissionNotStarted
from kkrunner.backends.support.process import validate_executable


@pytest.mark.skipif(os.name != "posix", reason="POSIX supervisor and executable permissions")
@pytest.mark.parametrize("missing_part", ["serial", "payload", "launcher", "permission"])
def test_supervised_invalid_executable_is_rejected_before_launch_and_cleanup(tmp_path, monkeypatch, missing_part):
    missing = tmp_path / "missing"
    stale = tmp_path / "previous"
    stale.touch()
    argv = [sys.executable]
    request = {
        "argv": argv, "mpi_argv": [str(missing)], "mpi_uses_stdin": True,
        "directory": str(tmp_path), "detached": True,
        "mpi": {"required": True, "launcher": argv},
        "output_declarations": [[str(stale), "file"]],
    }
    if missing_part == "serial":
        request.update(argv=[str(missing)], mpi_argv=None)
    elif missing_part == "launcher":
        request.update(mpi_argv=argv, mpi={"required": True, "launcher": [str(missing)]})
    elif missing_part == "permission":
        missing.write_text("not executable")
        missing.chmod(0o644)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("Invalid executable must not start a supervisor"))
    error_type = PermissionError if missing_part == "permission" else FileNotFoundError
    with pytest.raises(SubmissionNotStarted, match="not runnable" if missing_part == "permission" else "Executable not found") as error:
        SupervisedBackend.submit(request)
    assert isinstance(error.value.__cause__, error_type)
    assert error.value.__cause__.filename == str(missing)
    assert str(tmp_path) in str(error.value)
    assert stale.exists()


@pytest.mark.parametrize("relative", ["./program", "bin/program", "program"])
def test_relative_executable_uses_target_cwd_and_path(monkeypatch, tmp_path, relative):
    target = tmp_path / relative
    target.parent.mkdir(exist_ok=True)
    target.write_text("#!/bin/sh\nexit 0\n")
    target.chmod(0o755)
    if relative == "program":
        monkeypatch.setenv("PATH", str(tmp_path / "elsewhere"))
        with pytest.raises(FileNotFoundError, match="Executable not found"):
            validate_executable(relative, directory=tmp_path)
    monkeypatch.setenv("PATH", ".")
    validate_executable(relative, directory=tmp_path)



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
