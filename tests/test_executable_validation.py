"""Missing MPI payloads must fail before an MPI launcher obscures the error."""

import os

import pytest

from kkrunner.backends.support.process import validate_executable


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

    for name in ("program", "./second/program", "second/program"):
        validate_executable(name, directory=tmp_path)
    monkeypatch.setenv("PATH", "elsewhere")
    with pytest.raises(FileNotFoundError, match="Executable not found"):
        validate_executable("program", directory=tmp_path)
    validate_executable("./second/program", directory=tmp_path)
    monkeypatch.setenv("PATH", os.pathsep.join(("first", "second", "first")))
    executable.unlink()
    with pytest.raises(PermissionError, match="not runnable"):
        validate_executable("program", directory=tmp_path)
    blocked.unlink()
    with pytest.raises(FileNotFoundError, match="Executable not found"):
        validate_executable("program", directory=tmp_path)
