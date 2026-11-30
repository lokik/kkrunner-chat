"""The one-source native services must run without an installed kkrunner."""

import asyncio
import json
import os
import subprocess
import sys

import pytest

from kkrunner.backends.support.process import prepare_mpi
from kkrunner.client import ExecutionClient
from kkrunner.targets.contracts import Operation
from kkrunner.targets.implementations.ssh.rpc import operation_command
from kkrunner.targets.rpc import operation_result
from kkrunner.files.availability import prepare_target_outputs
from kkrunner.files.queries import query_files
from kkrunner.support.decorators import portable


def _operation_script(function):
    """Exercise the actual transported JSON operation, not a legacy wrapper."""
    return operation_command(Operation.standalone(function), python=(sys.executable,))[-1]


def _isolated(script, *, input=None, args=()):
    return subprocess.run(
        (sys.executable, "-I", "-c", script, *args), input=input,
        capture_output=True, text=True, check=True,
    ).stdout


def test_native_backend_does_not_construct_client_session(tmp_path):
    from kkrunner.backends import DirectBackend
    assert not hasattr(DirectBackend, "create_job")
    assert not hasattr(DirectBackend, "create_run_parts")
    endpoint = ExecutionClient(DirectBackend)
    assert endpoint.backend.implementation is DirectBackend


def test_portable_file_query_matches_native_batch(tmp_path):
    target = tmp_path / "data.txt"
    from hashlib import sha256
    from kkrunner.files.versions import file_digest

    payload = b"some data" * 150_000
    target.write_bytes(payload)
    missing = tmp_path / "absent"
    paths = [str(target), str(missing)]
    assert file_digest(target) == sha256(payload).hexdigest()
    assert file_digest(missing, missing_ok=True) is None
    with pytest.raises(FileNotFoundError):
        file_digest(missing)
    kwargs = {"root": str(tmp_path), "digest": True}
    native = query_files(paths, **kwargs)
    assert native[0]["digest"] == file_digest(target)
    assert native[1]["status"] == "missing"
    isolated = _isolated(
        _operation_script(query_files),
        input=json.dumps({"args": [paths], "kwargs": kwargs}),
    )
    assert operation_result(isolated) == native


def test_portable_file_query_rejects_escaping_symlink(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "outside").symlink_to(tmp_path / "elsewhere")
    (tmp_path / "elsewhere").write_text("secret")
    payload = json.dumps({"args": [["outside"]], "kwargs": {"root": str(root)}})
    result = subprocess.run(
        (sys.executable, "-I", "-c", _operation_script(query_files)),
        input=payload, text=True, capture_output=True,
    )
    assert result.returncode == 0
    with pytest.raises(ValueError, match="outside source root"):
        operation_result(result.stdout)


def test_portable_mpi_preparation_matches_local_execution(tmp_path):
    # The explicit executable exists on both sides; no installed MPI is needed.
    request = {
        "argv": [sys.executable], "mpi_argv": [sys.executable, "input.inp"],
        "directory": str(tmp_path),
        "mpi": {"required": True, "launcher": [sys.executable, "--bind"], "process_count": 3},
    }
    native = prepare_mpi(request)
    isolated = _isolated(
        _operation_script(prepare_mpi),
        input=json.dumps({"args": [request], "kwargs": {}}),
    )
    assert native["request"]["argv"] == [sys.executable, "--bind", "-np", "3", *request["mpi_argv"]]
    assert operation_result(isolated) == native


def test_portable_output_cleanup_preserves_wildcard_cache(tmp_path):
    cache, stale = tmp_path / "saved.pot", tmp_path / "stale.pot"
    cache.write_text("saved")
    stale.write_text("stale")
    request = {
        "output_file": None,
        "protected_patterns": [str(tmp_path / "saved*.pot")],
        "output_declarations": [[str(tmp_path / "*.pot"), "pattern"]],
    }
    payload = json.dumps({"args": [request], "kwargs": {}})
    assert operation_result(_isolated(_operation_script(prepare_target_outputs), input=payload)) is None
    assert cache.read_text() == "saved"
    assert not stale.exists()


def test_remote_function_requires_portable_marker():
    def nested():
        return 1
    with pytest.raises(TypeError, match="@portable"):
        _operation_script(nested)

@portable
async def async_binary_operation(*, stream):
    return None


@pytest.mark.parametrize("direction", ("input", "output"))
def test_binary_bootstrap_requires_synchronous_native_operation(direction):
    command = operation_command(
        Operation.standalone(async_binary_operation), python=(sys.executable, "-I", "-S"),
        stream=direction,
    )
    result = subprocess.run(
        command, input=json.dumps({"args": [], "kwargs": {}}) + "\n",
        text=True, capture_output=True,
    )
    assert result.returncode != 0
    assert "Native operation must be synchronous" in result.stderr
    assert "was never awaited" not in result.stderr


@pytest.mark.parametrize("mode", ("json", "framed", "input", "output"))
def test_remote_bootstraps_are_source_only_and_compile(mode):
    """Target bootstrap modules must not be imported by the remote script."""
    from kkrunner.targets.implementations.ssh import bootstrap, rpc

    implementation = {
        "json": bootstrap._json_call,
        "framed": bootstrap._framed_call,
        "input": bootstrap._stream_call,
        "output": bootstrap._stream_call,
    }[mode]
    assert implementation.__module__ == "kkrunner.targets.implementations.ssh.bootstrap"
    assert implementation.__kkrunner_portable__ is True

    command = rpc.operation_command(
        Operation.standalone(query_files),
        python=(sys.executable,),
        framed="execute" if mode == "framed" else None,
        stream=mode if mode in ("input", "output") else None,
    )
    script = command[-1]
    from kkrunner.targets.implementations.ssh.source import portable_bundle
    symbol, _ = portable_bundle(implementation)
    assert f"def {symbol}(" in script
    assert "from kkrunner." not in script
    if mode == "framed":
        from kkrunner.remote.stream import stream_protocol
        symbol, _ = portable_bundle(stream_protocol)
        assert f"def {symbol}(" in script
    compile(script, f"<remote {mode}>", "exec")


@pytest.mark.parametrize("state, code, phase, message, pending, file_error", [
    ("running", None, None, None, False, None),
    ("failed", 7, "execution", "exit 7", False, None),
    ("finished", None, None, "exit status unavailable", True, None),
    ("finished", 0, None, None, False, "output unavailable"),
])
def test_portable_status_encoder_matches_native_enum_reply(state, code, phase, message, pending, file_error):
    from kkrunner.backends.support.messages import status_reply
    from kkrunner.execution import FailurePhase, RunState

    kwargs = dict(failure_phase=phase, error=message, output_pending=pending, file_error=file_error)
    expected = status_reply(
        RunState(state), code, **dict(kwargs, failure_phase=None if phase is None else FailurePhase(phase)),
    )
    command = operation_command(
        Operation.standalone(status_reply), python=(sys.executable, "-I", "-S"),
    )
    result = subprocess.run(
        command, input=json.dumps({"args": [state, code], "kwargs": kwargs}),
        text=True, capture_output=True, check=True,
    )
    assert operation_result(result.stdout) == expected
    assert status_reply(state, code, **kwargs) == expected
