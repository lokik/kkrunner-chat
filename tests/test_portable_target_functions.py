"""The one-source native services must run without an installed kkrunner."""

import json
import subprocess
import sys

import pytest

from kkrunner.backends.support.process import prepare_mpi
from kkrunner.targets.contracts import Operation
from kkrunner.targets.implementations.ssh.rpc import operation_command
from tests.transfer_helpers import LoopbackSshTransport
from kkrunner.files.availability import prepare_target_outputs
from kkrunner.files.queries import discover_members, query_files
from kkrunner.support.decorators import portable


def test_portable_file_query_matches_native_batch(tmp_path):
    target = tmp_path / "data.txt"
    from hashlib import sha256
    from kkrunner.files.versions import FileVersion, file_digest
    from kkrunner.files.transport import query_target_files
    from kkrunner.targets import LocalTarget

    payload = b"some data" * 150_000
    target.write_bytes(payload)
    missing = tmp_path / "absent"
    paths = [str(target), str(missing)]
    expected = sha256(payload).hexdigest()
    assert file_digest(target) == file_digest(target, missing_ok=True) == expected
    assert FileVersion.capture(target, require_digest=True).digest == expected
    assert file_digest(missing, missing_ok=True) is None
    with pytest.raises(FileNotFoundError):
        file_digest(missing)
    kwargs = {"digest": True}
    native = query_files(paths, **kwargs)
    assert native[str(target)]["digest"] == expected
    assert query_target_files(LocalTarget(), paths, digest=True)[str(target)]["digest"] == expected
    assert native[str(missing)]["status"] == "missing"
    target = LoopbackSshTransport(isolated=True)
    assert target.call(Operation.standalone(query_files), paths, **kwargs) == native


def test_portable_discovery_preserves_glob_semantics_and_confinement(tmp_path):
    root = tmp_path / "root"
    for name in ("shown/one.dat", "shown/.private.dat", ".hidden/other.dat",
                 "shown/.hidden/deep.dat", "shown/nested/two.dat", "shown/nested/.another.dat"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    args = [(pattern, "pattern") for pattern in (
        "**/*.dat", "shown/**/*.dat", "**/.*.dat", "**/.hidden/*.dat",
        ".hidden/*.dat", "shown/one.dat",
    )]
    target = LoopbackSshTransport(isolated=True)
    operation = Operation.standalone(discover_members)
    local = discover_members(args, root=root)
    remote = target.call(operation, args, root=str(root))
    assert [list(map(tuple, group)) for group in remote] == local
    (root / "outside").symlink_to(tmp_path / "elsewhere")
    (tmp_path / "elsewhere").write_text("secret")
    with pytest.raises(ValueError, match="outside source root"):
        target.call(operation, [["outside", "file"]], root=str(root))


def test_portable_mpi_preparation_matches_local_execution(tmp_path):
    # The explicit executable exists on both sides; no installed MPI is needed.
    request = {
        "argv": [sys.executable], "mpi_argv": [sys.executable, "input.inp"],
        "mpi_uses_stdin": True,
        "directory": str(tmp_path),
        "mpi": {"required": True, "launcher": [sys.executable, "--bind"], "process_count": 3},
    }
    native = prepare_mpi(request)
    isolated = LoopbackSshTransport(isolated=True).call(Operation.standalone(prepare_mpi), request)
    assert native == ([sys.executable, "--bind", "-np", "3", *request["mpi_argv"]], True, None)
    assert isolated == list(native)


def test_portable_output_cleanup_preserves_wildcard_cache(tmp_path):
    cache, stale = tmp_path / "saved.pot", tmp_path / "stale.pot"
    cache.write_text("saved")
    stale.write_text("stale")
    request = {
        "output_file": None,
        "protected_declarations": [[str(tmp_path / "saved*.pot"), "pattern"]],
        "output_declarations": [[str(tmp_path / "*.pot"), "pattern"]],
    }
    assert LoopbackSshTransport(isolated=True).call(Operation.standalone(prepare_target_outputs), request) is None
    assert cache.read_text() == "saved"
    assert not stale.exists()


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
    assert LoopbackSshTransport(isolated=True).call(
        Operation.standalone(status_reply), state, code, **kwargs,
    ) == expected
    assert status_reply(state, code, **kwargs) == expected
