"""Keep process-local SSH sessions isolated between tests."""

import pytest

from kkrunner.targets.implementations.ssh.sessions import _close_all


@pytest.fixture(autouse=True)
def isolated_ssh_sessions():
    try:
        yield
    finally:
        _close_all()


@pytest.fixture(autouse=True)
def loopback_batch_transfers(monkeypatch):
    """Policy tests substitute file-layer transfers only for explicit loopback doubles."""
    from kkrunner.files import transport
    from .transfer_helpers import LoopbackFileTransfer

    def substitute(operation):
        async def transfer(target, *args, **kwargs):
            if isinstance(target, LoopbackFileTransfer):
                return await getattr(target, operation.__name__)(*args, **kwargs)
            return await operation(target, *args, **kwargs)
        return transfer

    for name in ("put_files", "get_files"):
        monkeypatch.setattr(transport, name, substitute(getattr(transport, name)))


@pytest.fixture(scope="session")
def docker_execution_image():
    import shutil
    import subprocess
    from pathlib import Path
    from types import SimpleNamespace

    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("Docker is required for scheduler integration")
    root = Path(__file__).resolve().parents[1]
    name = "kkrunner-execution-test"
    subprocess.run([docker, "build", "-f", str(root / "tests/docker/Dockerfile"), "-t", name, str(root)], check=True)
    return SimpleNamespace(docker=docker, repository=root, image=name)
