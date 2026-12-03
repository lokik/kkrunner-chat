"""Keep process-local SSH sessions isolated between tests."""

import pytest

from kkrunner.targets.implementations.ssh.sessions import _close_all


@pytest.fixture(autouse=True)
def isolated_ssh_sessions():
    try:
        yield
    finally:
        _close_all()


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


@pytest.fixture
def supervisor_spec(tmp_path, monkeypatch):
    import sys

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))

    def make(initial_fd=None, *, detached=True, argv=None, **options):
        return {
            "argv": argv or [sys.executable, "-c", "import time; time.sleep(20)"],
            "directory": str(tmp_path),
            "channels": {"out": str(tmp_path / "stdout"), "err": str(tmp_path / "stderr")},
            "receipt_id": "a" * 32,
            "initial_follower_fd": initial_fd,
            "initial_output": initial_fd is None,
            "detached": detached,
            **options,
        }
    return make


@pytest.fixture(params=["disk", "memory"])
def store(request, tmp_path):
    from kkrunner import RunStore, MemoryRunStore
    return RunStore(tmp_path / "runs") if request.param == "disk" else MemoryRunStore()
