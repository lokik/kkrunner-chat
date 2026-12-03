"""SSH reattachment with the wire protocol locally and a real isolated target."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import os
import subprocess
import sys
import time
from threading import Event

import pytest

from kkrunner import Run, RunManager, RunStore, ExecutionSpec, RunState
from kkrunner.backends import SupervisedBackend
from kkrunner.client.backend_execution import status_executions
from kkrunner.files import FileMapping
from kkrunner.targets import SshTarget
from tests._helpers import wait_until, execution_configuration, configured_run


@pytest.fixture
def ssh_environment(request, tmp_path, monkeypatch, mode):
    if mode != "docker":
        monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
        from .transfer_helpers import loopback_command
        monkeypatch.setattr(SshTarget, "_command", staticmethod(loopback_command))
        yield SshTarget("loopback", python_command=(sys.executable,)), tmp_path / "remote"
        return
    image = request.getfixturevalue("docker_execution_image")
    key = tmp_path / "test-key"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
    container = subprocess.check_output(
        [
            image.docker,
            "create",
            "-p",
            "127.0.0.1::22",
            "-e",
            "KKRUNNER_TEST_SERVICES=ssh",
            image.image,
            "sleep",
            "180",
        ],
        text=True,
    ).strip()
    try:
        subprocess.run([image.docker, "cp", str(key) + ".pub", container + ":/authorized_keys"], check=True)
        subprocess.run([image.docker, "start", container], check=True, stdout=subprocess.DEVNULL)
        port = subprocess.check_output([image.docker, "port", container, "22/tcp"], text=True).strip().rsplit(":", 1)[1]
        options = (
            "-p",
            port,
            "-i",
            str(key),
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
        )
        command = ["ssh", *options, "tester@127.0.0.1", "true"]
        for _ in range(100):
            if subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
                break
            time.sleep(0.1)
        else:
            pytest.fail("SSH service did not become ready")
        # This assertion executes in the target's interpreter, not the client.
        subprocess.run(
            [
                "ssh",
                *options,
                "tester@127.0.0.1",
                "/opt/venv/bin/python",
                "-c",
                "\"import importlib.util; assert importlib.util.find_spec('ase') is None; "
                "assert importlib.util.find_spec('ase2sprkkr') is None; assert importlib.util.find_spec('kkrunner') is not None\"",
            ],
            check=True,
        )
        yield SshTarget("tester@127.0.0.1", options=options,
                        python_command=("/opt/venv/bin/python",)), Path("/home/tester/jobs")
    finally:
        subprocess.run([image.docker, "rm", "-f", container], check=True, stdout=subprocess.DEVNULL)


@pytest.mark.parametrize("mode", ["live", "terminal", pytest.param("docker", marks=pytest.mark.skipif(
    os.environ.get("KKRUNNER_RUN_DOCKER_TESTS") != "1", reason="Docker SSH integration is opt-in"))])
def test_remote_attach_replays_output_and_restores_stage_out(tmp_path, monkeypatch, mode, ssh_environment):
    target, remote_root = ssh_environment
    attach_after_exit = mode == "terminal"
    tracked = mode == "docker"
    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else False
    local_root = tmp_path / "local"
    workdir = local_root / "calculation"
    workdir.mkdir(parents=True)
    output_file, error_file = workdir / "run.out", workdir / "run.err"
    output_file.write_bytes(b"old local output")
    generated = workdir / "generated.dat"
    release = remote_root / "calculation" / "release"
    original_ready, attached_ready = Event(), Event()
    command = (
        "import pathlib,time\n"
        "print('ready', flush=True)\n"
        "deadline = time.monotonic() + 60\n"
        "while not pathlib.Path('release').exists():\n"
        "    if time.monotonic() >= deadline: raise TimeoutError('job not released')\n"
        "    time.sleep(.01)\n"
        "pathlib.Path('generated.dat').write_text('generated')\n"
        "print('done')\n"
    )
    spec = ExecutionSpec.from_declarations((target.python_command[0], "-c", command),
        output_file=output_file, error_file=error_file, directory=str(workdir),
        output_files=(generated,), mapping=FileMapping(local_root, remote_root),
    )
    original = configured_run(execution_configuration(SupervisedBackend, target=target), spec,
                              tracked=manager, detached=True,
                              output_listener=lambda text, kind: original_ready.set() if "ready" in text else None)
    seen = []
    def receive(text, kind):
        seen.append((text, kind))
        if "ready" in text:
            attached_ready.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            if attach_after_exit:
                original.submit()
                run = original.record
                target.run(("touch", str(release)))
                def confirmed():
                    (_, status), = status_executions(run.execution)
                    return status if status.state.is_terminal and not status.output_pending else None
                status = wait_until(confirmed, timeout=10, message="Remote execution did not publish completion")
                assert status.state == RunState.FINISHED and status.return_code == 0
            else:
                original_result = pool.submit(original.run)
                assert original_ready.wait(10)
                wait_until(lambda: original.state == RunState.RUNNING, message="Remote run did not reach running")
                run = original.record
                (_, status), = status_executions(run.execution)

            assert run.execution.backend_id is not None
            if tracked:
                original.stop_observation()
                original_result.result(timeout=10)
                run = manager.store.get(original.id)
                assert not run.state.is_terminal
                other = RunManager(RunStore(manager.store.directory))
                attached = other.attach(run.id, output_listener=receive)
            else:
                confirmed = run.update_native(status)
                attached = Run(record=confirmed, output_listener=receive)
            if attach_after_exit:
                from kkrunner.backends.config import BackendConfig
                from kkrunner.runs.observation import follow_record, record_facts, status_record

                monkeypatch.setattr("kkrunner.client.backend_execution.follow_native",
                                    lambda *a, **k: pytest.fail("Confirmed exit must not re-enter native observation"))
                retired = replace(confirmed, execution=replace(confirmed.execution,
                    backend=BackendConfig("removed-backend"), backend_id=None))
                observed = []
                with monkeypatch.context() as patch:
                    patch.setattr("kkrunner.client.backend_execution.status_executions",
                                  lambda *_: pytest.fail("Saved status requires no backend"))
                    assert status_record(retired) == record_facts(retired)
                    receiver = lambda data, kind: observed.append((data, kind))
                    assert follow_record(retired, receiver) == record_facts(retired)
                    assert not observed
                    assert follow_record(retired, receiver, from_start=True) == dict(record_facts(retired), output_drained=True)
                assert b"".join(data for data, kind in observed if kind == "out") == b"ready\ndone\n"
                assert output_file.read_bytes() == b"old local output"
            attached_result = pool.submit(attached.wait)
            if not attach_after_exit:
                assert attached_ready.wait(10)
                assert output_file.read_bytes() == b"old local output"
                assert not error_file.exists()
                assert target.run(("cat", str(release.parent / "run.out"))).stdout == b"ready\n"
                if not tracked:
                    original.stop_observation()
                    original_result.result(timeout=5)
                    assert original.state == RunState.UNKNOWN
                assert output_file.read_bytes() == b"old local output"
                assert not error_file.exists()
        finally:
            target.run(("mkdir", "-p", str(release.parent)))
            target.run(("touch", str(release)))
        result = attached_result.result(timeout=30 if tracked else 10)

    assert attached.backend_id == run.execution.backend_id
    assert attached.state == RunState.FINISHED and result.return_code == 0
    assert "".join(text for text, kind in seen if kind == "out") == "ready\ndone\n"
    assert result.output_file == str(output_file) and output_file.read_bytes() == b"ready\ndone\n"
    assert result.error_file == str(error_file) and error_file.read_bytes() == b""
    assert generated.read_text() == "generated"
    if tracked:
        assert other.store.get(run.id) == attached.record
    (_, status), = status_executions(run.execution)
    assert status.state == RunState.UNKNOWN


