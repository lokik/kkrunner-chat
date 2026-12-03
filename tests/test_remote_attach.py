from tests._helpers import wait_until
from tests._helpers import named_outputs
from tests._helpers import execution_configuration, configured_run
from kkrunner.client.backend_execution import status_executions

from kkrunner.backends.contracts import decode_reply
from dataclasses import replace
import sys
import time
from pathlib import Path

import pytest

from kkrunner import Run, RunFileState
from kkrunner.backends import SupervisedBackend
from kkrunner.targets import SshTarget
from kkrunner.files import FileMapping, FileManifest
from kkrunner.runs.base import ExecutionSpec, RunState
from kkrunner.runs.records import RunRecord


@pytest.fixture(autouse=True)
def loopback_ssh(monkeypatch):
    # Use a persistable SSH transport while exercising its wire commands locally.
    def command(self, argv, cwd=None):
        assert cwd is None
        return tuple(argv)

    monkeypatch.setattr(SshTarget, "_command", command)


def _executor(*, backend=SupervisedBackend):
    return execution_configuration(backend, target=SshTarget("loopback", python_command=(sys.executable,)))



@pytest.mark.parametrize("attach_after_exit", [False, True])
def test_remote_attach_replays_output_and_restores_stage_out(tmp_path, monkeypatch, attach_after_exit):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    local_root, remote_root = tmp_path / "local", tmp_path / "remote"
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
        "while not pathlib.Path('release').exists(): time.sleep(.01)\n"
        "pathlib.Path('generated.dat').write_text('generated')\n"
        "print('done')\n"
    )
    spec = ExecutionSpec.from_declarations((sys.executable, "-c", command),
        output_file=output_file, error_file=error_file, directory=str(workdir),
        output_files=(generated,), mapping=FileMapping(local_root, remote_root),
    )
    original = configured_run(_executor(), spec, tracked=False, detached=True,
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
                release.touch()
                def confirmed():
                    (_, status), = status_executions(run.execution)
                    return status if status.state.is_terminal and not status.output_pending else None
                status = wait_until(confirmed, timeout=10, message="Remote execution did not publish completion")
                assert status.state == RunState.FINISHED and status.return_code == 0
            else:
                original_result = pool.submit(original.run)
                assert original_ready.wait(5)
                wait_until(lambda: original.state == RunState.RUNNING, message="Remote run did not reach running")
                run = original.record
                (_, status), = status_executions(run.execution)

            assert run.execution.backend_id is not None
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
                assert attached_ready.wait(5)
                assert output_file.read_bytes() == b"old local output"
                assert not error_file.exists()
                assert (release.parent / "run.out").read_bytes() == b"ready\n"
                original.stop_observation()
                original_result.result(timeout=5)
                assert original.state == RunState.UNKNOWN
                assert output_file.read_bytes() == b"old local output"
                assert not error_file.exists()
        finally:
            release.parent.mkdir(parents=True, exist_ok=True)
            release.touch()
        result = attached_result.result(timeout=10)

    assert attached.backend_id == run.execution.backend_id
    assert attached.state == RunState.FINISHED and result.return_code == 0
    assert "".join(text for text, kind in seen if kind == "out") == "ready\ndone\n"
    assert result.output_file == str(output_file) and output_file.read_bytes() == b"ready\ndone\n"
    assert result.error_file == str(error_file) and error_file.read_bytes() == b""
    assert generated.read_text() == "generated"
    (_, status), = status_executions(run.execution)
    assert status.state == RunState.UNKNOWN


