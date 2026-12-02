"""Cross-process tracked supervisor recovery and observer diagnostics."""

import sys
import time

import pytest

from kkrunner import RunState
from kkrunner.execution import ExecutionStatus
from kkrunner.targets import LocalTarget
from tests._helpers import drive_native, execution_configuration, native_run

pytestmark = pytest.mark.skipif(
    __import__("os").name != "posix", reason="The shared supervisor requires POSIX process groups and Unix sockets"
)


@pytest.fixture(autouse=True)
def private_backend_state(tmp_path, monkeypatch):
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "backend-state"))


def test_monitor_preserves_protocol_diagnostic_when_status_fails(monkeypatch):
    from kkrunner.remote.stream import StreamProtocolError

    job = native_run(client=execution_configuration("psij", target=LocalTarget()),
                     backend_id="opaque-target-id", initial_status=ExecutionStatus(RunState.RUNNING),
                     detached=True)
    calls = []

    async def follow(self, operation, identity, on_output, **options):
        assert identity == job.backend_id
        raise StreamProtocolError("Unknown stream protocol")

    def status(execution):
        calls.append(execution.backend_id)
        raise ValueError("status parsing failed")

    monkeypatch.setattr(LocalTarget, "follow", follow)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", status)
    drive_native(job)
    observed = job.record.observed_status()
    assert observed.failure_phase is None
    assert (observed.state, observed.return_code, observed.message) == (
        RunState.UNKNOWN, None, "Unknown stream protocol")
    assert calls == ["opaque-target-id"]


@pytest.mark.parametrize("exit_mode", ["normal", "abrupt", "observer_crash", "kill_detached", "kill_attached"])
def test_new_client_process_reopens_store_and_reconnects_to_running_calculation(tmp_path, exit_mode):
    import signal
    import subprocess

    submit = """
import os, sys
from pathlib import Path
from kkrunner import ExecutionSpec, Run, RunManager, RunStore
root, mode = Path(sys.argv[1]), sys.argv[2]
manager = RunManager(RunStore(root / 'runs'))
command = '''
import time
from pathlib import Path
print('started', flush=True)
deadline = time.monotonic() + 40
while not Path('resume').exists():
    if time.monotonic() > deadline:
        raise SystemExit(99)
    time.sleep(0.01)
Path('answer.txt').write_text('42')
print('finished')
'''
run = Run.create(
    ExecutionSpec.from_declarations([sys.executable, '-u', '-c', command],
                                    directory=root, output_file='run.out',
                                    output_files=(root / 'answer.txt',)),
    backend='kkrunner', tracked=manager, detached=mode != "kill_attached",
)
(root / 'run-id').write_text(run.id)
if mode in ('observer_crash', 'kill_detached', 'kill_attached'):
    def ready(text, kind):
        if 'started' in text:
            (root / 'observing').touch()
            if mode == 'observer_crash':
                os._exit(17)
    run.add_output_listener(ready)
    run.run()
else:
    run.submit()
    if mode == 'abrupt':
        os._exit(0)
"""
    reconnect = """
import sys, time
from pathlib import Path
from kkrunner import RunManager, RunState, RunStore
from kkrunner.backends import SupervisedBackend
root, mode = Path(sys.argv[1]), sys.argv[2]
manager = RunManager(RunStore(root / 'runs'))
record = manager.store.get((root / 'run-id').read_text())
assert record.execution.backend_id is not None
if mode == 'kill_attached':
    deadline = time.monotonic() + 10
    while True:
        facts, = SupervisedBackend.status([record.execution.backend_id])
        if facts['state'] in ('finished', 'cancelled', 'failed') and not facts.get('output_pending'):
            break
        assert time.monotonic() < deadline, facts
        time.sleep(.02)
    assert facts['state'] == 'cancelled' and facts['return_code'] != 0
    assert facts['error'] is None
    assert not (root / 'answer.txt').exists()
    assert manager.refresh([record])[0].state == RunState.CANCELLED
    sys.exit(0)
assert manager.refresh([record])[0].state == RunState.RUNNING
run = manager.attach(record.id)
(root / 'resume').touch()
assert run.wait().return_code == 0
completed = manager.store.get(record.id)
assert completed.state == RunState.FINISHED
assert completed.execution.backend_id == record.execution.backend_id
assert completed.files.outputs.captured_at is not None
assert (root / 'run.out').read_text().splitlines() == ['started', 'finished']
assert (root / 'answer.txt').read_text() == '42'
"""
    try:
        with subprocess.Popen([sys.executable, "-c", submit, str(tmp_path), exit_mode],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as submitted:
            try:
                if exit_mode.startswith("kill_"):
                    deadline = time.monotonic() + 10
                    while not (tmp_path / "observing").exists():
                        assert submitted.poll() is None and time.monotonic() < deadline
                        time.sleep(.02)
                    submitted.kill()
                _, error = submitted.communicate(timeout=20)
                expected = -signal.SIGKILL if exit_mode.startswith("kill_") else 17 if exit_mode == "observer_crash" else 0
                assert submitted.returncode == expected, error
            finally:
                if submitted.poll() is None:
                    submitted.kill()
                    submitted.wait(timeout=5)
        from kkrunner.runs.records import validate_run_id
        validate_run_id((tmp_path / "run-id").read_text())
        subprocess.run([sys.executable, "-c", reconnect, str(tmp_path), exit_mode], check=True, timeout=25)
    finally:
        (tmp_path / "resume").touch()
