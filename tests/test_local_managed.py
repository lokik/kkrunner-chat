"""Cross-process tracked supervisor recovery and observer diagnostics."""

import os
import sys
import time

import pytest

_supervised = pytest.mark.skipif(
    os.name != "posix", reason="The shared supervisor requires POSIX process groups and Unix sockets"
)


@pytest.fixture(autouse=True)
def private_backend_state(tmp_path, monkeypatch):
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "backend-state"))


_SUBMIT = """
import gc, os, sys, time
from pathlib import Path
from kkrunner import ExecutionSpec, Run, RunManager, RunStore
from kkrunner.runs import DuplicateSubmissionError
root, mode, command = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
concurrent = mode == "concurrent"
name, output = sys.argv[4:] if concurrent else ("run", "run.out")
manager = False if mode == "direct" else RunManager(RunStore(root / 'runs'))
run = Run.create(
    ExecutionSpec.from_declarations([sys.executable, '-u', '-c', command],
                                    directory=root / 'work' if concurrent else root, output_file=output,
                                    output_files=() if concurrent else (root / 'answer.txt',)),
    backend='direct' if mode == "direct" else 'kkrunner', tracked=manager, detached=mode != "kill_attached",
    processing_required=mode == "normal",
    metadata={"test": {"task": "SCF" if name == "two" else "DOS", "dataset": "case"}} if concurrent else None,
)
if concurrent:
    (root / ("ready-" + name)).touch()
    deadline = time.monotonic() + 20
    while not (root / "start").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("not started")
        time.sleep(.05)
    decision = root / ("decision-" + name)
    try:
        run.submit()
    except DuplicateSubmissionError as exc:
        assert run.record.state.value == "new"
        decision.write_text("conflict " + exc.conflicts[0].id)
    else:
        decision.write_text("accepted " + run.id)
        assert run.wait().return_code == 0
    sys.exit(0)
if manager:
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
    if mode == "direct":
        del run
        gc.collect()
"""


@pytest.mark.parametrize("exit_mode", [
    *(pytest.param(mode, marks=_supervised) for mode in ("normal", "abrupt", "observer_crash", "kill_detached", "kill_attached")),
    "direct", pytest.param("raw_direct", marks=pytest.mark.skipif(os.name != "posix", reason="POSIX worker termination")),
])
def test_new_client_process_reopens_store_and_reconnects_to_running_calculation(tmp_path, monkeypatch, exit_mode):
    import signal
    import subprocess
    from tests._helpers import wait_until

    direct = exit_mode in ("direct", "raw_direct")
    command = """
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
"""
    reconnect = """
import sys, time
from pathlib import Path
from kkrunner import RunManager, RunState, RunStore, RunFileState, ProcessingPending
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
if mode == "normal":
    try:
        run.wait()
    except ProcessingPending:
        assert run.file_state == RunFileState.READY
    else:
        raise AssertionError("A required processor has not been supplied")
else:
    assert run.wait().return_code == 0
completed = manager.store.get(record.id)
assert completed.state == RunState.FINISHED
assert completed.execution.backend_id == record.execution.backend_id
assert completed.files.outputs.captured_at is not None
assert (root / 'run.out').read_text().splitlines() == ['started', 'finished']
assert (root / 'answer.txt').read_text() == '42'
"""
    argv = [sys.executable, "-c", _SUBMIT, str(tmp_path), exit_mode, command]
    raw = exit_mode == "raw_direct"
    if raw:
        from kkrunner.backends import DirectBackend
        from kkrunner.targets.contracts import Operation
        from kkrunner.targets.implementations.ssh.rpc import live_payload, operation_command

        argv = operation_command(Operation.for_backend(DirectBackend, "stream"), python=(sys.executable,))
        request = dict(directory=str(tmp_path), argv=[sys.executable, "-u", "-c", command],
                       detached=True, output_file=str(tmp_path / "run.out"))
    try:
        with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as submitted:
            try:
                if raw:
                    submitted.stdin.write(live_payload((request,), {}))
                    submitted.stdin.flush()
                    output = tmp_path / "run.out"
                    wait_until(lambda: output.exists() and output.read_bytes() == b"started\n", timeout=10)
                    submitted.kill()
                elif exit_mode.startswith("kill_"):
                    deadline = time.monotonic() + 10
                    while not (tmp_path / "observing").exists():
                        assert submitted.poll() is None and time.monotonic() < deadline
                        time.sleep(.02)
                    submitted.kill()
                _, error = submitted.communicate(timeout=20)
                expected = -signal.SIGKILL if raw or exit_mode.startswith("kill_") else 17 if exit_mode == "observer_crash" else 0
                assert submitted.returncode == expected, error
            finally:
                if submitted.poll() is None:
                    submitted.kill()
                    submitted.wait(timeout=5)
        if direct:
            answer = tmp_path / "answer.txt"
            assert not answer.exists()
            (tmp_path / "resume").touch()
            wait_until(lambda: answer.exists() and answer.read_text() == "42", timeout=10)
            assert not (tmp_path / "runs").exists()
            return
        from kkrunner.runs.records import validate_run_id
        validate_run_id((tmp_path / "run-id").read_text())
        subprocess.run([sys.executable, "-c", reconnect, str(tmp_path), exit_mode], check=True, timeout=25)
        if exit_mode == "normal":
            recover_processing_after_owner_death(tmp_path, monkeypatch)
    finally:
        (tmp_path / "resume").touch()


def recover_processing_after_owner_death(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import subprocess
    from pathlib import Path
    from kkrunner import RunFileState, RunState, RunStore, RunManager, ProcessingPending

    manager = RunManager(RunStore(tmp_path / "runs"))
    ready = manager.store.get((tmp_path / "run-id").read_text())
    assert ready.file_state == RunFileState.READY
    script = """
import os, sys
from kkrunner import RunStore
from kkrunner.runs.manager import RunManager
def process(outcome):
    print("claimed", flush=True)
    sys.stdin.readline()
    os._exit(17)
RunManager(RunStore(sys.argv[1])).retry_postprocessing(sys.argv[2], process)
"""
    other = RunManager(RunStore(manager.store.directory))
    with subprocess.Popen([sys.executable, "-c", script, str(manager.store.directory), ready.id],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                reading = pool.submit(child.stdout.readline)
                try:
                    assert reading.result(timeout=10).strip() == "claimed"
                except BaseException:
                    child.kill()
                    raise
            interrupted = other.store.get(ready.id)
            assert interrupted.state == RunState.FINISHED
            assert interrupted.file_state == RunFileState.POSTPROCESSING
            assert interrupted.files == ready.files
            with pytest.raises(ProcessingPending):
                other.retry_postprocessing(ready.id, lambda _: pytest.fail("duplicate callback"))
            with monkeypatch.context() as patch:
                patch.setattr(ready.store, "get", lambda _: pytest.fail("An owned bound record needs no preliminary read"))
                with pytest.raises(ProcessingPending):
                    other.retry_postprocessing(ready, lambda _: pytest.fail("duplicate callback"))
            child.stdin.write("\n")
            child.stdin.flush()
            assert child.wait(timeout=10) == 17
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()

    def unexpected_backend(*args, **kwargs):
        pytest.fail("Prepared local files must not require an execution client")

    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", unexpected_backend)
    completed, result = other.retry_postprocessing(ready, lambda outcome: int((Path(outcome.output_file).parent / "answer.txt").read_text()))
    assert result == 42 and completed.state == RunState.FINISHED and completed.file_state == RunFileState.POSTPROCESSED
    assert completed.files == ready.files
    assert other.refresh((interrupted,)) == (completed,)
    assert (tmp_path / "run.out").read_text() == "started\nfinished\n"


@_supervised
def test_concurrent_client_processes_reserve_outputs_atomically(tmp_path):
    import subprocess
    from kkrunner import ExecutionSpec, Run, RunState, RunStore
    from kkrunner.backends import SupervisedBackend
    from kkrunner.runs.manager import RunManager
    (tmp_path / "work").mkdir()
    command = """
import time
from pathlib import Path
root = Path.cwd().parent
# The parent releases all independently submitted calculations together.
deadline = time.monotonic() + 60
while not (root / "release").exists():
    if time.monotonic() >= deadline: raise TimeoutError("not released")
    time.sleep(.05)
"""
    outputs = ("one.out", "one.out", "three.out")
    names = ("one", "two", "three")
    children = []

    def await_markers(prefix):
        deadline = time.monotonic() + 25
        while not all((tmp_path / (prefix + name)).exists() for name in names):
            assert all(child.poll() in (None, 0) for child in children)
            assert time.monotonic() < deadline, f"Missing {prefix} markers"
            time.sleep(.05)

    try:
        for name, output in zip(names, outputs):
            children.append(subprocess.Popen(
                [sys.executable, "-c", _SUBMIT, str(tmp_path), "concurrent", command + f"\nprint({name!r})", name, output],
            ))
        await_markers("ready-")
        (tmp_path / "start").touch()
        await_markers("decision-")
    finally:
        (tmp_path / "start").touch()
        (tmp_path / "release").touch()
        for child in children:
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)

    assert [child.returncode for child in children] == [0] * len(names)
    decisions = [(tmp_path / ("decision-" + name)).read_text().split() for name in names]
    accepted = {name: run_id for name, (status, run_id) in zip(names, decisions) if status == "accepted"}
    conflicts = [run_id for status, run_id in decisions if status == "conflict"]
    assert len(accepted) == 2 and "three" in accepted
    assert conflicts == [run_id for name, run_id in accepted.items() if name != "three"]
    store = RunStore(tmp_path / "runs")
    for name, output in zip(names, outputs):
        if name in accepted:
            assert store.get(accepted[name]).state == RunState.FINISHED
            assert (tmp_path / "work" / output).read_text().strip() == name
    # A completed calculation must release its namespace for a new job.
    manager = RunManager(store)
    retry = Run.create(ExecutionSpec.from_declarations((sys.executable, "-c", "print(42)"),directory=tmp_path / "work", output_file="one.out"),
                       backend=SupervisedBackend, tracked=manager)
    assert retry.run().return_code == 0
    assert (tmp_path / "work" / "one.out").read_text().strip() == "42"
