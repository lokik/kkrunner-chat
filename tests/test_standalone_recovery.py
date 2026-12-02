"""Behavioral contracts introduced by the extraction, without application imports."""

from tests._helpers import execution_configuration, configured_run



from kkrunner import RunFileState

from kkrunner.files import FileMapping
import subprocess
import sys
from pathlib import Path


import pytest

from kkrunner import ExecutionSpec, RunState, RunStore
from kkrunner.backends import SupervisedBackend
from kkrunner.runs.manager import RunManager
from kkrunner.runs.processing import ProcessingPending


def test_processing_survives_client_restart_and_owner_process_death(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    manager = RunManager(RunStore(tmp_path / "runs"))
    run = configured_run(execution_configuration(SupervisedBackend),
        ExecutionSpec.from_declarations(
            (sys.executable, "-c", "print(42)"), directory=tmp_path, output_file="stdout.txt"),
        tracked=manager, processing_required=True,
    )
    with pytest.raises(ProcessingPending):
        run.run()
    ready = manager.store.get(run.id)
    assert ready.file_state == RunFileState.READY
    run.close()
    assert (tmp_path / "stdout.txt").read_text() == "42\n"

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
    assert other.retry_postprocessing(ready, lambda outcome: int(Path(outcome.output_file).read_text())) == 42
    completed = other.store.get(ready.id)
    assert completed.state == RunState.FINISHED and completed.file_state == RunFileState.POSTPROCESSED
    assert completed.files == ready.files
    assert other.refresh((interrupted,)) == (completed,)
    assert (tmp_path / "stdout.txt").read_text() == "42\n"


def test_local_observation_detaches_without_stopping_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    manager = RunManager(RunStore(tmp_path / "runs"))
    run = configured_run(execution_configuration(SupervisedBackend), 
        ExecutionSpec.from_declarations(
            [sys.executable, "-c", "import time; time.sleep(.4); print(42)"],directory=tmp_path, output_file=tmp_path / "stdout.txt"), tracked=manager,
    )
    run.submit()
    identity = run.backend_id
    run.stop_observation()
    run.wait()
    assert manager.store.get(run.id).state == RunState.UNKNOWN
    other = RunManager(RunStore(manager.store.directory))

    def unexpected_status(*args, **kwargs):
        pytest.fail("Reattachment and successful follow do not require a separate status query")

    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", unexpected_status)
    attached = other.attach(run.id)
    assert attached.state == RunState.UNKNOWN
    assert attached.wait().return_code == 0
    assert attached.backend_id == identity
    assert other.store.get(run.id).state == RunState.FINISHED


def test_failed_download_can_resume_without_job(tmp_path, monkeypatch):
    from kkrunner.runs import FailurePhase
    from kkrunner.backends import SupervisedBackend
    from kkrunner.targets import SshTarget

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()

    # Use a reconstructable, supported SSH transport even though the test
    # executes its remote shell locally. Custom transport subclasses cannot be
    # reattached from durable RunRecords.
    ssh_stub = tmp_path / "ssh-loopback"
    ssh_stub.write_text('#!/bin/sh\nshift\nexec /bin/sh -c "$1"\n')
    ssh_stub.chmod(0o755)
    transport = SshTarget(host="loopback", ssh=str(ssh_stub), python_command=(sys.executable,))
    from kkrunner.files import transport as file_transport

    original_get_files = file_transport.get_files
    fail_download = True

    def get_files(target, files, *args, **kwargs):
        files = tuple(files)
        if fail_download and any(str(source).endswith("answer.txt") for source, _, _ in files):
            raise OSError("interrupted download")
        return original_get_files(target, files, *args, **kwargs)

    monkeypatch.setattr(file_transport, "get_files", get_files)
    executor = execution_configuration(SupervisedBackend, target=transport)
    manager = RunManager(RunStore(tmp_path / "runs"))
    run = configured_run(executor, 
        ExecutionSpec.from_declarations(
            [sys.executable, "-c", "from pathlib import Path; Path('answer.txt').write_text('42'); print('done')"],
            directory=local,
            output_file=local / "stdout",
            output_files=(local / "answer.txt",),
            mapping=FileMapping(local_root=local, remote_root=remote),
        ), tracked=manager,
    )
    with pytest.raises(OSError, match="interrupted download"):
        run.run()
    failed = manager.store.get(run.id)
    assert failed.state == RunState.FINISHED
    assert failed.file_failure_phase == FailurePhase.DOWNLOAD
    assert failed.return_code == 0
    fail_download = False
    def unexpected_job(*args, **kwargs):
        pytest.fail("File collection must not construct a native execution binding")

    from kkrunner import Run
    monkeypatch.setattr(Run, "__init__", unexpected_job)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", unexpected_job)
    completed = manager.collect_files(failed)
    assert completed.return_code == 0
    assert completed.file_state == RunFileState.DONE
    assert manager.store.get(run.id).state == RunState.FINISHED
    assert (local / "answer.txt").read_text() == "42"

