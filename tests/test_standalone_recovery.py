"""Behavioral contracts introduced by the extraction, without application imports."""

from tests._helpers import execution_configuration, configured_run



from kkrunner import RunFileState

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


