from kkrunner import ExecutionSpec, FilePlan, Run, RunState, RunStore
from kkrunner.backends import SupervisedBackend
from kkrunner.runs.manager import RunManager

import pytest

def test_submitting_record_contains_submission_key_before_backend_submit(tmp_path, monkeypatch):
    from kkrunner import Run
    from kkrunner.targets import LocalTarget

    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    run = Run.create(
        ExecutionSpec(("unused",), file_plan=FilePlan(directory=tmp_path, output_file="case.out")),
        backend=SupervisedBackend, tracked=manager, process_result=lambda outcome: outcome,
        metadata={"test": {"task": "DOS", "dataset": "case"}},
    )
    seen = []
    original = LocalTarget.call

    def call(target, operation, *args, **kwargs):
        if operation.method == "submit":
            request, = args
            record = store.get(run.id)
            assert request["submission_key"] == record.execution.submission_key
            assert request["submission_key"]
            seen.append(record)
            return {"remote_id": "job", "state": "queued"}
        if operation.method == "acknowledge_submission":
            return True
        return original(target, operation, *args, **kwargs)

    monkeypatch.setattr(LocalTarget, "call", call)
    run.submit()
    assert len(seen) == 1
    assert seen[0].state == RunState.SUBMITTING
    assert seen[0].metadata["test"]["task"] == "DOS"
    assert seen[0].metadata["test"]["dataset"] == "case"
    assert seen[0].execution.directory.local == str(tmp_path.resolve())
    saved = store.get(run.id)
    assert saved == run.record
    assert saved.state == RunState.QUEUED
    assert saved.execution.backend_id == "job"
    assert saved.finished_at is None
    assert saved.metadata == seen[0].metadata


@pytest.mark.parametrize("overlap", [True, False], ids=["same-output", "disjoint-outputs"])
def test_concurrent_client_processes_reserve_outputs_atomically(tmp_path, monkeypatch, overlap):
    import subprocess
    import sys
    import time

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "backend-state"))
    (tmp_path / "work").mkdir()
    script = """
import sys, time
from pathlib import Path
from kkrunner import ExecutionSpec, FilePlan, Run, RunStore
from kkrunner.backends import SupervisedBackend

from kkrunner.runs import DuplicateSubmissionError
from kkrunner.runs.manager import RunManager

root, name, output = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
overlap = sys.argv[4] == "True"
manager = RunManager(RunStore(root / "runs"))
run = Run.create(
    ExecutionSpec(
        (sys.executable, "-u", "-c",
         "import sys, time; from pathlib import Path\\n"
         "deadline = time.monotonic() + 60\\n"
         "while not Path(sys.argv[1]).exists():\\n"
         "    if time.monotonic() >= deadline: raise TimeoutError('not released')\\n"
         "    time.sleep(.05)\\n"
         "print(sys.argv[2])", str(root / "release"), name),
        file_plan=FilePlan(directory=root / "work", output_file=root / "work" / output),
    ),
    backend=SupervisedBackend, tracked=manager, detached=True,
    metadata={"test": {"task": "SCF" if overlap and name == "two" else "DOS", "dataset": "case"}},
)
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
"""
    outputs = ("one.out", "one.out" if overlap else "two.out")
    names = ("one", "two")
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
                [sys.executable, "-c", script, str(tmp_path), name, output, str(overlap)],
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

    assert [child.returncode for child in children] == [0, 0]
    decisions = [(tmp_path / ("decision-" + name)).read_text().split() for name in names]
    accepted = {name: run_id for name, (status, run_id) in zip(names, decisions) if status == "accepted"}
    conflicts = [run_id for status, run_id in decisions if status == "conflict"]
    assert len(accepted) == (1 if overlap else 2)
    assert conflicts == (list(accepted.values()) if overlap else [])
    store = RunStore(tmp_path / "runs")
    for name, output in zip(names, outputs):
        if name in accepted:
            assert store.get(accepted[name]).state == RunState.FINISHED
            assert (tmp_path / "work" / output).read_text().strip() == name
    if overlap:
        # A completed calculation must release its namespace for a new job.
        manager = RunManager(store)
        retry = Run.create(ExecutionSpec((sys.executable, "-c", "print(42)"),
                           file_plan=FilePlan(directory=tmp_path / "work", output_file="one.out")),
                           backend=SupervisedBackend, tracked=manager)
        assert retry.run().return_code == 0
        assert (tmp_path / "work" / "one.out").read_text().strip() == "42"
