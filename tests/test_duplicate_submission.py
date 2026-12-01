from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from tests._helpers import execution_configuration, configured_run

from kkrunner import FilePlan
from threading import Event
from types import SimpleNamespace

from tests._helpers import live_cancel, inject_native_operations

import pytest

from kkrunner.runs import DuplicateSubmissionError

from kkrunner.backends import SupervisedBackend
from kkrunner.execution import ExecutionStatus
from kkrunner import ExecutionSpec
from kkrunner.files import FileEntry, FileManifest, OutputFiles
from kkrunner import RunState, RunStore
from kkrunner.runs.manager import RunManager

class _Runner:

    def __init__(self):
        self.state = RunState.NEW
        self._done = Event()
        self.result = SimpleNamespace(return_code=None)
        self.exception = None

        self.failure_phase = None
        self.failure_message = None

    @property
    def return_code(self):
        return self.result.return_code

    def configure_observation(self, **observation):
        pass

    def status(self, backend_id):
        return ExecutionStatus(self.state, return_code=self.return_code)

    def submit(self, record, request, **options):
        self.state = RunState.QUEUED
        return "job", self.status("job"), None

    async def _observe(self, record, **options):
        assert self._done.is_set(), "The test must complete the native job before waiting"
        return self.status(record.execution.backend_id), None, None

    @live_cancel
    async def cancel(self, record):
        self.state = RunState.CANCELLED
        self._done.set()
        return self.status(record.execution.backend_id)

    def close(self):
        return None, None

    def finish(self):
        self.result.return_code = 0
        self.state = RunState.FINISHED
        self._done.set()

class _Executor:
    def __init__(self):
        self.__dict__.update(vars(execution_configuration(SupervisedBackend)))
        self.runners = []

    def acknowledge_submission(self, execution):
        pass

    def acknowledge(self, record):
        pass

    def create_run(self, spec, **kwargs):
        run = configured_run(self, spec, **kwargs)
        runner = _Runner()
        runner.spec = spec
        self.runners.append(runner)
        inject_native_operations(run, runner)
        return run

def _run(manager, executor, directory, *, task="DOS", dataset="case"):
    return executor.create_run(
        ExecutionSpec(
            argv=("unused",),
            file_plan=FilePlan(directory=str(directory), output_file=str(directory / f"{dataset}.out")),
        ), tracked=manager,
        process_result=lambda outcome: outcome,
        metadata={"test": {"task": str(task).upper(), "dataset": dataset}},
    )

def test_duplicate_task_and_dataset_is_rejected_across_managers(tmp_path):
    directory = tmp_path / "work"
    store_path = tmp_path / "runs"
    first_manager = RunManager(RunStore(store_path))
    second_manager = RunManager(RunStore(store_path))
    first = _run(first_manager, _Executor(), directory)
    second = _run(second_manager, _Executor(), directory)
    first.submit()
    with pytest.raises(DuplicateSubmissionError) as exc:
        second.submit()
    assert exc.value.conflicts[0].id == first.id
    assert second.record.state == RunState.NEW

def test_different_dataset_can_share_non_scf_directory(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    executor = _Executor()
    first = _run(manager, executor, tmp_path, dataset="one")
    second = _run(manager, executor, tmp_path, dataset="two")
    first.submit()
    second.submit()
    assert first.record.state == RunState.QUEUED
    assert second.record.state == RunState.QUEUED

def test_task_names_do_not_create_conflicts_with_disjoint_manifests(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    executor = _Executor()
    scf = _run(manager, executor, tmp_path, task="SCF", dataset="scf")
    dos = _run(manager, executor, tmp_path, task="DOS", dataset="dos")
    scf.submit()
    dos.submit()
    assert dos.record.state == RunState.QUEUED

def test_final_run_releases_submission_namespace(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    executor = _Executor()
    first = _run(manager, executor, tmp_path)
    first.submit()
    (tmp_path / "case.out").write_text("result")
    executor.runners[0].finish()
    first.wait()
    assert manager.store.get(first.id).state == RunState.FINISHED
    second = _run(manager, executor, tmp_path)
    second.submit()
    assert second.record.state == RunState.QUEUED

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

@pytest.mark.parametrize("overlap", (True, False), ids=("same-file", "separate-files"))
def test_declared_exact_outputs_conflict_only_if_they_share_a_target(tmp_path, overlap):
    manager = RunManager(RunStore(tmp_path / "runs"))
    first_path = str(tmp_path / "one.out")
    second_path = first_path if overlap else str(tmp_path / "two.out")
    first = RunRecord.new(store=manager.store,
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(stdout=FileEntry(local_path=first_path))),
        metadata={"test": {"task": "DOS", "dataset": "one"}},
        processing_required=True,
    )
    second = RunRecord.new(store=manager.store,
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles((FileEntry(local_path=second_path),)))
        if overlap
        else FileManifest(outputs=OutputFiles(stdout=FileEntry(local_path=second_path))),
        metadata={"test": {"task": str("BSF" if overlap else "DOS").upper(), "dataset": "two" if overlap else "one"}},
        processing_required=True,
    )
    reserve_submitting(manager, first)
    if overlap:
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(manager, second)
    else:
        assert reserve_submitting(manager, second).state == RunState.SUBMITTING

@pytest.mark.parametrize(
    "first_access, same_directory, conflict",
    [
        pytest.param("output", True, True, id="writer-reader-same-directory"),
        pytest.param("output", False, True, id="writer-reader-different-directories"),
        pytest.param("input", False, False, id="two-readers-different-directories"),
    ],
)
def test_declared_read_write_conflicts_respect_access_and_absolute_paths(
    tmp_path, first_access, same_directory, conflict
):
    manager = RunManager(RunStore(tmp_path / "runs"))
    shared = tmp_path / ("shared.pot" if same_directory or first_access == "input" else "shared.out")
    if same_directory:
        shared.write_text("density")
    first_directory = tmp_path if same_directory else tmp_path / "one"
    second_directory = tmp_path if same_directory else tmp_path / "two"
    entry = FileEntry(local_path=str(shared))
    first_files = FileManifest(outputs=OutputFiles((entry,))) if first_access == "output" else FileManifest(inputs=(entry,))
    second_files = FileManifest(
        inputs=(FileEntry(local_path=str(shared)),),
        outputs=OutputFiles(stdout=FileEntry(local_path=str(tmp_path / "other.out")) if same_directory else None),
    )
    first = RunRecord.new(store=manager.store,
        directory=first_directory,
        files=first_files,
        metadata={"test": {"task": "DOS", "dataset": "one"}},
        processing_required=True,
    )
    second = RunRecord.new(store=manager.store,
        directory=second_directory,
        files=second_files,
        metadata={"test": {"task": "BSF", "dataset": "two"}},
        processing_required=True,
    )
    reserve_submitting(manager, first)
    if conflict:
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(manager, second)
    else:
        assert reserve_submitting(manager, second).state == RunState.SUBMITTING

@pytest.mark.parametrize(
    "first_pattern, second_pattern, second_is_stdout, conflict",
    [
        pytest.param("result-*.dat", "result-1.dat", True, True, id="wildcard-versus-exact-stdout"),
        pytest.param("spectrum-*.dat", "spectrum-?.dat", False, True, id="overlapping-wildcard-patterns"),
        pytest.param("bsf-*.dat", "dos-*.dat", False, False, id="disjoint-wildcard-patterns"),
    ],
)
def test_wildcard_output_collisions_follow_pattern_overlap(
    tmp_path, first_pattern, second_pattern, second_is_stdout, conflict
):
    manager = RunManager(RunStore(tmp_path / "runs"))
    first = RunRecord.new(store=manager.store,
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles((FileEntry(local_path=str(tmp_path / first_pattern), kind="pattern"),))),
        metadata={"test": {"task": "DOS"}},
        processing_required=True,
    )
    second_entry = FileEntry(local_path=str(tmp_path / second_pattern),
                             kind="file" if second_is_stdout else "pattern")
    second = RunRecord.new(store=manager.store,
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(stdout=second_entry)) if second_is_stdout else FileManifest(outputs=OutputFiles((second_entry,))),
        metadata={"test": {"task": "BSF"}},
        processing_required=True,
    )
    reserve_submitting(manager, first)
    if conflict:
        with pytest.raises(DuplicateSubmissionError):
            reserve_submitting(manager, second)
    else:
        assert reserve_submitting(manager, second).state == RunState.SUBMITTING

def test_remote_conflicts_use_declared_target_paths_before_staging(tmp_path):
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget

    manager = RunManager(RunStore(tmp_path / "runs"))
    transport = SshTarget("cluster")
    first = RunRecord.new(store=manager.store,
        directory=tmp_path / "one",
        remote_directory="/jobs/shared",
        target=transport,
        files=FileManifest(
            outputs=OutputFiles(stdout=FileEntry(tmp_path / "one/result.txt", "/jobs/shared/result.txt")),
            mapping=FileMapping(tmp_path / "one", "/jobs/shared"),
        ),
    )
    second = RunRecord.new(store=manager.store,
        directory=tmp_path / "two",
        remote_directory="/jobs/shared",
        target=transport,
        files=FileManifest(
            inputs=(FileEntry(tmp_path / "two/result.txt", "/jobs/shared/result.txt"),),
            mapping=FileMapping(tmp_path / "two", "/jobs/shared"),
        ),
    )
    reserve_submitting(manager, first)
    with pytest.raises(DuplicateSubmissionError):
        reserve_submitting(manager, second)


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
from kkrunner import ExecutionSpec, FilePlan, RunStore
from kkrunner.backends import SupervisedBackend

from kkrunner.runs import DuplicateSubmissionError
from kkrunner.runs.manager import RunManager

root, name, output = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
manager = RunManager(RunStore(root / "runs"))
run = configured_run(execution_configuration(SupervisedBackend), 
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
    tracked=manager, detached=True,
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
                [sys.executable, "-c", script, str(tmp_path), name, output],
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
