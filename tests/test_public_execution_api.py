"""User-facing construction paths share the same execution contracts."""

from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from tests._helpers import execution_configuration, configured_run, configured_command

import sys

import pytest

from ._helpers import dated_id, save_snapshot

import kkrunner
from kkrunner import (
    DirectBackend, ExecutionSpec, LocalTarget, MemoryRunStore,
    ProjectRepository, Run, RunManager, RunStore, SshTarget, SupervisedBackend,
)


def test_one_shot_run_displays_available_unredirected_output(capsys):
    result = kkrunner.run([sys.executable, "-c", "import sys; print(42); print('err', file=sys.stderr)"])
    assert result.return_code == 0
    captured = capsys.readouterr()
    assert captured.out == "42\n"
    assert captured.err == "err\n"


def test_reused_target_and_named_streams(tmp_path, capsys):
    client = execution_configuration()
    assert isinstance(client.target, LocalTarget)
    assert client.backend.implementation is DirectBackend
    result = configured_command(client, 
        [sys.executable, "-c", "print(42)"], directory=tmp_path, output_file="out",
    )
    assert result.return_code == 0
    assert (tmp_path / "out").read_text() == "42\n"
    assert capsys.readouterr().out == ""
    run = configured_run(client, [sys.executable, "-c", "pass"])
    try:
        assert run.record.execution.target is client.target
        assert run.record.execution.backend == client.backend
        assert run.record.store is None
        with pytest.raises(RuntimeError, match="Run has not been submitted"):
            run.wait()
        assert run.state == kkrunner.RunState.NEW
        outcome = run.run()
        assert outcome.return_code == 0
        assert outcome.state == kkrunner.RunState.FINISHED
        assert run.result is outcome
    finally:
        run.close()


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("kind", ["raw", "none", "parsed", "error"])
@pytest.mark.parametrize("callback_fails", [False, True])
def test_observation_result_and_callback_belong_to_one_attempt(tmp_path, tracked, kind, callback_fails, caplog):
    delivered = []
    notified_records = []
    captured = []
    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else None
    error = ValueError("parser failed")

    def process(outcome):
        current = manager.store.get(run.id) if tracked else run.record
        assert current.files.outputs.captured_at is not None
        captured.append(current.files)
        if kind == "error":
            raise error
        return "parsed" if kind == "parsed" else None

    def completed(result):
        delivered.append(result)
        if manager is not None:
            notified_records.append(manager.store.get(run.id))
        # A completion callback cannot accidentally enter observation again.
        with pytest.raises(RuntimeError, match="observation already completed"):
            run.wait()
        if callback_fails:
            raise RuntimeError("completion callback failed")

    run = Run.create(
        ExecutionSpec.from_declarations((sys.executable, "-c", "pass"),directory=tmp_path),
        tracked=manager if tracked else False,
        process_result=None if kind == "raw" else process,
        callback=completed,
    )
    if kind == "error":
        with pytest.raises(ValueError) as caught:
            run.run()
        assert caught.value is error
    else:
        assert run.run() is run.result
    result, exception, record = run.result, run.exception, run.record
    for observe in (run.wait, run.run):
        with pytest.raises(RuntimeError, match="observation already completed"):
            observe()
    assert run.result is result
    assert run.exception is exception
    assert run.record is record
    assert delivered == [result]
    assert exception is (error if kind == "error" else None)
    if callback_fails:
        assert "Completion observer failed" in caplog.text
    assert record.state == kkrunner.RunState.FINISHED
    assert record.return_code == 0
    if kind != "raw":
        assert captured == [record.files]
    if kind == "error":
        from kkrunner.runs import FailurePhase
        assert record.file_state == kkrunner.RunFileState.FAILED
        assert record.file_failure_phase == FailurePhase.POSTPROCESSING
        assert record.file_message == str(error)
    else:
        assert record.file_state == (kkrunner.RunFileState.DONE if kind == "raw" else kkrunner.RunFileState.POSTPROCESSED)
    if tracked:
        assert record.finished_at is not None
        assert notified_records == [record]
        assert manager.store.get(run.id) == record


def test_run_exposes_detailed_facts_only_through_record():
    run = Run.create("program")
    record = run.record
    assert (run.id, run.backend_id, run.state, run.file_state, run.detached) == (
        record.id, record.execution.backend_id, record.state, record.file_state, record.detached,
    )
    for name in ("execution", "files", "return_code", "failure_phase",
                 "failure_message", "file_failure_phase", "file_message"):
        assert not hasattr(run, name)


def test_create_with_default_configuration():
    run = Run.create(sys.executable)
    assert run.spec.argv == (sys.executable,)
    assert isinstance(run.record.execution.target, LocalTarget)
    assert run.record.execution.backend.implementation is DirectBackend
    assert run.record.store is None
    run.close()


@pytest.mark.parametrize("backend", [None, "psij"])
def test_remote_target_and_backend_are_independent(tmp_path, backend):
    options = {} if backend is None else {"backend": backend}
    spec = ExecutionSpec.from_declarations("program",directory=tmp_path)
    run = Run.create(spec, target="user@cluster", **options)
    try:
        assert run.record.execution.target == SshTarget("user@cluster")
        assert run.record.execution.backend.name == (backend or "direct")
        if backend == "psij":
            assert dict(run.record.execution.backend.options)["executor_name"] == "slurm"
    finally:
        run.close()


@pytest.mark.parametrize("backend, detached", [
    ("direct", False), ("direct", True), ("kkrunner", True), ("psij", True),
])
@pytest.mark.parametrize("tracked", [False, True])
def test_tracking_is_opt_in_independent_of_backend_and_detachment(backend, detached, tracked):
    manager = RunManager(MemoryRunStore())
    kwargs = {"detached": detached}
    if tracked:
        kwargs["tracked"] = manager
    job = Run.create("program", backend=backend, **kwargs)
    try:
        assert job.id == job.record.id
        assert job.record.store is None
        assert (job.manager is manager) is tracked
        assert job.detached is detached
    finally:
        job.close()


def test_explicit_store_and_default_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    default = RunManager.get_default()
    assert default.store.directory == tmp_path / "state" / "kkrunner" / "runs"
    manager = RunManager(MemoryRunStore())
    spec = ExecutionSpec.from_declarations([sys.executable, "-c", "pass"],directory=tmp_path)
    for tracked, expected in ((True, default), (manager, manager)):
        run = Run.create(spec, tracked=tracked)
        if tracked is True:
            assert run.manager.store.lock_key == expected.store.lock_key
        else:
            assert run.manager is expected
        assert run.id is not None
        assert run.record.state == kkrunner.RunState.NEW
        assert run.run().return_code == 0
        assert expected.store.get(run.id).state == kkrunner.RunState.FINISHED
    assert RunManager.get_default().store.lock_key == default.store.lock_key
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "other-state"))
    assert RunManager.get_default().store.directory == tmp_path / "other-state" / "kkrunner" / "runs"
    assert default.store.directory == tmp_path / "state" / "kkrunner" / "runs"


def test_project_binding_and_version_one_serialization(tmp_path):
    projects = ProjectRepository(tmp_path / "projects")
    project = projects.create("Example")
    manager = RunManager(project_repository=projects)
    client = execution_configuration()
    run = configured_run(client, 
        ExecutionSpec.from_declarations(
            [sys.executable, "-c", "print(42)"],directory=tmp_path, output_file="project.out"),
        tracked=manager, project_id=project.id,
    )
    assert run.record.project_id == project.id
    assert run.record.files.outputs.stdout.local_path == str(tmp_path / "project.out")
    assert run.record.to_dict()["execution"]["transport"] == {"kind": "local"}
    assert "target" not in run.record.to_dict()["execution"]
    assert run.run().return_code == 0
    assert manager.store.get(run.id).execution.target == LocalTarget()
    assert (tmp_path / "project.out").read_text() == "42\n"


def test_untracked_record_metadata_does_not_require_tracking():
    identity = dated_id("standalone")
    run = Run.create("program", tracked=False, run_id=identity,
                     metadata={"test": {"name": "example"}})
    try:
        assert run.id == identity
        assert run.record.metadata["test"]["name"] == "example"
        assert run.record.store is None
        assert run.manager is None
    finally:
        run.close()
    with pytest.raises(ValueError, match="Project membership"):
        Run.create("program", project_id="project")


@pytest.mark.parametrize("primary", [None, "main.inp"])
def test_execution_outcome_uses_manifest_roles(tmp_path, primary):
    (tmp_path / "main.inp").write_text("primary")
    (tmp_path / "aux.dat").write_text("auxiliary")
    run = configured_run(execution_configuration(), ExecutionSpec.from_declarations(
        [sys.executable, "-c", "pass"],
        directory=tmp_path,
        input_file=primary,
        input_files=("aux.dat",),
        output_file="stdout.log",
        error_file="stderr.log",
    ))
    outcome = run.run()
    assert outcome.files is run.record.files
    assert outcome.input_file == (None if primary is None else str(tmp_path / primary))
    assert outcome.input_file == run.record.files.input_path
    assert outcome.output_file == run.record.files.outputs.stdout.local_path == str(tmp_path / "stdout.log")
    assert outcome.error_file == run.record.files.outputs.stderr.local_path == str(tmp_path / "stderr.log")


def test_run_callbacks_use_caller_thread_except_live_output(tmp_path):
    import threading
    seen = []
    caller = threading.current_thread()

    threads = {}

    def output(text, kind):
        threads["output"] = threading.current_thread()
        seen.append(text)

    def process(outcome):
        threads["process"] = threading.current_thread()
        return outcome

    run = configured_run(execution_configuration(), 
        ExecutionSpec.from_declarations((sys.executable, "-c", "print('caller')"),directory=tmp_path),
        process_result=process, output_listener=output,
    )
    accepted = []
    def validate(files):
        threads["validate"] = threading.current_thread()

    run.callback = lambda result: threads.update(complete=threading.current_thread())
    def submitted(current):
        threads["accepted"] = threading.current_thread()
        accepted.append(current)

    result = run.run(on_submitted=submitted, validate_inputs=validate)

    assert result.return_code == 0
    assert threads["validate"] is caller
    assert threads["accepted"] is caller
    assert threads["complete"] is caller
    assert "".join(seen) == "caller\n"
    assert accepted == [run]
    assert run.result == result
    assert threads['output'] is not caller
    assert threads['process'] is caller
    assert threads['output'] is not threads['process']


def test_attached_direct_submit_requires_caller_driven_run(tmp_path):
    from kkrunner.backends.contracts import UnsupportedCapability

    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec.from_declarations((sys.executable, "-c", "print(42)"),directory=tmp_path),
    )
    with pytest.raises(UnsupportedCapability, match="requires run"):
        run.submit()
    assert run.state is kkrunner.RunState.NEW
    assert run.run().return_code == 0


@pytest.mark.parametrize("processed", [False, True])
def test_wait_uses_already_published_terminal_record(tmp_path, monkeypatch, processed):
    import kkrunner.runs.run as run_module
    from kkrunner.runs.processing import ProcessingPending

    manager = RunManager(MemoryRunStore())
    client = execution_configuration(SupervisedBackend)
    parser = (lambda outcome: "parsed") if processed else None
    run = configured_run(client, 
        ExecutionSpec.from_declarations(
            (sys.executable, "-c", "print(42)"),directory=tmp_path, output_file="out"),
        tracked=manager, process_result=parser,
    )
    run.submit()
    other = manager.attach(run.record, process_result=parser)
    try:
        with manager.store.observation_lock(run.record):
            with pytest.raises(RuntimeError, match="A live client owns this run"):
                run.wait()
        other.wait()
    finally:
        other.close()
    published = manager.store.get(run.id)
    assert published.state is kkrunner.RunState.FINISHED

    async def unexpected(*args, **kwargs):
        pytest.fail("A published terminal Run must not be observed or finalized again")

    def unexpected_configuration(*args, **kwargs):
        pytest.fail("A published terminal Run needs no observation configuration or collection")

    monkeypatch.setattr(run, "_observe_native", unexpected)
    monkeypatch.setattr(run, "_configure_observation", unexpected_configuration)
    monkeypatch.setattr(run_module, "finish_files", unexpected_configuration)
    if processed:
        with pytest.raises(ProcessingPending, match="Another observer processed"):
            run.wait()
    else:
        assert run.wait().return_code == 0
    assert run.record.files == published.files
    assert manager.store.get(run.id) == published
    assert (tmp_path / "out").read_text() == "42\n"


def test_tracked_receipts_use_caller_thread(tmp_path, monkeypatch):
    import asyncio
    import threading

    client = execution_configuration(SupervisedBackend)
    manager = RunManager(MemoryRunStore())
    run = configured_run(client, 
        ExecutionSpec.from_declarations(
            (sys.executable, "-c", "print(42)"),directory=tmp_path, output_file="out"),
        tracked=manager,
    )
    target_type = type(client.target)
    original_async = target_type.call_async
    original_sync = target_type.call
    receipts = []
    caller = []

    async def invoke_async(target, operation, *args, **kwargs):
        assert operation.method not in ("acknowledge_submission", "acknowledge")
        return await original_async(target, operation, *args, **kwargs)

    def invoke_sync(target, operation, *args, **kwargs):
        if operation.method in ("acknowledge_submission", "acknowledge"):
            assert threading.get_ident() == caller[0]
            record = manager.store.get(run.id)
            assert record.execution.backend_id is not None
            if operation.method == "acknowledge":
                assert record.state == kkrunner.RunState.FINISHED
            receipts.append(operation.method)
        return original_sync(target, operation, *args, **kwargs)

    def execute():
        caller.append(threading.get_ident())
        return run.run()

    async def exercise():
        return await asyncio.to_thread(execute)

    monkeypatch.setattr(target_type, "call_async", invoke_async)
    monkeypatch.setattr(target_type, "call", invoke_sync)
    assert asyncio.run(exercise()).return_code == 0
    assert receipts == ["acknowledge_submission", "acknowledge"]


@pytest.mark.parametrize("stale_submission", [False, True])
def test_run_requires_explicit_refresh_of_conflicting_reservation(
    tmp_path, monkeypatch, stale_submission,
):
    from kkrunner.files import FileManifest
    from kkrunner.runs import DuplicateSubmissionError

    backend = SupervisedBackend if stale_submission else DirectBackend
    client = execution_configuration(backend)
    manager = RunManager(MemoryRunStore())
    spec = ExecutionSpec.from_declarations(
        (sys.executable, "-c", "print('new')"),directory=tmp_path, output_file="out")
    (tmp_path / "out").write_text("previous result\n")
    old = reserve_submitting(manager, RunRecord.new(store=manager.store,
        directory=tmp_path, target=client.target, backend=client.backend,
        files=spec.files, submission_key="old-submission",
    ))
    if not stale_submission:
        old = save_snapshot(
            old, state=kkrunner.RunState.RUNNING,
            execution=old.execution.submitted("old-native"),
        )
    run = configured_run(client, spec, tracked=manager)
    original = type(client.target).call
    operations = []

    def invoke(target, operation, *args, **kwargs):
        name = operation.method
        if name == "recover" and args[0] == "old-submission":
            operations.append(name)
            return {"remote_id": "old-native"}
        if name == "status" and args[0] == ["old-native"]:
            operations.append(name)
            return [{"state": "finished", "return_code": None}]
        if name in ("acknowledge_submission", "acknowledge") and args[0] in (
            "old-submission", "old-native",
        ):
            operations.append(name)
            return True
        return original(target, operation, *args, **kwargs)

    monkeypatch.setattr(type(client.target), "call", invoke)
    with pytest.raises(DuplicateSubmissionError) as error:
        run.run()
    assert operations == []
    assert manager.store.get(old.id) == old
    assert (tmp_path / "out").read_text() == "previous result\n"
    manager.refresh(error.value.conflicts)
    run = configured_run(client, spec, tracked=manager)
    assert run.run().return_code == 0
    assert manager.store.get(old.id).state is kkrunner.RunState.FINISHED
    assert manager.store.get(run.id).state is kkrunner.RunState.FINISHED
    assert (tmp_path / "out").read_text() == "new\n"
    if stale_submission:
        assert operations == ["recover", "acknowledge_submission", "status", "acknowledge"]
    else:
        assert operations == ["status"]

def test_untracked_preflight_failure_remains_a_client_file_failure(tmp_path):
    from kkrunner import RunFileState
    from kkrunner.runs import FailurePhase

    def preprocess():
        raise ValueError("invalid input")

    run = Run.create(ExecutionSpec.from_declarations((sys.executable, "-c", "pass"),directory=tmp_path),
                     preprocess=preprocess)
    with pytest.raises(ValueError, match="invalid input"):
        run.run()
    assert run.state == kkrunner.RunState.NEW
    assert run.file_state == RunFileState.FAILED
    assert run.record.file_failure_phase == FailurePhase.PREPROCESSING
    assert run.record.failure_phase is None
    assert run.backend_id is None


@pytest.mark.parametrize("tracked", [False, True])
def test_failed_native_launch_preserves_backend_diagnostic(tmp_path, tracked):
    from kkrunner import RunFileState
    from kkrunner.runs import FailurePhase
    from kkrunner.backends.contracts import SubmissionNotStarted

    manager = RunManager(MemoryRunStore()) if tracked else False
    run = Run.create(ExecutionSpec.from_declarations((str(tmp_path / "missing-program"),),directory=tmp_path),
                     tracked=manager)
    with pytest.raises(SubmissionNotStarted) as error:
        run.run()
    assert run.exception is error.value
    assert run.state == kkrunner.RunState.FAILED
    assert run.record.failure_phase == FailurePhase.LAUNCH
    assert run.record.message
    assert run.backend_id is None
    assert run.file_state == RunFileState.DONE
    if tracked:
        record = manager.store.get(run.id)
        assert record.failure_phase == FailurePhase.LAUNCH
        assert record.message == run.record.message


def test_untracked_refresh_can_refine_an_exit_without_return_code(tmp_path, monkeypatch):
    from kkrunner.backends import PsijBackend

    calls = []

    def submit(request):
        return {"remote_id": "native-job", "state": "finished", "return_code": None}

    def status(remote_ids):
        assert remote_ids == ["native-job"]
        calls.extend(remote_ids)
        return [{"state": "failed", "return_code": 7, "failure_phase": "execution"}]

    monkeypatch.setattr(PsijBackend, "submit", staticmethod(submit))
    monkeypatch.setattr(PsijBackend, "status", staticmethod(status))
    run = configured_run(execution_configuration(PsijBackend), 
        ExecutionSpec.from_declarations((sys.executable, "-c", "pass"),directory=tmp_path),
    )
    try:
        run.submit()
        assert run.state == kkrunner.RunState.FINISHED
        assert run.record.return_code is None
        assert run.refresh() == kkrunner.RunState.FAILED
        assert run.record.return_code == 7
        assert run.refresh() == kkrunner.RunState.FAILED
        assert calls == ["native-job"]
    finally:
        run.close()


@pytest.mark.parametrize("memory", [False, True])
def test_untracked_custom_target_needs_no_persistent_representation(tmp_path, memory):
    class CustomTarget(LocalTarget):
        pass

    target = CustomTarget()
    client = execution_configuration(target=target)
    spec = ExecutionSpec.from_declarations((sys.executable, "-c", "pass"),directory=tmp_path)
    run = configured_run(client, spec)
    assert run.record.execution.target is target
    assert run.record.store is None
    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    with pytest.raises(TypeError, match="Persistent runs require"):
        store.save(run.record)
    with pytest.raises(TypeError, match="Persistent runs require"):
        configured_run(client, spec, tracked=RunManager(store))
    assert run.run().return_code == 0
    assert not store.runs()
    assert run.record.store is None


def test_detached_supervisor_replays_named_and_only_new_live_output(tmp_path, monkeypatch):
    import time

    command = """
import sys, time
from pathlib import Path
print("named-before", flush=True)
print("live-before", file=sys.stderr, flush=True)
Path("started").touch()
deadline = time.monotonic() + 10
while not Path("resume").exists():
    if time.monotonic() > deadline:
        raise SystemExit(99)
    time.sleep(0.01)
print("live-after", file=sys.stderr, flush=True)
"""
    received = []

    def listener(text, kind):
        received.append((text, kind))
        if kind == "out" and "named-before" in "".join(
            chunk for chunk, channel in received if channel == "out"
        ):
            (tmp_path / "resume").touch()

    spec = ExecutionSpec.from_declarations(
        (sys.executable, "-c", command),directory=tmp_path, output_file="out")
    run = configured_run(execution_configuration(SupervisedBackend), 
        spec, detached=True, output_listener=listener,
    )
    configured = []
    from kkrunner import Run
    original = Run._configure_observation

    def configure(self, **kwargs):
        options = original(self, **kwargs)
        configured.append({kind: options[f"std{kind}_offset"] for kind in ("out", "err")})
        return options

    monkeypatch.setattr(Run, "_configure_observation", configure)
    run.submit()
    try:
        deadline = time.monotonic() + 5
        while not (tmp_path / "started").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert (tmp_path / "started").exists()
        assert not hasattr(run, "_file_session")
        assert run.wait().return_code == 0
        # The cursor assertion is independent of when the supervisor drains
        # the initial stderr bytes from the child pipe.
        assert configured == [{"out": 0, "err": 0}, {"out": 0, "err": None}]
        assert run.spec is spec
        assert "".join(text for text, kind in received if kind == "out") == "named-before\n"
        assert "live-after\n" in "".join(text for text, kind in received if kind == "err")
    finally:
        (tmp_path / "resume").touch()


def test_stored_run_cannot_bypass_submission_reservation(tmp_path):
    from kkrunner.backends.contracts import SubmissionNotStarted

    store = MemoryRunStore()
    record = store.save(RunRecord.new(directory=tmp_path))
    spec = ExecutionSpec((sys.executable, "-c", "raise SystemExit(99)"))
    run = Run(record=record, spec=spec,
              submission_mapping=spec.mapping.canonicalized(record.execution.target))
    with pytest.raises(SubmissionNotStarted, match="observation-only"):
        run.run()
    assert store.get(record.id) == record


@pytest.mark.parametrize("backend", [DirectBackend, SupervisedBackend])
@pytest.mark.parametrize("submit_only", [False, True])
def test_run_and_submit_publish_prepared_manifest_and_observe_once(tmp_path, monkeypatch, backend, submit_only):
    from threading import Event
    from concurrent.futures import ThreadPoolExecutor
    from kkrunner.files import FileSpec

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    (tmp_path / "input").write_text("prepared input")
    manager = RunManager(MemoryRunStore())
    received, staged, accepted, observations = [], [], [], []
    original = Run._observe_native
    gate = tmp_path / "resume"
    code = (
        "import time; from pathlib import Path\n"
        "deadline = time.monotonic() + 10\n"
        "while not Path('resume').exists():\n"
        "    if time.monotonic() > deadline: raise SystemExit(99)\n"
        "    time.sleep(.01)\n"
        "print(42)\n"
    )
    run = Run.create(ExecutionSpec.from_declarations((sys.executable, "-c", code),
        directory=tmp_path, input_files=(FileSpec("input"),), output_file="out", error_file="err"),
        backend=backend, tracked=manager, detached=True,
        output_listener=lambda text, kind: received.append((text, kind)))
    submitted = Event()

    def validate(files):
        staged.append(manager.store.get(run.id))

    def on_submitted(current):
        assert current is run
        accepted.append(manager.store.get(current.id))
        submitted.set()

    async def observe(self, record, **kwargs):
        observations.append(record.execution.backend_id)
        return await original(self, record, **kwargs)

    monkeypatch.setattr(Run, "_observe_native", observe)

    def assert_accepted():
        before, = staged
        after, = accepted
        assert after.file_state == kkrunner.RunFileState.WAITING
        assert after.execution.backend_id == run.backend_id
        assert after.execution == before.execution.submitted(run.backend_id)
        assert after.files == before.files
        assert not run.state.is_terminal and not received

    options = {"validate_inputs": validate, "on_submitted": on_submitted}
    try:
        if submit_only:
            with monkeypatch.context() as patch:
                if backend is SupervisedBackend:
                    async def no_call(*args, **kwargs):
                        pytest.fail("Standalone supervised submission must not open FOLLOW")
                    patch.setattr(LocalTarget, "open_call", no_call)
                run.submit(**options)
            assert_accepted()
            assert observations == []
            gate.touch()
            result = run.wait()
        else:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(run.run, **options)
                try:
                    assert submitted.wait(5)
                    assert_accepted()
                    assert not future.done()
                finally:
                    gate.touch()
                result = future.result(timeout=5)
        assert result.return_code == (None if backend is DirectBackend and submit_only else 0)
        assert observations == [run.backend_id]
        assert (tmp_path / "out").read_text() == "42\n"
        assert "".join(text for text, kind in received if kind == "out") == "42\n"
        assert manager.store.get(run.id) == run.record
        assert run.state == kkrunner.RunState.FINISHED
        assert run.file_state == kkrunner.RunFileState.DONE
    finally:
        gate.touch()
        run.close()


def test_main_operation_waits_for_completion_callback(tmp_path, caplog):
    from threading import Event
    from concurrent.futures import ThreadPoolExecutor

    entered, release = Event(), Event()
    failure = ValueError("callback failed")

    def callback(result):
        entered.set()
        assert release.wait(5)
        raise failure

    spec = ExecutionSpec.from_declarations([sys.executable, "-c", "pass"], directory=tmp_path)
    run = configured_run(execution_configuration(), spec, callback=callback)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(run.run)
            try:
                assert entered.wait(5)
                assert not first.done()
            finally:
                release.set()
            outcome = first.result(timeout=5)
        assert outcome.return_code == 0
        assert run.result is outcome
        assert run.exception is None
        assert "Completion observer failed" in caplog.text
    finally:
        run.close()


@pytest.mark.parametrize("operation", ["close", "cancel", "run"])
def test_direct_client_accesses_files_only_for_execution(tmp_path, operation, monkeypatch):
    import kkrunner.client.file_session as file_session_module
    from kkrunner import RunState

    operations = []
    stage = file_session_module.prepare_submission
    collect = file_session_module.collect_results

    def prepare(*args, **kwargs):
        operations.append("stage")
        return stage(*args, **kwargs)

    def finalize(*args, **kwargs):
        operations.append("collect")
        return collect(*args, **kwargs)

    monkeypatch.setattr(file_session_module, "prepare_submission", prepare)
    monkeypatch.setattr(file_session_module, "collect_results", finalize)
    spec = ExecutionSpec.from_declarations((sys.executable, "-c", "pass"), directory=tmp_path, output_file="out")
    run = configured_run(execution_configuration(DirectBackend), spec)
    assert operations == []
    path = tmp_path / "out"
    path.write_text("previous output")
    assert run.record.files.outputs.stdout.local_path == str(path)
    result = getattr(run, operation)()
    if operation == "run":
        assert result.return_code == 0
        assert path.read_text() == ""
        assert operations == ["stage", "collect"]
    else:
        assert result is None
        assert run.backend_id is None
        assert run.state == (RunState.CANCELLED if operation == "cancel" else RunState.NEW)
        assert path.read_text() == "previous output"
        assert operations == []

    from kkrunner.runs import run as run_module

    def unexpected(*args, **kwargs):
        pytest.fail("Closing an inactive Run must not invoke stream cleanup")

    monkeypatch.setattr(run_module, "_close_distinct", unexpected)
    run.close()
    run.close()
    if operation == "run":
        assert run.result is result
        assert operations == ["stage", "collect"]
    else:
        assert path.read_text() == "previous output"
        assert operations == []
