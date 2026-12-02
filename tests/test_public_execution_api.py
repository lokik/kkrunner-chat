"""User-facing construction paths share the same execution contracts."""

from kkrunner.runs.records import RunRecord
from kkrunner.files import FileManifest
from tests._helpers import reserve_submitting
from tests._helpers import execution_configuration, configured_run, configured_command

import sys

import pytest

from ._helpers import dated_id, save_snapshot

import kkrunner
from kkrunner import (
    DirectBackend, ExecutionSpec, LocalTarget, MemoryRunStore,
    Run, RunManager, RunStore, SshTarget, SupervisedBackend,
)


def test_one_shot_run_displays_available_unredirected_output(capsys):
    result = kkrunner.run([sys.executable, "-c", "import sys; print(42); print('err', file=sys.stderr)"])
    assert result.return_code == 0
    captured = capsys.readouterr()
    assert captured.out == "42\n"
    assert captured.err == "err\n"


def test_reused_target_and_named_streams(tmp_path, capsys):
    default = Run.create(sys.executable)
    assert default.spec.argv == (sys.executable,)
    assert default.record.store is None
    client = execution_configuration()
    assert isinstance(default.record.execution.target, LocalTarget)
    assert default.record.execution.backend.implementation is DirectBackend
    default.close()
    path = tmp_path / "out"
    path.write_text("previous output")
    unopened = configured_run(client, [sys.executable, "-c", "pass"], directory=tmp_path, output_file=path)
    unopened.close()
    assert unopened.backend_id is None and unopened.state == kkrunner.RunState.NEW
    from kkrunner.backends.contracts import SubmissionNotStarted
    with pytest.raises(SubmissionNotStarted, match="observation-only"):
        unopened.submit()
    assert path.read_text() == "previous output"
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
        from kkrunner.backends.contracts import UnsupportedCapability

        with pytest.raises(UnsupportedCapability, match="requires run"):
            run.submit()
        assert run.state == kkrunner.RunState.NEW
        with pytest.raises(RuntimeError, match="Run has not been submitted"):
            run.wait()
        assert run.state == kkrunner.RunState.NEW
        outcome = run.run()
        assert outcome.return_code == 0
        assert outcome.state == kkrunner.RunState.FINISHED
        assert run.result is outcome
    finally:
        run.close()


@pytest.mark.parametrize("tracked, kind, callback_fails", [
    (False, "raw", False), (False, "none", True), (True, "parsed", False),
    (True, "error", True), (True, "native_error", False),
    (True, "pending", True), (True, "missing", False), (True, "transfer", False),
])
def test_observation_result_and_callback_belong_to_one_attempt(tmp_path, monkeypatch, tracked, kind, callback_fails, caplog):
    from kkrunner import ProcessingPending
    from kkrunner.execution import FailurePhase
    from kkrunner.client import file_session
    from threading import get_ident
    from kkrunner.client.output import OutputObserverWarning

    caller, threads, seen, accepted = get_ident(), {}, [], []
    delivered = []
    captured = []
    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else None
    output = tmp_path / "out"
    candidate = RunRecord.new(directory=tmp_path, files=FileManifest.from_declarations(
        directory=tmp_path, output_file=output))
    error = OSError("raw transfer exception") if kind == "transfer" else ValueError("parser failed")
    processor = kind in ("none", "parsed", "error", "native_error")
    raises = {"error": ValueError, "pending": ProcessingPending, "missing": OSError, "transfer": OSError}.get(kind)
    if kind == "transfer":
        monkeypatch.setattr(file_session, "collect_results", lambda *args, **kwargs: (args[1], error))
    code = 7 if kind == "native_error" else 0
    state = kkrunner.RunState.FAILED if code else kkrunner.RunState.FINISHED

    def process(outcome):
        assert (outcome.state, outcome.return_code) == (state, code)
        assert (run.state, run.file_state, run.result) == (state, kkrunner.RunFileState.POSTPROCESSING, None)
        assert output.read_text() == "result\n"
        threads['process'] = get_ident()
        current = manager.store.get(run.id) if tracked else run.record
        assert current.files.outputs.captured_at is not None
        if manager:
            assert manager.conflicts(candidate) == (current,)
        captured.append(current.files)
        if kind == "error":
            raise error
        return "parsed" if kind in ("parsed", "native_error") else None

    def completed(record, result):
        threads['complete'] = get_ident()
        delivered.append((record, result))
        if manager is not None:
            assert manager.conflicts(candidate) == ((record,) if kind == "pending" else ())
        # A completion callback cannot accidentally enter observation again.
        with pytest.raises(RuntimeError, match="observation already completed"):
            run.wait()
        if callback_fails:
            raise RuntimeError("completion callback failed")

    def receive(text, kind):
        threads['output'] = get_ident()
        seen.append(text)

    def broken(*args):
        raise ValueError('observer failed')

    def submitted(current):
        threads['accepted'] = get_ident()
        accepted.append(current)

    run = Run.create(
        ExecutionSpec.from_declarations((sys.executable, "-c", f"print('result'); raise SystemExit({code})"),
            directory=tmp_path, output_file=output, output_files=("missing",) if kind == "missing" else ()),
        tracked=manager if tracked else False,
        process_result=process if processor else None, processing_required=processor or kind == "pending",
        callback=completed, output_listener=broken,
    )
    run.add_output_listener(receive)
    options = dict(on_submitted=submitted, validate_inputs=lambda _: threads.update(validate=get_ident()))
    with pytest.warns(OutputObserverWarning, match='observer failed'):
        if raises:
            with pytest.raises(raises) as caught:
                run.run(**options)
            assert run.exception is caught.value and run.result is None
            if kind in ("error", "transfer"):
                assert caught.value is error
        else:
            assert run.run(**options) is run.result
    assert accepted == [run]
    assert ''.join(seen) == output.read_text() == 'result\n'
    assert threads.pop('output') != caller
    assert threads == dict.fromkeys(('accepted', 'validate', 'complete') + (('process',) if processor else ()), caller)
    result, exception, record = run.result, run.exception, run.record
    with pytest.raises(RuntimeError, match="observation already completed"):
        run.run()
    assert run.result is result
    assert run.exception is exception
    assert run.record is record
    assert delivered == [(record, result)]
    assert exception is (caught.value if raises else None)
    assert ("Completion observer failed" in caplog.text) is callback_fails
    assert (record.state, record.return_code, record.failure_phase) == (state, code, FailurePhase.EXECUTION if code else None)
    assert captured == ([record.files] if processor else [])
    phase = {"error": FailurePhase.POSTPROCESSING, "missing": FailurePhase.DISCOVERY, "transfer": FailurePhase.FILES}.get(kind)
    expected = (kkrunner.RunFileState.FAILED if phase else kkrunner.RunFileState.READY if kind == "pending"
                else kkrunner.RunFileState.POSTPROCESSED if processor else kkrunner.RunFileState.DONE)
    assert record.file_state == expected and record.file_failure_phase == phase
    if kind in ("error", "transfer"):
        assert record.file_message == str(error)
    if tracked:
        assert (record.finished_at is None) == (kind == "pending")
        assert manager.store.get(run.id) == record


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


@pytest.mark.parametrize("old_store", ["same", "disk", "memory"])
def test_run_requires_explicit_refresh_of_conflicting_reservation(
    tmp_path, monkeypatch, old_store,
):
    from kkrunner.runs import DuplicateSubmissionError

    stale_submission = old_store != "same"
    backend = SupervisedBackend if stale_submission else DirectBackend
    client = execution_configuration(backend)
    disk, memory = RunStore(tmp_path / "runs"), MemoryRunStore()
    owner, store = (disk, memory) if old_store == "disk" else (memory, disk if stale_submission else memory)
    manager = RunManager(store, conflict_stores=(owner,) if owner is not store else ())
    previous = RunManager(owner, conflict_stores=(store,) if owner is not store else ())
    spec = ExecutionSpec.from_declarations(
        (sys.executable, "-c", "print('new')"),directory=tmp_path, output_file="out")
    (tmp_path / "out").write_text("previous result\n")
    old = reserve_submitting(previous, RunRecord.new(store=owner,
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
            return [{"state": "finished", "return_code": 0 if stale_submission else None}]
        if name == "acknowledge" and args[0] == "old-native":
            operations.append(name)
            return True
        return original(target, operation, *args, **kwargs)

    monkeypatch.setattr(type(client.target), "call", invoke)
    with pytest.raises(DuplicateSubmissionError) as error:
        run.run()
    assert operations == []
    assert owner.get(old.id) == old
    assert (tmp_path / "out").read_text() == "previous result\n"
    assert error.value.conflicts == (old,)
    manager.refresh(error.value.conflicts)
    run = configured_run(client, spec, tracked=manager)
    assert run.run().return_code == 0
    recovered = owner.get(old.id)
    assert recovered.state is kkrunner.RunState.FINISHED
    assert recovered.file_state is kkrunner.RunFileState.DONE
    assert recovered.execution.backend_id == "old-native"
    assert run.record.store is store
    assert manager.store.get(run.id).state is kkrunner.RunState.FINISHED
    assert (tmp_path / "out").read_text() == "new\n"
    if stale_submission:
        assert operations == ["recover", "status", "acknowledge"]
    else:
        assert operations == ["status"]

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
    identity = dated_id("standalone")
    run = configured_run(client, spec, run_id=identity, metadata={"test": {"name": "example"}})
    assert run.record.execution.target is target
    assert run.id == identity and run.record.metadata["test"]["name"] == "example"
    assert run.record.store is None and run.manager is None
    with pytest.raises(ValueError, match="Project membership"):
        Run.create("program", project_id="project")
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

        assert run.wait().return_code == 0
        # The cursor assertion is independent of when the supervisor drains
        # the initial stderr bytes from the child pipe.
        assert configured == [{"out": 0, "err": 0}, {"out": 0, "err": None}]
        assert run.spec is None
        assert "".join(text for text, kind in received if kind == "out") == "named-before\n"
        assert "live-after\n" in "".join(text for text, kind in received if kind == "err")
    finally:
        (tmp_path / "resume").touch()


def test_stored_run_cannot_bypass_submission_reservation(tmp_path):
    from kkrunner.backends.contracts import SubmissionNotStarted

    store = MemoryRunStore()
    record = store.save(RunRecord.new(directory=tmp_path))
    spec = ExecutionSpec.from_declarations((sys.executable, "-c", "raise SystemExit(99)"))
    run = Run(record=record, spec=spec)
    with pytest.raises(SubmissionNotStarted, match="observation-only"):
        run.run()
    assert store.get(record.id) == record


@pytest.mark.parametrize("backend, submit_only, tracked, ack_error", [
    *((backend, submit_only, "memory", None)
      for backend in (DirectBackend, SupervisedBackend) for submit_only in (False, True)),
    (SupervisedBackend, False, "disk", OSError),
    (SupervisedBackend, False, None, ValueError), (SupervisedBackend, True, None, None),
])
def test_run_and_submit_publish_prepared_manifest_and_observe_once(tmp_path, monkeypatch, backend, submit_only, tracked, ack_error):
    from threading import get_ident
    caller = get_ident()
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    (tmp_path / "input").write_text("prepared input")
    manager = RunManager(RunStore(tmp_path / "runs") if tracked == "disk" else MemoryRunStore()) if tracked else None
    received, staged, accepted, acknowledged = [], [], [], []
    gate = tmp_path / "resume"
    final_state = kkrunner.RunFileState.POSTPROCESSED if tracked == "disk" else kkrunner.RunFileState.DONE
    original = LocalTarget.call

    def snapshot():
        return manager.store.get(run.id) if manager else run.record

    def invoke(target, operation, *args, **kwargs):
        if operation.method != "acknowledge":
            return original(target, operation, *args, **kwargs)
        assert get_ident() == caller and target == run.record.execution.target
        saved = snapshot()
        assert saved.file_state == run.file_state == final_state
        assert args == (saved.execution.backend_id,)
        if manager:
            owner = manager.store.observation_lock(saved)
            assert owner.acquire(blocking=False)
            owner.release()
        acknowledged.append(args[0])
        result = original(target, operation, *args, **kwargs)
        if ack_error:
            raise ack_error("receipt acknowledgement failed")
        return result

    monkeypatch.setattr(LocalTarget, "call", invoke)
    code = (
        "import time; from pathlib import Path\n"
        "deadline = time.monotonic() + 10\n"
        "while not Path('resume').exists():\n"
        "    if time.monotonic() > deadline: raise SystemExit(99)\n"
        "    time.sleep(.01)\n"
        "print(42)\n"
    )
    run = Run.create(ExecutionSpec.from_declarations((sys.executable, "-c", code),
        directory=tmp_path, input_files=("input",), output_file="out"),
        backend=backend, tracked=manager if manager else False, detached=True,
        process_result=(lambda outcome: outcome) if tracked == "disk" else None,
        output_listener=lambda text, kind: received.append((text, kind)))

    def on_submitted(current):
        accepted.append((current, snapshot(), run.backend_id,
                         run.state, tuple(received), run.result))
        if not submit_only:
            gate.touch()

    options = dict(validate_inputs=lambda _: staged.append(snapshot()),
                   on_submitted=on_submitted)
    try:
        if submit_only:
            with monkeypatch.context() as patch:
                if backend is SupervisedBackend:
                    async def no_call(*args, **kwargs):
                        pytest.fail("Standalone supervised submission must not open FOLLOW")
                    patch.setattr(LocalTarget, "open_call", no_call)
                run.submit(**options)
            gate.touch()
            result = run.wait()
        else:
            result = run.run(**options)
        before, = staged
        (current, after, identity, state, early_output, early_result), = accepted
        assert current is run
        assert after.file_state == kkrunner.RunFileState.WAITING
        assert after.execution == before.execution.submitted(identity)
        assert bool(after.execution.submission_key) == bool(manager) and after.files == before.files
        assert not state.is_terminal and not early_output and early_result is None
        assert result.return_code == (None if backend is DirectBackend and submit_only else 0)
        assert (tmp_path / "out").read_text() == "42\n"
        assert "".join(text for text, kind in received if kind == "out") == "42\n"
        assert snapshot() == run.record
        assert run.state == kkrunner.RunState.FINISHED and run.file_state == final_state
        assert acknowledged == ([run.backend_id] if backend is SupervisedBackend else [])
        if backend is SupervisedBackend:
            assert SupervisedBackend.status([run.backend_id])[0]["return_code"] is None
            assert not list((tmp_path / "state/remote-outcomes").glob("*.json"))
        if not manager:
            assert run.record.store is None and run.manager is None
    finally:
        gate.touch()
        run.close()


