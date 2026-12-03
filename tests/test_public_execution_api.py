"""User-facing construction paths share the same execution contracts."""

from tests._helpers import assert_observation_available, forbidden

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


def test_default_command_and_unsubmitted_run(tmp_path, capsys):
    client = execution_configuration()
    result = configured_command(client, [sys.executable, "-c", "import sys; print(42); print('err', file=sys.stderr)"])
    assert result.return_code == 0
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("42\n", "err\n")

    default = Run.create(sys.executable)
    assert default.spec.argv == (sys.executable,)
    assert default.record.store is None
    assert isinstance(default.record.execution.target, LocalTarget)
    assert default.record.execution.backend.implementation is DirectBackend
    default.close()
    path = tmp_path / "out"
    path.write_text("previous output")
    from kkrunner.backends.contracts import UnsupportedCapability
    with path.open("r+") as output, (tmp_path / "err").open("w") as error:
        unopened = configured_run(client, ExecutionSpec.from_declarations(
            [sys.executable, "-c", "pass"], directory=tmp_path, output_file=output, error_file=error),
            preprocess=forbidden("Unused Run entered preprocessing"))
        assert unopened.record.execution.target is client.target and unopened.record.execution.backend == client.backend
        assert unopened.record.store is None
        unopened.close()
        unopened.close()
        assert unopened._preprocess is None and not output.closed and not error.closed
        assert unopened.backend_id is None and unopened.state == kkrunner.RunState.NEW
        from kkrunner.runs.processing import finish_files
        with pytest.raises(ValueError, match="confirmed"):
            finish_files(unopened.record)
        with pytest.raises(UnsupportedCapability, match="requires run"):
            unopened.submit()
    assert path.read_text() == "previous output"


@pytest.mark.parametrize("tracked, kind, callback_fails", [
    (False, "raw", False), (False, "none", True), (True, "parsed", False),
    (True, "error", True), (True, "native_error", False),
    (True, "pending", True), (True, "missing", False), (True, "discovery_error", False),
    (True, "interrupt", False), (True, "read_interrupt", False),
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
    error = OSError("raw discovery exception") if kind == "discovery_error" else ValueError("parser failed")
    interrupted = kind in ("interrupt", "read_interrupt")
    processor = interrupted or kind in ("none", "parsed", "error", "native_error")
    if interrupted:
        error = KeyboardInterrupt("processor interrupted after claim")
    raises = {"error": ValueError, "pending": ProcessingPending, "missing": OSError, "discovery_error": OSError}.get(kind)
    if kind == "discovery_error":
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

    def interrupt(*args):
        current = manager.store.get(run.id)
        assert current.file_state == kkrunner.RunFileState.POSTPROCESSING
        assert current.files.outputs.captured_at is not None
        captured.append(current.files)
        raise error

    def completed(record, result):
        threads['complete'] = get_ident()
        delivered.append((record, result))
        if manager is not None:
            assert manager.conflicts(candidate) == ((record,) if kind == "pending" or interrupted else ())
        if kind == "parsed":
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
        process_result=interrupt if interrupted else process if processor else None,
        processing_required=processor or kind == "pending",
        callback=completed, output_listener=broken,
    )
    run.add_output_listener(receive)
    options = dict(on_submitted=submitted, validate_inputs=lambda _: threads.update(validate=get_ident()))
    if interrupted:
        from contextlib import nullcontext
        from kkrunner.runs import processing as processing_module

        for index, operation in enumerate((lambda: run.run(**options), lambda: manager.retry_postprocessing(run.id, interrupt))):
            with monkeypatch.context() as patch:
                if kind == "read_interrupt":
                    patch.setattr(processing_module, "read_captured_result", interrupt)
                with (pytest.warns(OutputObserverWarning) if not index else nullcontext()), pytest.raises(KeyboardInterrupt) as caught:
                    operation()
            assert caught.value is error
            saved = manager.store.get(run.id)
            assert (saved.state, saved.return_code, saved.file_state) == (state, code, kkrunner.RunFileState.POSTPROCESSING)
            assert saved.file_failure_phase is None and saved.finished_at is None and saved.is_active
            assert saved.files == captured[-1] and manager.collect_files(saved) == saved
        assert captured[0] == captured[1]
        completed_record, result = manager.retry_postprocessing(saved, lambda outcome: outcome.return_code)
        assert result == 0 and completed_record.file_state == kkrunner.RunFileState.POSTPROCESSED
        return
    with pytest.warns(OutputObserverWarning, match='observer failed'):
        if raises:
            with pytest.raises(raises) as caught:
                run.run(**options)
            assert run.exception is caught.value and run.result is None
            if kind in ("error", "discovery_error"):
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
    phase = {"error": FailurePhase.POSTPROCESSING, "missing": FailurePhase.FILES, "discovery_error": FailurePhase.DISCOVERY}.get(kind)
    expected = (kkrunner.RunFileState.FAILED if phase else kkrunner.RunFileState.READY if kind == "pending"
                else kkrunner.RunFileState.POSTPROCESSED if processor else kkrunner.RunFileState.DONE)
    assert record.file_state == expected and record.file_failure_phase == phase
    if kind in ("error", "discovery_error"):
        assert record.file_message == str(error)
    if tracked:
        assert (record.finished_at is None) == (kind == "pending")
        assert manager.store.get(run.id) == record


@pytest.mark.parametrize("backend, submit_only, tracked, ack_error", [
    *((backend, submit_only, "memory", None)
      for backend in (DirectBackend, SupervisedBackend) for submit_only in (False, True)
      if not (backend is SupervisedBackend and submit_only)),
    (SupervisedBackend, False, "disk-peer", None),
    (SupervisedBackend, True, "default", None),
    (SupervisedBackend, False, "default", OSError),
    (SupervisedBackend, False, "project", None),
    (DirectBackend, False, None, None),
    (SupervisedBackend, False, None, ValueError), (SupervisedBackend, True, None, None),
])
def test_run_and_submit_publish_prepared_manifest_and_observe_once(tmp_path, monkeypatch, capsys, backend, submit_only, tracked, ack_error):
    from threading import get_ident
    from kkrunner import FileSpec, RunFileState, RunState
    from kkrunner.runs import DuplicateSubmissionError, FailurePhase
    from kkrunner.client import file_session

    caller = get_ident()
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state-home"))
    from uuid import UUID
    from kkrunner.projects import ProjectRepository

    default = tracked == "default"
    projects = ProjectRepository(tmp_path / "projects") if tracked == "project" else None
    if projects:
        first, project = projects.create("First"), projects.create("Project")
    disk = projects.run_store if projects else RunManager.get_default().store if default else RunStore(tmp_path / "runs")
    memory = MemoryRunStore()
    store = memory if tracked == "memory" else disk if tracked else None
    conflicts = (disk,) if tracked == "memory" else (memory,) if tracked == "disk-peer" else ()
    manager = RunManager(store, project_repository=projects, conflict_stores=conflicts) if tracked else None
    peer = RunManager(RunStore(disk.directory), conflict_stores=(store,) if tracked == "memory" else ()) if tracked else None
    old_owner = (store if backend is DirectBackend else disk) if tracked == "memory" and not submit_only else (
        memory if tracked == "disk-peer" else None)
    old = None
    recovered = None
    old_operations = []
    custom = not tracked and backend is DirectBackend
    trees = ("reports[1]", "reports*") if custom else ()
    if custom:
        for name in (*trees, "reports1"):
            (tmp_path / name).mkdir()
            (tmp_path / name / "stale").write_text("old")
    class CustomTarget(LocalTarget):
        pass
    target = CustomTarget() if custom else None
    source = tmp_path / "input"
    processing = not submit_only

    def preprocess():
        assert run.file_state == RunFileState.PREPROCESSING and not source.exists()
        assert run.record.store is store
        assert run.refresh() == RunState.NEW and run.file_state == RunFileState.PREPROCESSING
        if (tracked == "memory" and backend is DirectBackend and not submit_only
                or tracked == "default" and submit_only):
            competitor = Run.create(ExecutionSpec.from_declarations(("unused",), directory=tmp_path,
                input_file=source, output_file="other.out"), tracked=peer)
            with pytest.raises(DuplicateSubmissionError):
                competitor.run()
            assert competitor.record.store is None
            assert (competitor.state, competitor.file_state, competitor.record.file_failure_phase) == (
                RunState.NEW, RunFileState.FAILED, FailurePhase.FILES)
            competitor.close()
            assert peer.store.runs() == (() if tracked == "memory" else (run.record,))
        if projects:
            projects.reassign_runs((run.id,), project.id)
        source.write_text("prepared input")

    prepare = file_session.prepare_submission
    def stage(record, **kwargs):
        if peer:
            assert peer.refresh((record,))[0].file_state == RunFileState.PREPROCESSING
        else:
            assert record.store is None
        return prepare(record, **kwargs)
    monkeypatch.setattr(file_session, "prepare_submission", stage)
    received, staged, accepted, acknowledged = [], [], [], []
    gate = tmp_path / "resume"
    final_state = RunFileState.POSTPROCESSED if processing else RunFileState.DONE
    original = LocalTarget.call

    def snapshot():
        return manager.store.get(run.id) if manager else run.record

    def invoke(target, operation, *args, **kwargs):
        if old is not None:
            method = operation.method
            if method == "recover" and args[0] == "old-submission":
                old_operations.append(method)
                return {"remote_id": "old-native"}
            if method == "status" and args[0] == ["old-native"]:
                old_operations.append(method)
                return [{"state": "finished", "return_code": None if backend is DirectBackend else 0}]
            if method == "acknowledge" and args[0] == "old-native":
                old_operations.append(method)
                return True
        if operation.method != "acknowledge":
            return original(target, operation, *args, **kwargs)
        assert get_ident() == caller and target == run.record.execution.target
        saved = snapshot()
        assert saved.file_state == run.file_state == final_state
        assert args == (saved.execution.backend_id,)
        if manager:
            assert_observation_available(manager.store, saved)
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
        "assert Path('input').read_text() == 'prepared input'\n"
        + ("Path('reports[1]').mkdir(); Path('reports*').mkdir()\n" if custom else "")
        + "print(42)\n"
    )
    def process(outcome):
        assert run.file_state == RunFileState.POSTPROCESSING and run.record.store is store
        assert (tmp_path / "out").read_text() == "42\n"
        return outcome
    spec = ExecutionSpec.from_declarations((sys.executable, "-c", code),
        directory=tmp_path, input_file=FileSpec(source, write=True), output_file="out",
        output_files=tuple(FileSpec(name, kind="directory") for name in trees))
    def forbid_store(patch):
        unexpected = forbidden("Untracked execution must not access any store")
        for cls in (MemoryRunStore, RunStore):
            patch.setattr(cls, "save", unexpected)
        patch.setattr(RunManager, "get_default", unexpected)

    if not tracked and not custom:
        forbid_store(monkeypatch)
    run = Run.create(spec, target=target, run_id=dated_id("standalone") if custom else None,
        backend=backend, tracked=True if default else manager if manager else False,
        detached=backend is SupervisedBackend or bool(tracked),
        preprocess=preprocess, process_result=process if processing else None,
        project_id=str(UUID(first.id)) if projects else None,
        metadata={"test": {"task": "DOS", "input_definition": "DOS"}},
        output_listener=lambda text, kind: received.append((text, kind)))

    run_id = run.id
    if old_owner is not None:
        # The same successful execution is the retry after an explicit refresh.
        old = reserve_submitting(RunManager(old_owner), RunRecord.new(
            directory=tmp_path, target=run.record.execution.target, backend=run.record.execution.backend,
            files=FileManifest.from_declarations(directory=tmp_path, output_file="out"),
            submission_key="old-submission"))
        if backend is DirectBackend:
            old = save_snapshot(old, state=RunState.RUNNING, backend_id="old-native")
        output = tmp_path / "out"
        output.write_text("previous result\n")
        if backend is DirectBackend:
            for role in ("stdin", "output_file"):
                with output.open("r+") as stream:
                    stream.write("buffered")
                    rejected = Run.create(ExecutionSpec.from_declarations(spec.argv,
                        directory=tmp_path, **{role: stream}), tracked=manager)
                    with pytest.raises(DuplicateSubmissionError):
                        rejected.run()
                    rejected.close()
                    assert not stream.closed and output.read_text() == "previous result\n"
                output.write_text("previous result\n")
        rejected = Run.create(spec, backend=backend, tracked=manager,
                              preprocess=forbidden("Conflicting execution reached preprocessing"))
        with pytest.raises(DuplicateSubmissionError) as error:
            rejected.run()
        assert old_operations == [] and old_owner.get(old.id) == old
        assert output.read_text() == "previous result\n" and error.value.conflicts == (old,)
        recovered, = manager.refresh(error.value.conflicts)
        assert recovered == old_owner.get(old.id)
        assert (recovered.state, recovered.file_state, recovered.execution.backend_id) == (
            RunState.FINISHED, RunFileState.DONE, "old-native")
        assert old_operations == (["status"] if backend is DirectBackend else ["recover", "status", "acknowledge"])
        rejected.close()
    if custom:
        assert run.record.execution.target is target
        assert run.record.metadata["test"]["task"] == "DOS" and run.manager is None
        with pytest.raises(ValueError, match="Project membership"):
            Run.create("program", project_id="project")
        for candidate in (disk, MemoryRunStore()):
            with pytest.raises(TypeError, match="Persistent runs require"):
                candidate.save(run.record)
            with pytest.raises(TypeError, match="Persistent runs require"):
                Run.create(spec, target=target, tracked=RunManager(candidate))
            assert not candidate.runs()
    if custom:
        forbid_store(monkeypatch)
        from kkrunner.backends.contracts import UnsupportedCapability

        with pytest.raises(UnsupportedCapability, match="requires run"):
            run.submit()
        assert run.state == RunState.NEW
        with pytest.raises(RuntimeError, match="Run has not been submitted"):
            run.wait()
    assert run.state == RunState.NEW
    if default:
        assert store.directory == tmp_path / "state-home/kkrunner/runs"
        assert run.manager.store.lock_key == store.lock_key
        manager, store = run.manager, run.manager.store
    elif manager:
        assert run.manager is manager
    if projects:
        assert store.directory == tmp_path / "projects_runs"
        submit = run._send_submission
        key = run.record.execution.submission_key

        def observe(record, request, **options):
            saved = ProjectRepository(projects.directory).run_store.get(run.id)
            assert saved.state == RunState.SUBMITTING and saved.project_id == project.id
            assert saved.execution.submission_key == key != run.id
            return submit(record, request, **options)

        monkeypatch.setattr(run, "_send_submission", observe)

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
            if default:
                from kkrunner_cli.client import main
                args = ["--store", str(store.directory), "follow", run.id, "--from-start"]
                saved = snapshot()
                assert saved.file_state == RunFileState.WAITING
                assert main(args)["state"] == "finished"
                assert capsys.readouterr().out == "42\n"
                assert snapshot() == saved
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
        assert result is run.result and result.state == RunState.FINISHED
        assert result.return_code == (None if backend is DirectBackend and submit_only else 0)
        assert (tmp_path / "out").read_text() == "42\n"
        if custom:
            assert all(not tuple((tmp_path / name).iterdir()) for name in trees)
            assert (tmp_path / "reports1/stale").read_text() == "old"
            assert capsys.readouterr().out == ""
        assert "".join(text for text, kind in received if kind == "out") == "42\n"
        assert run.spec is None
        assert run.id == run_id and run.record.files.input.write
        assert source.read_text() == "prepared input"
        assert snapshot() == run.record
        if tracked == "memory" or not tracked:
            assert disk.runs() == ((recovered,) if old_owner is disk else ())
        if projects:
            assert run.record.project_id == project.id and run.record.execution.submission_key == key
            assert run.record.metadata["test"]["input_definition"] == "DOS"
            assert run.backend_id is not None
            record = reserve_submitting(manager, RunRecord.new(directory=tmp_path, project_id=str(UUID(first.id))))
            assert record.project_id == first.id
            assert {record.project_id for record in store.runs()} == {first.id, project.id}
        if default:
            assert RunManager.get_default().store.lock_key == store.lock_key
            monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "other-state"))
            assert RunManager.get_default().store.directory == tmp_path / "other-state/kkrunner/runs"
            assert store.directory == tmp_path / "state-home/kkrunner/runs"
        assert run.state == kkrunner.RunState.FINISHED and run.file_state == final_state
        assert acknowledged == ([run.backend_id] if backend is SupervisedBackend else [])
        if backend is SupervisedBackend:
            assert SupervisedBackend.status([run.backend_id])[0]["return_code"] is None
            assert not list((tmp_path / "state/remote-outcomes").glob("*.json"))
        if not manager:
            assert run.record.store is None and run.manager is None
        if default and submit_only:
            finished = snapshot()
            (tmp_path / "out").write_text("another calculation\n")
            with pytest.raises(SystemExit) as exc:
                main(args)
            assert exc.value.code == 2
            captured = capsys.readouterr()
            assert captured.out == "" and "Captured output has changed" in captured.err
            assert snapshot() == finished
    finally:
        gate.touch()
        run.close()


