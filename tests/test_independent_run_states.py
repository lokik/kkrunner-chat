from kkrunner.targets import LocalTarget, SshTarget
from kkrunner import Run
from kkrunner.targets import SshTarget
from tests._helpers import selected_outputs
from kkrunner.runs import observation as run_observation
from kkrunner.files import FileEntry, FileManifest, FileMapping
from tests._helpers import reserve_submitting
from tests._helpers import named_outputs, ordinary_outputs
from ._helpers import input_version
from tests._helpers import execution_configuration, configured_run

import kkrunner.client.file_session as file_session_module
from kkrunner.files import OutputFiles
"""The execution outcome and client file lifecycle are independent."""

from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import os
import sys

import pytest

from ._helpers import save_snapshot

from kkrunner.execution import ExecutionStatus
from tests._helpers import capture_output_fixture
from kkrunner import ExecutionSpec, MemoryRunStore, RunFileState, RunManager, RunState, RunStore
from kkrunner.backends import DirectBackend, SupervisedBackend

from kkrunner.runs import DuplicateSubmissionError
from kkrunner.execution import FailurePhase
from kkrunner.runs.records import RunRecord


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Independent native cancellation needs Linux identity")
def test_second_client_cancellation_preserves_file_ownership_and_processing(tmp_path):
    root = tmp_path / "records"
    first, second = RunManager(RunStore(root)), RunManager(RunStore(root))
    entered, release = Event(), Event()
    processed = []
    run = configured_run(execution_configuration(DirectBackend), 
        ExecutionSpec.from_declarations(
            (sys.executable, "-c", "import time; print('partial', flush=True); time.sleep(20)"),directory=tmp_path, output_file="output"),
        tracked=first, detached=True,
        process_result=lambda outcome: processed.append(outcome.state),
    )

    def accepted(_):
        entered.set()
        assert release.wait(10)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run.run, on_submitted=accepted)
        try:
            assert entered.wait(5)
            cancelled = second.cancel(run.id)
            assert cancelled.state is RunState.CANCELLED
            assert cancelled.file_state in (RunFileState.WAITING, RunFileState.FINALIZING)
            assert cancelled.is_active
            assert second.store.get(run.id).state is RunState.CANCELLED
            assert second.store.runs(active=True) == (cancelled,)
            conflict = RunRecord.new(store=second.store, directory=tmp_path, files=run.record.files)
            with pytest.raises(DuplicateSubmissionError):
                reserve_submitting(second, conflict)
        finally:
            release.set()
        future.result(timeout=10)
    final = second.store.get(run.id)
    assert final.state is RunState.CANCELLED
    assert final.file_state is RunFileState.DONE
    assert final.return_code is not None
    assert processed == []
    assert second.store.runs(active=True) == ()

@pytest.mark.parametrize("remote, publication, owner", [
    (False, "pending", "history"), (True, "ready", "history_disk"),
    (False, "failed", "history_owned"), (True, "failed", "tracked"), (False, "failed", "tracked_owned"),
    (False, "failed", "untracked"), (False, "failed", "untracked_owned"),
    (False, "running", "untracked"), (True, "unreachable", "history"),
    (False, "terminal", "history_disk"), (True, "terminal", "untracked"),
    (False, "cancelled_no_code", "history"),
])
def test_cancel_records_native_facts_without_collecting_files(tmp_path, monkeypatch, request, remote, publication, owner):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.runs.run import Run
    from threading import get_ident

    target = SshTarget("cluster") if remote else LocalTarget()
    manager = (None if owner.startswith("untracked") else RunManager(
        RunStore(tmp_path / "runs") if owner in ("history_disk", "history_owned") else MemoryRunStore()))
    client = execution_configuration(SupervisedBackend, target=target)
    output = tmp_path / "out"
    record = RunRecord.new(directory=tmp_path, remote_directory="/work" if remote else None,
        target=target, backend=client.backend, processing_required=True,
        files=FileManifest(outputs=named_outputs(stdout=FileEntry(output, "/work/out" if remote else None)),
                           mapping=FileMapping(tmp_path, "/work") if remote else None))
    stale = record.update_files(file_state=RunFileState.PREPROCESSING).begin_submission()
    record = stale.update_native(ExecutionStatus(RunState.RUNNING), backend_id="native-job")
    if publication == "terminal":
        record = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    if manager is not None:
        record = manager.store.save(record)
    history, owned = owner.startswith("history"), owner.endswith("_owned")
    calls, caller = [], get_ident()

    def cancel(target, operation, identity):
        assert operation.method == "cancel" and identity == "native-job"
        assert get_ident() == caller
        calls.append(identity)
        if publication == "unreachable":
            raise ConnectionError("ssh unavailable")
        return {"state": "running" if publication == "running" else "cancelled",
                "return_code": None if publication in ("running", "cancelled_no_code") else -15,
                "output_pending": publication == "pending",
                "file_error": "publisher failed" if publication == "failed" else None}

    def unexpected(*args, **kwargs):
        pytest.fail("Cancellation must not collect files, query status or acknowledge results")

    monkeypatch.setattr(type(target), "call", cancel)
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", unexpected)
    monkeypatch.setattr(file_session_module, "validate_collection", unexpected)
    monkeypatch.setattr("kkrunner.client.backend_execution.acknowledge_native", unexpected)
    if history:
        monkeypatch.setattr("kkrunner.support.client_loop._client_loop", unexpected)
        attempt = lambda: manager.cancel(replace(stale, store=manager.store) if owner == "history_disk" else record.id)
    else:
        run = Run(record=record)
        if owned:
            run._claim_observation()
            request.addfinalizer(run.close)
            if manager is not None:
                monkeypatch.setattr(manager.store, "observation_lock", unexpected)
        attempt = run.cancel
    if publication == "unreachable":
        with pytest.raises(ConnectionError, match="ssh unavailable"):
            attempt()
        assert (manager.store.get(record.id) if manager else run.record) == record
        return
    if owner == "history_owned":
        lock = manager.store.observation_lock(record)
        with lock:
            result = attempt()
    else:
        result = attempt()
    cancelled = result if history else run.record
    if publication == "terminal":
        assert cancelled == record and not calls
        return
    assert calls == ["native-job"]
    if publication == "running":
        assert cancelled.state == RunState.RUNNING
        assert cancelled.return_code is None and cancelled.file_state == RunFileState.WAITING
    else:
        assert cancelled.state == RunState.CANCELLED
        assert cancelled.return_code == (None if publication == "cancelled_no_code" else -15)
        if publication != "cancelled_no_code":
            expected = {"pending": RunFileState.WAITING, "ready": RunFileState.FINALIZING,
                        "failed": RunFileState.FINALIZING if owned else RunFileState.FAILED}[publication]
            assert cancelled.file_state == expected
        assert cancelled.files.outputs.captured_at is None
        if publication == "failed":
            assert cancelled.file_failure_phase == FailurePhase.OUTPUT
            assert cancelled.file_message == "publisher failed"
            if not owned:
                assert cancelled.files.outputs.stdout.availability_state == "failed"
    if manager is not None:
        assert manager.store.get(record.id) == cancelled

@pytest.mark.parametrize("decision", ["launch_failure", "captured", "pending"])
def test_known_collection_decision_needs_no_filesystem_session(tmp_path, monkeypatch, decision):
    from kkrunner.files.availability import snapshot_result_files
    from kkrunner.targets import target_from_dict

    files = FileManifest(outputs=OutputFiles(declarations=(FileEntry(tmp_path / "out"),), stdout_index=0))
    target = target_from_dict({"kind": "retired-transport", "host": "cluster"})
    manager = RunManager(RunStore(tmp_path / "runs"))
    if decision == "launch_failure":
        (tmp_path / "out").write_text("stale output")
    if decision == "captured":
        files = snapshot_result_files(files.with_outputs(selected_outputs(files.outputs.publish_results(pending=("skipped", None)))))
    record = RunRecord.new(directory=tmp_path, files=files, target=target)
    record = manager.store.save(record)
    status = (ExecutionStatus(RunState.FAILED, failure_phase=FailurePhase.LAUNCH)
              if decision == "launch_failure" else
              ExecutionStatus(RunState.FINISHED, return_code=0))
    record = record.update_native(status)

    def unexpected(*args, **kwargs):
        pytest.fail("The committed producer decision needs no filesystem collection")

    monkeypatch.setattr(file_session_module, "validate_collection", unexpected)
    if decision == "pending":
        with pytest.raises(ValueError, match="available target"):
            manager.collect_files(record)
        from kkrunner.runs.processing import ProcessingPending

        run = manager.attach(record)
        with pytest.raises(ProcessingPending, match="available target"):
            run.wait()
        assert run.record == record == manager.store.get(record.id)
        owner = manager.store.observation_lock(record)
        assert owner.acquire(blocking=False)
        owner.release()
    else:
        if decision == "launch_failure":
            monkeypatch.setattr("kkrunner.client.backend_execution.acknowledge_native", unexpected)
            update = manager.store._update
            def refine(record, updater):
                RunStore(manager.store.directory).get(record.id).update_native(ExecutionStatus(RunState.CANCELLED))
                return update(record, updater)
            monkeypatch.setattr(manager.store, "_update", refine)
            confirmed = run_observation.apply_file_observation(record)
            assert confirmed.state == RunState.CANCELLED
        else:
            confirmed = manager.collect_files(record)
        assert confirmed.file_state == RunFileState.DONE
        assert confirmed.files.outputs.stdout.availability_state == "skipped"
        if decision == "launch_failure":
            assert confirmed.files.outputs.captured_at is None
            assert not confirmed.files.outputs.versions_by_path()
            assert (tmp_path / "out").read_text() == "stale output"


@pytest.mark.parametrize("producer_error, collect", [
    ("publisher lost", False), ("", True), (None, True),
])
def test_publication_error_precedes_stream_cleanup_error(tmp_path, monkeypatch, producer_error, collect):
    from kkrunner.runs.processing import finish_files

    record = RunRecord.new(
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(declarations=(FileEntry(tmp_path / "out", availability_state="pending"),), stdout_index=0)),
    ).update_native(ExecutionStatus(RunState.FINISHED, return_code=0, file_error=producer_error))
    if producer_error is None:
        record = replace(record, file_failure_phase=FailurePhase.OUTPUT)

    def unexpected(*args, **kwargs):
        pytest.fail("A known publication or cleanup failure must not start filesystem collection")

    monkeypatch.setattr(file_session_module, "validate_collection", unexpected)
    close_error = OSError("close failed")
    confirmed, error = finish_files(record, close_error=close_error, collect=collect)
    assert str(error) == confirmed.file_message == ("close failed" if producer_error is None else producer_error)
    if producer_error is None:
        assert error is close_error
    assert confirmed.file_failure_phase == (FailurePhase.DISCOVERY if producer_error is None else FailurePhase.OUTPUT)
    assert confirmed.file_state == RunFileState.FAILED
    assert confirmed.files.outputs.stdout.availability_state == "failed"


@pytest.mark.parametrize("mode", ["raw", "tracked", "durable", "processor", "validator", "mutated"])
def test_local_content_identity_for_regular_and_tree_members_depends_on_consumer(tmp_path, monkeypatch, mode):
    from pathlib import Path
    from kkrunner.files import versions
    from kkrunner import FileSpec

    mutated = mode == "mutated"
    source, output = tmp_path / "input.dat", tmp_path / "out"
    if not mutated:
        source.write_text("input")
    tree = tmp_path / "tree"
    tree.mkdir()
    member = tree / "data"
    member.write_text("payload")
    if mode == "durable" and os.name != "posix":
        pytest.skip("Durable directory synchronization requires POSIX")
    manager = (RunManager(RunStore(tmp_path / "runs")) if mode == "durable" else
               RunManager(MemoryRunStore()) if mode in ("tracked", "mutated") else False)
    hashed, events = [], []
    original = versions.observe_file_contents

    def observe(path, *args, **kwargs):
        if kwargs.get("digest", True):
            hashed.append(Path(path).name)
        result = original(path, *args, **kwargs)
        if kwargs.get("sync"):
            events.append(("sync", Path(path)))
        return result

    monkeypatch.setattr(versions, "observe_file_contents", observe)
    if manager:
        update = manager.store._update

        def tracked_update(current, updater):
            def publish(latest):
                updated = updater(latest)
                if latest.files.outputs.captured_at is None and updated.files.outputs.captured_at is not None:
                    events.append(("capture", output))
                return updated
            return update(current, publish)

        monkeypatch.setattr(manager.store, "_update", tracked_update)

    def preprocess():
        assert not events, "Reservation must not synchronize file contents"
    command = "from pathlib import Path; assert Path('tree/data').is_file(); print('output')"
    if mutated:
        command += "; assert Path('input.dat').read_text() == 'input'; Path('input.dat').write_text('changed'); Path('tree/data').write_text('changed'); Path('cache').write_text('new cache')"
        (tmp_path / "cache").write_text("old cache")
        stream = source.open("w+")
        stream.write("input")
    else:
        stream = None
    run = configured_run(execution_configuration(DirectBackend),
        ExecutionSpec.from_declarations(
            (sys.executable, "-c", command),
            directory=tmp_path, input_file=source, stdin=stream, input_files=(FileSpec(tree, kind="directory"),),
            output_file=output, cache_files=("cache",) if mutated else ()),
        tracked=manager, preprocess=preprocess, process_result=(lambda outcome: outcome) if mode == "processor" else None,
    )

    def validate(files):
        assert input_version(files, source).digest is not None
        assert input_version(files, member).digest == versions.file_digest(member)

    try:
        result = run.run(validate_inputs=validate if mode == "validator" else None)
    finally:
        if stream is not None:
            stream.close()
    assert result.return_code == 0 and run._preprocess is None
    assert result.input_file == (None if mutated else str(source))
    assert result.output_file == str(output)
    assert run.record.files.outputs.captured_at is not None
    assert input_version(run.record.files, source).is_current(source) is not mutated
    _path, _version = next(iter(run.record.files.outputs.versions_by_path().items()))
    assert _version.is_current(_path)
    expected = {"raw": [], "tracked": ["data", "input.dat", "out"],
                "durable": ["data", "input.dat", "out"], "mutated": ["data", "input.dat", "out"],
                "processor": [], "validator": ["data", "input.dat"]}[mode]
    if not mutated:
        assert sorted(hashed) == expected
    assert input_version(run.record.files, tree) is None
    version = input_version(run.record.files, member)
    from hashlib import sha256
    assert version.is_current(member) is not mutated
    digest_inputs = mode in ("tracked", "durable", "validator", "mutated")
    assert version.digest == (sha256(b"payload").hexdigest() if digest_inputs else None)
    assert input_version(run.record.files, source).digest == (sha256(b"input").hexdigest() if digest_inputs else None)
    assert (_version.digest is not None) == (mode in ("tracked", "durable", "mutated"))
    if mutated:
        from kkrunner.files.versions import FileState
        files = run.record.files
        assert all(entry.version.state(entry.local_path) is FileState.OVERWRITTEN
                   for entry in files.versioned_entries(original_input=True))
        assert {entry.version for entry in files.versioned_entries(original_input=True)} == {
            entry.version for entry in files.inputs if entry.version is not None}
        assert (tmp_path / "cache").read_text() == "new cache"
    expected_sync = [("sync", path) for path in (source, member, output)] if mode == "durable" else []
    assert events == expected_sync + ([("capture", output)] if manager else [])
    assert run.record.durable is (mode == "durable")
    assert output.read_text() == "output\n"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Direct status requires a verifiable process identity")
@pytest.mark.parametrize("backend", (DirectBackend, SupervisedBackend))
@pytest.mark.parametrize("tracked", (False, True))
def test_refresh_observes_native_exit_while_listener_is_stalled(tmp_path, monkeypatch, backend, tracked):
    import time

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    gate = tmp_path / "start"
    entered = Event()
    release = Event()

    def listener(text, kind):
        if "ready" in text:
            entered.set()
            assert release.wait(10), "Output listener was not released"

    client = execution_configuration(backend)
    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else None
    run = configured_run(client, 
        ExecutionSpec.from_declarations(
            (sys.executable, "-c",
                       "from pathlib import Path; import time, sys\n"
                       "while not Path('start').exists(): time.sleep(.01)\n"
                       "print('ready', flush=True); sys.exit(7)"),directory=tmp_path, output_file="stdout"),
        tracked=manager if tracked else False, detached=False, output_listener=listener,
    )
    accepted = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run.run, on_submitted=lambda _: accepted.set())
        try:
            assert accepted.wait(5)
            assert run.refresh() == RunState.RUNNING
            gate.touch()
            assert entered.wait(5)
            deadline = time.monotonic() + 5
            while not run.refresh().is_terminal:
                assert time.monotonic() < deadline, "Native process exit was not observable"
                time.sleep(.01)
            assert run.state.is_terminal
            assert run.file_state in (RunFileState.WAITING, RunFileState.FINALIZING)
            assert run.record.is_active
            if tracked:
                assert run.record.state.is_terminal
        finally:
            gate.touch()
            release.set()
        outcome = future.result(timeout=5)
    assert outcome.return_code == 7
    assert run.state == RunState.FAILED
    assert run.refresh() == RunState.FAILED


@pytest.mark.parametrize("route, state, code", [
    ("cancelled", RunState.CANCELLED, None),
    ("sync_failure", RunState.FAILED, 17),
    ("shared_failure", RunState.FAILED, 17),
    ("remote_failure", RunState.FINISHED, 0),
])
def test_collection_keeps_native_outcome_and_existing_file_diagnostics(tmp_path, monkeypatch, route, state, code):
    from kkrunner.files import availability

    manager = RunManager(RunStore(tmp_path / "runs"))
    remote = route in ("shared_failure", "remote_failure")
    client = execution_configuration(SupervisedBackend, target=SshTarget("cluster") if remote else None)
    path = tmp_path / "run.out"
    path.write_text("diagnostic")
    files = FileManifest(outputs=named_outputs(stdout=FileEntry(
        path, "/remote/run.out" if remote else None, availability_state="pending")),
        mapping=FileMapping(tmp_path, "/remote", shared_filesystem=route == "shared_failure") if remote else None)
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path,
        target=client.target, backend=client.backend, remote_directory="/remote" if remote else None,
        files=files, processing_required=not remote))
    record = save_snapshot(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                           execution=record.execution.submitted("native-job"))
    if remote:
        files = files.with_outputs(files.outputs.publish_results({
            str(path): {"availability": ("failed", "file observation failed")}}))
        record = save_snapshot(record, files=files)

    def call(target, operation, identity):
        assert operation.method == "acknowledge" and identity == "native-job"
        return True
    monkeypatch.setattr(type(client.target), "call", call)
    if route == "sync_failure":
        def fail_sync(path, fingerprint):
            raise OSError("cannot synchronize diagnostic")
        monkeypatch.setattr(availability, "sync_file_data", fail_sync)

    phase = FailurePhase.EXECUTION if state == RunState.FAILED else None
    saved = manager.collect_files(record.update_native(ExecutionStatus(
        state, return_code=code, failure_phase=phase, message="native outcome")))
    assert (saved.state, saved.return_code, saved.failure_phase, saved.message) == (
        state, code, phase, "native outcome")
    assert path.read_text() == "diagnostic"
    if route == "cancelled":
        assert saved.file_state == RunFileState.DONE
        assert saved.files.outputs.stdout.version.is_current(path)
    else:
        assert saved.file_state == RunFileState.FAILED
        assert saved.file_failure_phase == (FailurePhase.FILES if route == "sync_failure" else FailurePhase.DISCOVERY)
        assert ("cannot synchronize diagnostic" if route == "sync_failure" else "file observation failed") in saved.file_message
        assert saved.files.outputs.captured_at is None
    assert manager.store.get(record.id) == saved


@pytest.mark.parametrize("route", ["untracked", "remote", "refresh", "reattach", "commit_failure"])
def test_observation_loss_preserves_delivered_results_and_defers_collection(tmp_path, monkeypatch, route):
    from kkrunner.backends.contracts import decode_reply

    remote = route in ("untracked", "remote")
    tracked = route != "untracked"
    target = SshTarget("cluster") if remote else LocalTarget()
    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else None
    path = tmp_path / "out"
    path.write_text("previous output")
    files = (FileManifest(outputs=named_outputs(stdout=FileEntry(path, "/remote/out"),
        stderr=FileEntry(remote_path="/remote/err")), mapping=FileMapping(tmp_path, "/remote"))
        if remote else FileManifest())
    record = RunRecord.new(directory=tmp_path, remote_directory="/remote" if remote else None,
        target=target, backend=execution_configuration(SupervisedBackend).backend,
        files=files, detached=True, processing_required=remote)
    if tracked:
        record = manager.store.save(record)
    record = record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="native")
    record = record.update_files(file_state=RunFileState.WAITING)
    calls, seen, delivered, acknowledged = [], [], [], []
    terminal = ({"state": "failed", "return_code": 7, "failure_phase": "execution", "error": "program failed"}
                if route == "refresh" else {"state": "finished", "return_code": 0})
    facts = (terminal if route == "commit_failure" else {"state": "unknown", "error": "observer disconnected",
                **({"file_error": "output unavailable"} if route == "remote" else {})})

    def unexpected(*args, **kwargs):
        pytest.fail("Unknown or deferred remote results must not start collection")

    async def follow(target, operation, identity, receive, **options):
        assert operation.method == "follow" and identity == "native"
        calls.append(identity)
        if remote:
            for role, name in (("stdout", "out"), ("stderr", "err")):
                assert options[role + "_path"] == "/remote/" + name
                assert options[role + "_offset"] == 0
                receive(name.encode(), name)
        return decode_reply(dict(facts, output_drained=True) if not remote else facts)

    def call(target, operation, identity):
        assert not remote
        if operation.method == "status":
            assert identity == ["native"]
            return [terminal]
        assert operation.method == "acknowledge" and identity == "native"
        acknowledged.append(identity)
        return True

    monkeypatch.setattr(type(target), "follow", follow)
    monkeypatch.setattr(type(target), "call", unexpected if remote else call)
    if remote:
        monkeypatch.setattr(SshTarget, "call_stream", unexpected)
        monkeypatch.setattr(file_session_module, "validate_collection", unexpected)

    options = dict(callback=lambda *pair: delivered.append(pair),
                   output_listener=(lambda text, kind: seen.append((text, kind))) if remote else None,
                   process_result=unexpected if remote else None)
    run = manager.attach(record, **options) if tracked else Run(record=record, **options)
    assert run.record == record and not calls and not seen
    if route == "commit_failure":
        attempted = []
        def fail_commit(record, updater):
            attempted.append(updater(record).state)
            raise OSError("history unavailable")
        monkeypatch.setattr(manager.store, "_update", fail_commit)
        with pytest.raises(OSError, match="history unavailable"):
            run.wait()
        assert attempted == [RunState.FINISHED]
        assert manager.store.get(record.id) == record and not acknowledged
        return

    outcome = run.wait()
    saved = run.record
    assert (outcome.state, outcome.return_code, outcome.files) == (RunState.UNKNOWN, None, None)
    assert outcome.input_file is outcome.output_file is outcome.error_file is None
    assert run.result is outcome and saved.message == "observer disconnected"
    assert saved.failure_phase is None and saved.files == files
    assert saved.file_state == RunFileState.WAITING and saved.finished_at is None
    assert calls == ["native"] and delivered == [(saved, outcome)] and not acknowledged
    if remote:
        assert seen == [("out", "out"), ("err", "err")] and path.read_text() == "previous output"
    if tracked:
        assert manager.store.get(record.id) == saved
    if route == "remote":
        assert saved.file_message == "output unavailable"
    elif route == "untracked":
        for status in (ExecutionStatus(RunState.RUNNING), ExecutionStatus(RunState.UNKNOWN),
                       ExecutionStatus(RunState.FINISHED, return_code=0)):
            monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", lambda *a: ((0, status),))
            assert run.refresh() == status.state
            assert run.record.files == files and path.read_text() == "previous output"
        assert run.file_state == RunFileState.FINALIZING and run.record.return_code == 0
    else:
        facts = terminal
        if route == "refresh":
            run.refresh()
            current = run.record
        else:
            second = manager.attach(saved, **options)
            new_result = second.wait()
            current = second.record
        assert delivered == ([(saved, outcome)] if route == "refresh" else [(saved, outcome), (current, new_result)])
        assert current == manager.store.get(record.id)
        expected, _ = decode_reply(terminal)
        assert (current.state, current.return_code, current.failure_phase, current.message) == (
            expected.state, expected.return_code, expected.failure_phase, expected.message)
        assert current.files.outputs.captured_at is not None and acknowledged == ["native"]
        assert run.result is outcome and outcome.state == RunState.UNKNOWN
        with pytest.raises(RuntimeError, match="observation already completed"):
            run.wait()
        assert (run if route == "refresh" else second).cancel() is None
