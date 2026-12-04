"""The execution outcome and client file lifecycle are independent."""

from tests._helpers import assert_observation_available, forbidden, released_call, wait_until

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
import os
import sys

import pytest

import kkrunner.client.file_session as file_session_module
from kkrunner import ExecutionSpec, MemoryRunStore, Run, RunFileState, RunManager, RunState, RunStore
from kkrunner.backends import DirectBackend, SupervisedBackend
from kkrunner.execution import ExecutionStatus, FailurePhase
from kkrunner.files import FileEntry, FileManifest, FileMapping, OutputFiles
from kkrunner.runs import DuplicateSubmissionError, observation as run_observation
from kkrunner.runs.records import RunRecord
from kkrunner.targets import LocalTarget, SshTarget
from ._helpers import (
    capture_output_fixture, configured_run, execution_configuration, input_version,
    named_outputs, reserve_submitting, save_snapshot, selected_outputs,
)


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

    unexpected = forbidden("Cancellation must not collect files, query status or acknowledge results")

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

@pytest.mark.parametrize("decision", ["launch_failure", "captured", "pending", "late_publication"])
def test_known_collection_decision_needs_no_filesystem_session(tmp_path, monkeypatch, decision):
    from kkrunner.files.availability import capture_local_manifest
    from kkrunner.targets import target_from_dict

    files = FileManifest(outputs=OutputFiles(declarations=(FileEntry(tmp_path / "out"),), stdout_index=0))
    target = target_from_dict({"kind": "retired-transport", "host": "cluster"})
    manager = RunManager(RunStore(tmp_path / "runs"))
    if decision == "launch_failure":
        (tmp_path / "out").write_text("stale output")
    if decision == "captured":
        files = capture_local_manifest(files.with_outputs(files.outputs.publish_results(pending=("skipped", None))))
    record = RunRecord.new(directory=tmp_path, files=files, target=target)
    record = manager.store.save(record)
    status = (ExecutionStatus(RunState.FAILED, failure_phase=FailurePhase.LAUNCH)
              if decision == "launch_failure" else
              ExecutionStatus(RunState.FINISHED, return_code=0, output_pending=decision == "late_publication"))
    record = record.update_native(status)

    unexpected = forbidden("The committed producer decision needs no filesystem collection")

    monkeypatch.setattr(file_session_module, "validate_collection", unexpected)
    if decision == "pending":
        with pytest.raises(ValueError, match="available target"):
            manager.collect_files(record)
        from kkrunner.runs.processing import ProcessingPending

        run = manager.attach(record)
        with pytest.raises(ProcessingPending, match="available target"):
            run.wait()
        assert run.record == record == manager.store.get(record.id)
        assert_observation_available(manager.store, record)
    else:
        if decision in ("launch_failure", "late_publication"):
            if decision == "launch_failure":
                monkeypatch.setattr("kkrunner.client.backend_execution.acknowledge_native", unexpected)
            later = (ExecutionStatus(RunState.CANCELLED) if decision == "launch_failure" else
                     ExecutionStatus(RunState.FINISHED, return_code=0, file_error="publisher failed"))
            update = manager.store._update
            def refine(record, updater):
                RunStore(manager.store.directory).get(record.id).update_native(later)
                return update(record, updater)
            monkeypatch.setattr(manager.store, "_update", refine)
        if decision == "launch_failure":
            confirmed = run_observation.apply_file_observation(record)
            assert confirmed.state == RunState.CANCELLED
        else:
            confirmed = manager.collect_files(record)
        if decision == "late_publication":
            assert confirmed.state == RunState.FINISHED and confirmed.return_code == 0
            assert confirmed.file_state == RunFileState.FAILED
            assert confirmed.file_failure_phase == FailurePhase.OUTPUT and confirmed.file_message == "publisher failed"
            assert confirmed.files.outputs.stdout.availability_state == "failed"
            assert confirmed == manager.store.get(record.id)
            return
        assert confirmed.file_state == RunFileState.DONE
        assert confirmed.files.outputs.stdout.availability_state == "skipped"
        if decision == "launch_failure":
            assert confirmed.files.outputs.captured_at is None
            assert not confirmed.files.outputs.versions_by_path()
            assert (tmp_path / "out").read_text() == "stale output"
        # Confirmed native facts never require another file reservation after settlement.
        monkeypatch.setattr(run_observation, "file_ownership", unexpected)
        for pending in (False, None):
            assert run_observation.apply_file_observation(confirmed, status=ExecutionStatus(
                confirmed.state, confirmed.return_code, output_pending=pending)) == confirmed


@pytest.mark.parametrize("mode", ["raw", "tracked", "durable", "processor", "validator", "mutated"])
def test_local_content_identity_for_regular_and_tree_members_depends_on_consumer(tmp_path, monkeypatch, mode):
    from pathlib import Path
    from kkrunner.files import queries, versions
    from kkrunner import FileSpec

    mutated = mode == "mutated"
    source, output = tmp_path / "input.dat", tmp_path / "out"
    if not mutated:
        source.write_text("input")
    tree = tmp_path / "tree"
    child = tree / "child"
    child.mkdir(parents=True)
    member = child / "data"
    member.write_text("payload")
    if mode == "durable" and os.name != "posix":
        pytest.skip("Durable directory synchronization requires POSIX")
    manager = (RunManager(RunStore(tmp_path / "runs")) if mode == "durable" else
               RunManager(MemoryRunStore()) if mode in ("tracked", "mutated") else False)
    hashed, events = [], []
    original = queries.observe_file_contents
    observation = queries.file_observation

    def observe(path, *args, **kwargs):
        result = original(path, *args, **kwargs)
        if kwargs.get("sync"):
            if kwargs.get("digest", True):
                hashed.append(Path(path).name)
            events.append(("sync", Path(path)))
        return result

    def capture(path, fingerprint, *, digest=False):
        if digest:
            hashed.append(Path(path).name)
        return observation(path, fingerprint, digest=digest)

    monkeypatch.setattr(queries, "observe_file_contents", observe)
    monkeypatch.setattr(queries, "file_observation", capture)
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
    command = "from pathlib import Path; assert Path('tree/child/data').is_file(); print('output')"
    if mutated:
        command += "; assert Path('input.dat').read_text() == 'input'; Path('input.dat').write_text('changed'); Path('tree/child/data').write_text('changed'); Path('cache').write_text('new cache')"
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
    capture_event = [("capture", output)] if manager else []
    assert sorted(events[:len(expected_sync)]) == sorted(expected_sync)
    assert events[len(expected_sync):] == capture_event
    assert run.record.durable is (mode == "durable")
    assert output.read_text() == "output\n"
    if mode == "tracked":
        from kkrunner.files import FileVersion
        from kkrunner.runs.processing import captured_outcome

        record, files = run.record, run.record.files
        def primary(**changes):
            return captured_outcome(replace(record, files=replace(files, **changes))).input_file

        assert primary(input_declarations=(FileEntry(source),), input_members=()) is None
        old = files.input
        source.write_text("new input")
        current = replace(old, version=FileVersion.capture(source))
        for members, expected in (((replace(current, local_path=str(tmp_path / "other")),), None),
                                  ((old, current), None), ((current, old), str(source))):
            assert primary(input_members=members) == expected

        sibling = FileEntry(tmp_path / "tree-sibling", kind="directory", availability_state="available")
        members = (*files.inputs, sibling)
        def directory_input():
            return primary(input_path=str(tree), input_members=members)

        assert directory_input() == str(tree)
        moved = tree.rename(tmp_path / "moved")
        assert directory_input() is None
        moved.rename(tree)
        moved = child.rename(tmp_path / "moved")
        child.symlink_to(moved, target_is_directory=True)
        assert directory_input() is None
        child.unlink()
        moved.rename(child)
        member.write_text("changed")
        assert directory_input() is None


@pytest.mark.parametrize("route, state, code, producer_error, cleanup, collect", [
    ("cancelled", RunState.CANCELLED, None, None, False, True),
    ("sync_failure", RunState.FAILED, 17, None, False, True),
    ("shared_failure", RunState.FAILED, 17, None, False, True),
    ("remote_failure", RunState.FINISHED, 0, None, False, True),
    *(("missing", state, code, None, False, True) for state, code in (
        (RunState.FINISHED, 0), (RunState.FINISHED, 1),
        (RunState.CANCELLED, None), (RunState.FAILED, None))),
    ("output_error", RunState.FINISHED, 0, "not published", False, True),
    ("output_error", RunState.FINISHED, 0, "publisher lost", True, False),
    ("output_error", RunState.FINISHED, 0, "", True, True),
    ("cleanup", RunState.FINISHED, 0, None, True, True),
])
def test_collection_keeps_native_outcome_and_existing_file_diagnostics(
    tmp_path, monkeypatch, route, state, code, producer_error, cleanup, collect,
):
    from kkrunner.files import availability
    from kkrunner.runs.processing import finish_files

    tracked = route in ("cancelled", "sync_failure", "shared_failure", "remote_failure")
    remote = route in ("shared_failure", "remote_failure")
    manager = RunManager(RunStore(tmp_path / "runs")) if tracked else None
    client = execution_configuration(SupervisedBackend, target=SshTarget("cluster") if remote else None)
    path = tmp_path / "stdout"
    if tracked or producer_error is not None:
        path.write_text("diagnostic")
    files = FileManifest(outputs=named_outputs(
        () if tracked else (FileEntry(tmp_path / "optional.out", optional=True),),
        stdout=FileEntry(path, "/remote/stdout" if remote else None, availability_state="pending")),
        mapping=FileMapping(tmp_path, "/remote", shared_filesystem=route == "shared_failure") if remote else None)
    if producer_error is not None:
        previous = FileEntry(tmp_path / "old*", kind="pattern", availability_state="failed", availability_message="previous error")
        published = FileEntry(tmp_path / "published", availability_state="available")
        declaration = FileEntry(tmp_path / "result*", kind="pattern")
        ignored = FileEntry(tmp_path / "scratch", kind="pattern")
        remote_failed = FileEntry(remote_path="/remote/failed*", kind="pattern",
                                  availability_state="failed", availability_message="older error")
        cache_root = FileEntry(tmp_path / "cache", "/remote/cache", kind="tree")
        remote_root = FileEntry(remote_path="/remote/retained")
        files = files.with_outputs(replace(files.outputs,
            declarations=(*files.outputs.declarations, published, declaration, remote_failed),
            uncollected=(ignored,), caches=(cache_root, remote_root), failed_declarations=(("output", previous),)))
        skipped = files.outputs.publish_results(
            lambda entry: entry.with_availability("available") if entry.local_path == str(path) else entry,
            pending=("skipped", None))
        assert skipped.stdout.availability_state == "available" and published in skipped.entries
    record = RunRecord.new(directory=tmp_path, target=client.target, backend=client.backend,
        remote_directory="/remote" if remote else None, files=files, processing_required=tracked and not remote)
    if tracked:
        record = save_snapshot(record, store=manager.store, state=RunState.RUNNING,
                               file_state=RunFileState.WAITING, backend_id="native-job")
        def call(target, operation, *args, **kwargs):
            from kkrunner.files.queries import discover_manifest
            if route == "remote_failure" and operation.function is discover_manifest:
                return discover_manifest(*args, **kwargs)
            assert operation.method == "acknowledge" and args == ("native-job",) and not kwargs
            return True
        monkeypatch.setattr(type(client.target), "call", call)
    if remote:
        record = save_snapshot(record, files=files.with_outputs(files.outputs.publish_results(
            lambda entry: entry.with_availability("failed", "file observation failed") if entry.local_path == str(path) else entry)))
    if route == "sync_failure":
        from kkrunner.files import queries
        observe = queries.observe_file_contents
        def fail_sync(path, *args, **kwargs):
            if kwargs.get("sync"):
                raise OSError("cannot synchronize diagnostic")
            return observe(path, *args, **kwargs)
        monkeypatch.setattr(queries, "observe_file_contents", fail_sync)
    if cleanup or producer_error is not None:
        monkeypatch.setattr(file_session_module, "validate_collection",
            lambda *a, **k: pytest.fail("A known publication or cleanup failure must not start discovery"))
    phase = FailurePhase.EXECUTION if state == RunState.FAILED else None
    record = record.update_native(ExecutionStatus(state, return_code=code, failure_phase=phase,
                                                  message="native outcome", file_error=producer_error))
    close_error = OSError("close failed") if cleanup else None
    if tracked:
        saved = manager.collect_files(record)
        assert manager.store.get(record.id) == saved
    else:
        saved, error = finish_files(record, close_error=close_error, collect=collect)
        assert (error is not None) == (route != "missing" or code == 0)
    assert (saved.state, saved.return_code, saved.failure_phase, saved.message) == (
        state, code, phase, "native outcome")
    stdout = saved.files.outputs.stdout
    if route == "cancelled":
        assert saved.file_state == RunFileState.DONE and stdout.version.is_current(path)
    elif route == "missing":
        assert stdout.availability_state == ("failed" if code == 0 else "skipped")
    else:
        assert saved.file_state == RunFileState.FAILED
        assert (saved.files.outputs.captured_at is not None) == tracked
        assert stdout.availability_state == "failed"
        expected_phase, message = {
            "sync_failure": (FailurePhase.FILES, "cannot synchronize diagnostic"),
            "shared_failure": (FailurePhase.FILES, "file observation failed"),
            "remote_failure": (FailurePhase.FILES, "file observation failed"),
            "cleanup": (FailurePhase.DISCOVERY, "close failed"),
            "output_error": (FailurePhase.OUTPUT, producer_error),
        }[route]
        assert saved.file_failure_phase == expected_phase
        if tracked:
            assert message in saved.file_message
        else:
            assert str(error) == saved.file_message == message
            if producer_error is None:
                assert error is close_error
            else:
                assert stdout.availability_message == producer_error
                outputs = saved.files.outputs
                assert outputs.declarations is None and len(outputs.entries) == 3
                assert outputs.entries[-1] is published and outputs.uncollected == (ignored,)
                assert outputs.caches == (remote_root,)
                assert FileEntry(remote_path=cache_root.remote_path, kind="directory") not in tuple(saved.files.namespace_entries())
                assert outputs.failed_declarations == (("output", previous),
                    ("output", declaration.with_availability("failed", producer_error)), ("output", remote_failed),
                    ("cache", cache_root.with_availability("failed", producer_error)))
                assert saved.files.with_outputs(outputs.publish_results(pending=("failed", "different error"))) is saved.files
                assert files.outputs.stdout.availability_state == "pending" and files.outputs.failed_declarations == (("output", previous),)
    if route == "remote_failure":
        failed = save_snapshot(saved, state=RunState.FAILED, return_code=17,
            failure_phase=FailurePhase.EXECUTION, file_failure_phase=FailurePhase.FILES)
        competing = RunRecord.new(directory=tmp_path, target=failed.execution.target,
            remote_directory="/remote", files=failed.files)
        with manager.store.observation_lock(competing):
            reserved = manager.reserve(competing)
            assert manager.collect_files(failed) == failed
            assert manager.store.get(failed.id) == failed
            assert manager.store.get(reserved.id) == reserved
    if tracked or producer_error is not None:
        assert path.read_text() == "diagnostic"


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
    if not tracked:
        from kkrunner.runs.processing import finish_files
        with pytest.raises(ValueError, match="confirmed"):
            finish_files(record)
    calls, seen, delivered, acknowledged = [], [], [], []
    terminal = ({"state": "failed", "return_code": 7, "failure_phase": "execution", "error": "program failed"}
                if route == "refresh" else {"state": "finished", "return_code": 0})
    facts = (terminal if route == "commit_failure" else {"state": "unknown", "error": "observer disconnected",
                **({"file_error": "output unavailable"} if route == "remote" else {})})

    unexpected = forbidden("Unknown or deferred remote results must not start collection")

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
