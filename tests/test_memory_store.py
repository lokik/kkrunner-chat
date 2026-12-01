"""Memory and disk stores share identity rules, not persistence."""
from tests._helpers import reserve_submitting
from ._helpers import input_version
from tests._helpers import execution_configuration, configured_run

from kkrunner import FilePlan
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest

from ._helpers import save_snapshot, dated_id

from kkrunner.execution import ExecutionStatus
from kkrunner import RunFileState
from kkrunner import MemoryRunStore, RunManager, RunState, RunStore
from kkrunner.files import FileEntry, FileManifest, OutputFiles
from kkrunner.runs import DuplicateSubmissionError, RunRecord


@pytest.mark.parametrize("memory", [False, True])
def test_record_owner_and_serialization(tmp_path, memory):
    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = RunRecord.new(store=manager.store, directory=tmp_path)
    assert record.store is store
    assert store.runs() == ()
    saved = store.save(record)
    assert store.get(record.id).store is store
    assert store.runs()[0].store is store
    assert replace(saved, message="test").store is store
    assert "store" not in saved.to_dict()
    restored = RunRecord.from_dict(saved.to_dict())
    assert restored == saved and restored.store is None
    other = MemoryRunStore()
    assert other.save(restored).store is other
    with pytest.raises(ValueError):
        store.update(saved, lambda r: replace(r, metadata={"changed": True}))
    store.forget(saved, force=True)
    with pytest.raises(FileNotFoundError):
        store.update(saved, lambda r: r)


def test_disk_store_updates_do_not_lock_unrelated_records(tmp_path):
    from threading import Event
    from kkrunner.support.file_locks import FileLock

    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    first, second = (store.save(RunRecord.new(store=manager.store, directory=tmp_path)) for _ in range(2))
    entered, release = Event(), Event()

    def hold_update(current):
        entered.set()
        assert release.wait(10)
        return replace(current, message="first update")

    with ThreadPoolExecutor(max_workers=2) as pool:
        held = pool.submit(store.update, first, hold_update)
        try:
            assert entered.wait(5)
            # The transaction must still exclude a second writer of this ID.
            contender = FileLock(store._run_lock_path(first.id))
            assert not contender.acquire(blocking=False)
            independent = pool.submit(store.update, second,
                                      lambda current: replace(current, message="second update"))
            updated = independent.result(timeout=5)
            assert updated.message == "second update"
            assert store.get(second.id) == updated
        finally:
            release.set()
        assert held.result(timeout=5).message == "first update"


def test_disk_submission_lock_does_not_block_independent_record_updates(tmp_path):
    store = RunStore(tmp_path / "runs")
    record = store.save(RunRecord.new(store=store, directory=tmp_path))

    with ThreadPoolExecutor(max_workers=1) as pool:
        with store.submission_lock():
            future = pool.submit(store.update, record,
                                 lambda current: replace(current, message="native progress"))
            assert future.result(timeout=5).message == "native progress"


def test_atomic_conflicts_between_stores(tmp_path):
    disk, memory = RunStore(tmp_path / "runs"), MemoryRunStore()
    a = RunManager(disk, conflict_stores=[memory])
    b = RunManager(memory, conflict_stores=[disk])
    files = FileManifest(outputs=OutputFiles(stdout=FileEntry(str(tmp_path / "out"))))
    barrier = Barrier(2)

    def reserve(manager):
        record = RunRecord.new(store=manager.store, directory=tmp_path, files=files)
        barrier.wait(timeout=5)
        try:
            return reserve_submitting(manager, record)
        except DuplicateSubmissionError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(reserve, (a, b)))
    assert sum(r is not None for r in results) == 1
    assert len(disk.runs(active=True)) + len(memory.runs(active=True)) == 1


def test_foreign_record_update_uses_owner(tmp_path):
    disk, memory = RunStore(tmp_path / "runs"), MemoryRunStore()
    a = RunManager(disk, conflict_stores=[memory])
    b = RunManager(memory, conflict_stores=[disk])
    # Deliberately use the same id in both stores.
    disk_record = RunRecord.new(store=a.store, directory=tmp_path, run_id=dated_id("same"))
    memory_record = RunRecord.new(store=b.store, directory=tmp_path, run_id=dated_id("same"))
    disk.save(disk_record)
    memory.save(memory_record)
    updated = memory_record.update_native(ExecutionStatus(RunState.SUBMITTING))
    assert updated.store is memory
    assert disk.get(dated_id("same")).state == RunState.NEW
    assert memory.get(dated_id("same")).state == RunState.SUBMITTING


@pytest.mark.parametrize("first_memory", [False, True])
def test_explicit_conflict_refresh_uses_foreign_store(tmp_path, monkeypatch, first_memory):
    disk, memory = RunStore(tmp_path / "runs"), MemoryRunStore()
    a = RunManager(disk, conflict_stores=[memory])
    b = RunManager(memory, conflict_stores=[disk])
    first, second = (b, a) if first_memory else (a, b)
    files = FileManifest(outputs=OutputFiles(stdout=FileEntry(str(tmp_path / "out"))))
    from kkrunner.backends import SupervisedBackend

    client = execution_configuration(SupervisedBackend)
    old = reserve_submitting(first, RunRecord.new(store=first.store,
        directory=tmp_path, files=files, backend=client.backend,
        target=client.target, submission_key="old-submission",
    ))
    (tmp_path / "out").write_text("completed")
    operations = []
    original = type(client.target).call

    def invoke(target, operation, *args, **kwargs):
        name = operation.method
        if name not in ("recover", "status", "acknowledge_submission", "acknowledge"):
            return original(target, operation, *args, **kwargs)
        identity = args[0]
        operations.append(name)
        if name == "recover":
            assert identity == "old-submission"
            return {"remote_id": "old-job", "directory": str(tmp_path)}
        if name == "status":
            assert identity == ["old-job"]
            return [{"state": "finished", "return_code": 0}]
        assert name in ("acknowledge_submission", "acknowledge")
        assert identity == ("old-submission" if name == "acknowledge_submission" else "old-job")
        return True

    monkeypatch.setattr(type(client.target), "call", invoke)
    proposed = RunRecord.new(store=second.store, directory=tmp_path, files=files)
    with pytest.raises(DuplicateSubmissionError) as error:
        reserve_submitting(second, proposed)
    assert operations == []
    assert first.store.get(old.id) == old
    second.refresh(error.value.conflicts)
    new = reserve_submitting(second, proposed)
    assert new.store is second.store
    recovered = first.store.get(old.id)
    assert recovered.state == RunState.FINISHED
    assert recovered.file_state == RunFileState.DONE
    assert recovered.execution.backend_id == "old-job"
    assert operations == ["recover", "acknowledge_submission", "status", "acknowledge"]
    assert second.store.get(new.id).state == RunState.SUBMITTING

def test_inspect_and_forget_foreign_conflict(tmp_path):
    disk, memory = RunStore(tmp_path / "runs"), MemoryRunStore()
    a = RunManager(disk, conflict_stores=[memory])
    b = RunManager(memory, conflict_stores=[disk])
    files = FileManifest(outputs=OutputFiles(stdout=FileEntry(str(tmp_path / "out"))))
    active = reserve_submitting(b, RunRecord.new(store=b.store, directory=tmp_path, files=files))
    proposed = RunRecord.new(store=a.store, directory=tmp_path, files=files)
    assert a.conflicts(proposed) == (active,)
    a.forget(active, force=True)
    assert a.conflicts(proposed) == ()
    assert disk.runs() == ()

def test_session_record_json_roundtrip_with_file_version(tmp_path):
    import json
    from kkrunner.files.versions import FileVersion
    path = tmp_path / "input"
    path.write_text("test")
    store = MemoryRunStore()
    record = RunRecord.new(store=store,
        directory=tmp_path, files=FileManifest(inputs_materialized=True, inputs=(FileEntry(path, version=FileVersion.capture(path)),)),
    )
    restored = RunRecord.from_dict(json.loads(json.dumps(record.to_dict())))
    assert restored == record
    assert restored.store is None

@pytest.mark.parametrize("detached", [False, True])
def test_run_exposes_actual_detached_policy(tmp_path, detached):
    from kkrunner import ExecutionSpec, Run

    client = execution_configuration()
    spec = ExecutionSpec(["unused"], file_plan=FilePlan(directory=tmp_path))
    run = configured_run(client, spec, tracked=RunManager(MemoryRunStore()), detached=detached)
    assert run.detached is detached
    assert run.record.detached is detached
    assert RunRecord.from_dict(run.record.to_dict()).detached is detached
    run.close()


@pytest.fixture(params=["disk", "memory"])
def store(request, tmp_path):
    return RunStore(tmp_path / "store") if request.param == "disk" else MemoryRunStore()


@pytest.mark.parametrize("bad_id", ["", ".", "..", "a/b", "a\\b", 123, None])
def test_store_validates_ids(store, bad_id):
    with pytest.raises(ValueError):
        store.get(bad_id)


def test_store_contract(store, tmp_path):
    from kkrunner.runs import ActiveRunDeletionError
    manager = RunManager(store)
    first = store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    second = save_snapshot(manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path)), state=RunState.FAILED, file_state=RunFileState.DONE)
    with pytest.raises(ValueError, match="already exists"):
        store.save(first)
    assert store.runs(active=True) == (first,)
    assert store.runs(active=False) == (second,)
    assert store.runs(newest=True, limit=1) == (second,)
    assert store.runs(limit=0) == ()
    with pytest.raises(ValueError):
        store.runs(limit=-1)
    for reference in (first.id, first):
        with pytest.raises(ActiveRunDeletionError, match="Use force=True"):
            store.forget(reference)
        with pytest.raises(TypeError, match="force must be a bool"):
            store.forget(reference, force=1)
    assert store.get(first.id) == first
    latest = store.update(first, lambda current: replace(current, message="new observation"))
    # A no-op updater receives the authoritative snapshot even if its caller
    # holds an older observation of the same run.
    assert store.update(first, lambda current: current) == latest
    assert store.get(first.id) == latest
    lock = store.observation_lock(first)
    assert lock.acquire(blocking=False)
    try:
        assert not store.observation_lock(first).acquire(blocking=False)
    finally:
        lock.release()
    store.forget(first, force=True)
    with pytest.raises(FileNotFoundError):
        store.get(first.id)


def test_conflicting_ids_have_distinct_file_details(tmp_path):
    a = RunManager(MemoryRunStore())
    b = RunManager(RunStore(tmp_path / "runs"))
    proposed = RunRecord.new(store=a.store, directory=tmp_path)
    one = RunRecord.new(store=a.store, directory=tmp_path, run_id=dated_id("same"))
    two = RunRecord.new(store=b.store, directory=tmp_path, run_id=dated_id("same"))
    from kkrunner.runs.conflicts import FileConflict
    first = (FileConflict('local', 'one', 'write', 'one', 'read'),)
    second = (FileConflict('local', 'two', 'write', 'two', 'read'),)
    error = DuplicateSubmissionError(proposed, ((one, first), (two, second)))
    assert error.file_conflicts == {one.key: first, two.key: second}


def test_file_operations_follow_record_owner(tmp_path):
    from kkrunner.files import FileVersion
    path = tmp_path / "input"
    path.write_text("test")
    disk, memory = RunStore(tmp_path / "runs"), MemoryRunStore()
    a, b = RunManager(disk), RunManager(memory)
    other = disk.save(RunRecord.new(store=a.store, directory=tmp_path, run_id=dated_id("same")))
    other = save_snapshot(other, state=RunState.FAILED, file_state=RunFileState.DONE)
    record = b.store.save(RunRecord.new(store=b.store, directory=tmp_path, run_id=dated_id("same"), files=FileManifest(
        input_path=str(path),
        inputs_materialized=True, inputs=(FileEntry(path, version=FileVersion.capture(path)),),
    )))
    record = save_snapshot(record, state=RunState.FAILED, file_state=RunFileState.DONE)
    recovered = a.retrieve_result_files(record)
    assert recovered.store is memory
    assert input_version(recovered.files, path).is_current()
    selected = a.retrieve_result_files(dated_id("same"))
    assert selected.store is disk
    assert selected.files.inputs == ()
    # File helpers must not retain an independently configured default store.
    recovered = RunManager().retrieve_result_files(record)
    assert recovered.store is memory
    assert input_version(recovered.files, path).is_current()



@pytest.mark.parametrize("by_id", [False, True])
@pytest.mark.parametrize("operation", ["retrieve_result_files", "collect_files", "mark_failed"])
def test_history_edits_read_current_bound_record_under_ownership(store, tmp_path, monkeypatch, by_id, operation):
    manager = RunManager(store)
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    stale = save_snapshot(record, state=RunState.RUNNING,
                               execution=record.execution.submitted("native"))
    current = save_snapshot(stale, state=RunState.FINISHED, file_state=RunFileState.DONE, return_code=0)
    original_get = store.get
    owner = store.observation_lock(stale)
    reads = []

    def get(run_id):
        assert not owner.acquire(blocking=False), "Read must be under observation ownership"
        reads.append(run_id)
        return original_get(run_id)

    monkeypatch.setattr(store, "get", get)
    assert getattr(manager, operation)(stale.id if by_id else stale) == current
    assert reads == [stale.id]


def test_foreign_postprocessing_retry_keeps_owner(tmp_path):
    from kkrunner.runs import FailurePhase
    from kkrunner.files.availability import capture_result_files
    disk, memory = RunStore(tmp_path / "runs"), MemoryRunStore()
    a, b = RunManager(disk), RunManager(memory)
    disk.save(RunRecord.new(store=a.store, directory=tmp_path, run_id=dated_id("same")))
    out = tmp_path / "out"
    out.write_text("result")
    record = b.store.save(RunRecord.new(store=b.store, directory=tmp_path, run_id=dated_id("same"), processing_required=True,
                          files=FileManifest(outputs=OutputFiles(stdout=FileEntry(str(out))))))
    record = save_snapshot(
        record,
        state=RunState.FINISHED,
        return_code=0,
        file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.POSTPROCESSING,
        files=capture_result_files(record.files),
    )
    assert a.retry_postprocessing(record, lambda outcome: "parsed") == "parsed"
    assert memory.get(record.id).state == RunState.FINISHED
    assert disk.get(record.id).state == RunState.NEW


def test_foreign_attach_observes_and_completes_in_own_store(tmp_path):
    import sys
    from kkrunner import ExecutionSpec, Run
    from kkrunner.backends import DirectBackend

    disk, memory = RunStore(tmp_path / "runs"), MemoryRunStore()
    a, b = RunManager(disk), RunManager(memory)
    marker, gate = tmp_path / "done", tmp_path / "gate"
    spec = ExecutionSpec(
        (sys.executable, "-c",
         "import pathlib,time; gate=pathlib.Path(%r); deadline=time.monotonic()+8; "
         "exec('while not gate.exists() and time.monotonic()<deadline: time.sleep(.02)'); "
         "pathlib.Path(%r).write_text('done')" % (str(gate), str(marker))),
        file_plan=FilePlan(directory=str(tmp_path), output_file=str(tmp_path / "out")),
    )
    disk.save(RunRecord.new(store=a.store, directory=tmp_path, run_id=dated_id("same")))
    run = configured_run(execution_configuration(DirectBackend), spec, tracked=b,
                     detached=True, run_id=dated_id("same"))
    run.submit()
    try:
        run.stop_observation()
        run.wait()
        record = memory.get(run.id)
        assert record.state == RunState.UNKNOWN and record.detached
        attached = a.attach(record)
        lock = memory.observation_lock(record)
        assert lock.acquire(blocking=False)
        try:
            peer = b.attach(record)
            with pytest.raises(RuntimeError, match="A live client owns this run"):
                peer.wait()
            assert b.refresh((record,))[0] == memory.get(record.id)
        finally:
            lock.release()
            peer.close()
        gate.touch()
        attached.wait()
        assert memory.get(dated_id("same")).state == RunState.FINISHED
        assert disk.get(dated_id("same")).state == RunState.NEW
        assert marker.exists()
        assert lock.acquire(blocking=False)
        lock.release()
    finally:
        gate.touch()



def test_attach_does_not_create_client_until_observation_is_claimed(store, tmp_path, monkeypatch):
    manager = RunManager(store)
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    stale = save_snapshot(record, state=RunState.RUNNING,
                               execution=record.execution.submitted("native"))
    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", lambda _: pytest.fail("No observer can be opened"))
    with store.observation_lock(stale):
        attached = manager.attach(stale)
        with pytest.raises(RuntimeError, match="A live client owns this run"):
            attached.wait()

    save_snapshot(stale, state=RunState.FINISHED, file_state=RunFileState.DONE, return_code=0)
    assert attached.wait().return_code == 0
    with pytest.raises(RuntimeError, match="already finalized"):
        manager.attach(stale)
    owner = store.observation_lock(stale)
    assert owner.acquire(blocking=False)
    owner.release()


@pytest.mark.parametrize("memory", [False, True])
def test_failed_wait_lookup_releases_observation_claim(tmp_path, monkeypatch, memory):
    from kkrunner.backends import DirectBackend

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    client = execution_configuration(DirectBackend)
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, target=client.target,
                                backend=client.backend, detached=True))
    record = save_snapshot(record, state=RunState.RUNNING,
                                execution=record.execution.submitted("native"))
    attached = manager.attach(record)

    def fail(run_id):
        assert run_id == record.id
        lock = store.observation_lock(record)
        assert not lock.acquire(blocking=False)
        raise OSError("cannot load current record")

    with monkeypatch.context() as patch:
        patch.setattr(store, "get", fail)
        with pytest.raises(OSError, match="cannot load current record"):
            attached.wait()
    lock = store.observation_lock(record)
    assert lock.acquire(blocking=False)
    lock.release()
    save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE, return_code=0)
    assert attached.wait().return_code == 0


def test_failed_direct_observation_needs_no_file_session_before_releasing_claim(tmp_path, monkeypatch):
    from kkrunner.backends import DirectBackend

    store = MemoryRunStore()
    manager = RunManager(store)
    client = execution_configuration(DirectBackend)
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, target=client.target,
                                backend=client.backend, detached=True))
    record = save_snapshot(record, state=RunState.RUNNING,
                                execution=record.execution.submitted("native"))
    def unexpected(*args, **kwargs):
        pytest.fail("Native observation must not open or close a file session")

    def status(*executions):
        assert executions == (record.execution,)
        return (ExecutionStatus(RunState.RUNNING),)

    def fail(self, **kwargs):
        raise OSError("observer configuration failed")

    monkeypatch.setattr("kkrunner.client.backend_execution.status_executions", status)
    from kkrunner.runs import run as run_module
    monkeypatch.setattr(run_module, "finish_files", unexpected)
    monkeypatch.setattr(run_module, "_close_distinct", unexpected)
    run = manager.attach(record)
    monkeypatch.setattr(type(run), "_configure_observation", fail)
    assert not hasattr(run, "_file_session")
    with pytest.raises(OSError, match="observer configuration failed"):
        run.wait()
    assert not hasattr(run, "_file_session")
    lock = store.observation_lock(record)
    assert lock.acquire(blocking=False)
    lock.release()


@pytest.mark.parametrize("field, message", [
    ("submission_key", "Submission key"),
    ("backend_id", "Backend identity"),
    ("target", "Execution target and backend configuration"),
    ("backend", "Execution target and backend configuration"),
])
def test_execution_identity_is_enforced_by_store(store, tmp_path, field, message):
    manager = RunManager(store)
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, submission_key="submission"))
    record = save_snapshot(record, state=RunState.RUNNING,
                                execution=record.execution.submitted("job"))
    from kkrunner.backends.config import BackendConfig
    from kkrunner.targets import SshTarget

    value = {"target": SshTarget("another-host"), "backend": BackendConfig("kkrunner")}.get(
        field, "different",
    )
    invalid = replace(record.execution, **{field: value})
    with pytest.raises(ValueError, match=message):
        store.update(record, lambda current: replace(current, execution=invalid))
    assert store.get(record.id) == record


def test_unchanged_file_availability_keeps_history_timestamp(store, tmp_path):
    from kkrunner.runs.files import _update_file_availabilities

    manager = RunManager(store)
    output = str(tmp_path / "output")
    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(stdout=FileEntry(output, availability_state="pending"))),
    ))
    record = save_snapshot(record, state=RunState.FAILED, file_state=RunFileState.DONE)
    failed = _update_file_availabilities(record, {output: ("failed", "missing")})
    assert failed.files.outputs.stdout.availability_state == "failed"
    assert _update_file_availabilities(failed, {output: ("failed", "missing")}) == failed
    assert store.get(record.id) == failed
    restored = _update_file_availabilities(failed, {output: ("available", None)})
    assert restored.files.outputs.stdout.availability_state == "available"
    assert restored.files.outputs.stdout.availability_message is None
    assert store.get(record.id) == restored


def test_only_save_creates_record(store, tmp_path):
    manager = RunManager(store)
    record = RunRecord.new(store=manager.store, directory=tmp_path)
    with pytest.raises(FileNotFoundError):
        store.update(record, lambda current: pytest.fail("Missing record reached updater"))
    with pytest.raises(FileNotFoundError):
        record.update_native(ExecutionStatus(RunState.RUNNING))
    with pytest.raises(FileNotFoundError):
        manager.collect_files(record)
    assert store.runs() == ()
    saved = store.save(record)
    assert store.update(saved, lambda current: current) == saved
    store.forget(saved, force=True)
    with pytest.raises(FileNotFoundError):
        store.update(record, lambda current: current)
    with pytest.raises(FileNotFoundError):
        manager.collect_files(record)
    assert store.runs() == ()


def test_reused_id_rejects_stale_record(store, tmp_path):
    manager = RunManager(store)
    old = store.save(RunRecord.new(store=manager.store, directory=tmp_path, run_id=dated_id("reused")))
    store.forget(old, force=True)
    new = store.save(replace(RunRecord.new(store=manager.store, directory=tmp_path, run_id=old.id),
                             created_at=old.created_at[:10] + "T00:00:00+00:00"))
    with pytest.raises(ValueError, match="different persistent identity"):
        store.update(old, lambda current: pytest.fail("Stale record reached updater"))
    with pytest.raises(ValueError, match="different persistent identity"):
        manager.collect_files(old)
    with pytest.raises(ValueError, match="different persistent identity"):
        manager.forget(old, force=True)
    with pytest.raises(ValueError, match="different persistent identity"):
        store.forget(old, force=True)
    from kkrunner.runs.stores import resolve_record
    with pytest.raises(ValueError, match="different persistent identity"):
        resolve_record(old, store)
    assert resolve_record(new.id, store) == new
    assert store.get(new.id) == new


@pytest.mark.parametrize("active", [None, False])
def test_history_listing_uses_latest_state_when_run_moves_during_scan(tmp_path, monkeypatch, active):
    directory = tmp_path / "runs"
    reader = RunStore(directory)
    writer = RunStore(directory)
    manager = RunManager(writer)
    running = save_snapshot(
        manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path)), state=RunState.RUNNING,
    )
    enumerate_records = reader._records_in_directory
    completed = []

    def observe(directory, **kwargs):
        records = tuple(enumerate_records(directory, **kwargs))
        if directory == reader._active_directory:
            assert records == (running,)
            completed.append(save_snapshot(
                running, state=RunState.FINISHED, file_state=RunFileState.DONE, return_code=0,
            ))
        return records

    monkeypatch.setattr(reader, "_records_in_directory", observe)
    assert reader.runs(active=active) == tuple(completed)
    assert len(completed) == 1
    assert completed[0].state == RunState.FINISHED
    assert completed[0].file_state == RunFileState.DONE
    assert not completed[0].is_active



@pytest.mark.parametrize("first_write,second_write,expected", [
    (False, False, False), (True, False, True),
    (False, True, True), (True, True, True),
])
@pytest.mark.parametrize("remote", [False, True])
def test_conflict_decision_and_details_share_access_rules(tmp_path, first_write, second_write, expected, remote):
    from kkrunner.files.manifest import FileMapping
    from kkrunner.runs.conflicts import conflicting_files, submission_conflicts
    from kkrunner.targets import SshTarget

    manager = RunManager(MemoryRunStore())
    records = []
    for index, write in enumerate((first_write, second_write)):
        local = tmp_path / (str(index) if remote else "shared")
        target_path = "/work/result.dat" if remote else None
        entry = FileEntry(local / "result.dat", target_path)
        mapping = FileMapping(local, "/work") if remote else None
        files = FileManifest(
            inputs=() if write else (entry,),
            outputs=OutputFiles((entry,) if write else ()),
            mapping=mapping, input_sync="never",
        )
        records.append(RunRecord.new(store=manager.store,
            directory=local, files=files,
            target=SshTarget("cluster") if remote else None,
            remote_directory="/work" if remote else None,
        ))
    left, right = records
    details = conflicting_files(left, right)
    assert bool(details) == submission_conflicts(left, right) == expected
    assert submission_conflicts(right, left) == expected
    if expected:
        assert {detail.namespace for detail in details} == {"target" if remote else "local"}
        assert all(detail.first_access == "write" or detail.second_access == "write" for detail in details)


@pytest.mark.parametrize("memory", [False, True])
def test_history_listing_filters_before_limit_and_preserves_order(tmp_path, memory):
    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    active = []
    finished = []
    for day, running in ((4, True), (1, True), (3, False), (2, False)):
        record = RunRecord.new(store=manager.store, directory=tmp_path)
        record = store.save(replace(
            record, id=dated_id(created_at=f"2026-01-{day:02d}T00:00:00+00:00"), created_at=f"2026-01-{day:02d}T00:00:00+00:00",
        ))
        if running:
            active.append(record)
        else:
            finished.append(save_snapshot(
                record, state=RunState.FINISHED, file_state=RunFileState.DONE, return_code=0,
            ))
    assert store.runs(active=True) == tuple(reversed(active))
    assert store.runs(active=False) == tuple(reversed(finished))
    assert store.runs(active=True, newest=True, limit=1) == (active[0],)
    assert store.runs(active=False, newest=True, limit=1) == (finished[0],)
    assert store.runs(newest=True) == (active[0], finished[0], finished[1], active[1])


@pytest.mark.parametrize("newest", [False, True])
@pytest.mark.parametrize("active", [None, True, False])
@pytest.mark.parametrize("memory", [False, True])
def test_limited_history_preserves_order_at_timestamp_ties(tmp_path, newest, active, memory):
    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    for day, running in ((3, True), (1, False), (2, True), (2, False),
                         (2, True), (2, False), (3, False), (1, True)):
        record = store.save(replace(RunRecord.new(store=manager.store, directory=tmp_path),
                                    id=dated_id(created_at=f"2026-01-{day:02d}T00:00:00+00:00"), created_at=f"2026-01-{day:02d}T00:00:00+00:00"))
        if not running:
            save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.DONE, return_code=0)

    ordered = store.runs(active=active, newest=newest)
    for limit in (0, 1, 2, 3, 5, 20):
        assert store.runs(active=active, newest=newest, limit=limit) == ordered[:limit]


@pytest.mark.parametrize("memory", [False, True])
def test_reservation_binds_local_record_only_on_success(tmp_path, memory):
    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    foreign = MemoryRunStore()
    manager = RunManager(store, conflict_stores=[foreign])
    files = FileManifest(outputs=OutputFiles(stdout=FileEntry(str(tmp_path / "out"))))
    proposed = RunRecord.new(directory=tmp_path, run_id=dated_id("same"), files=files)
    active = reserve_submitting(RunManager(foreign),
        RunRecord.new(directory=tmp_path, run_id=dated_id("same"), files=files),
    )
    with pytest.raises(DuplicateSubmissionError) as exc:
        reserve_submitting(manager, proposed)
    assert exc.value.record is proposed
    assert exc.value.conflicts == (active,)
    assert proposed.store is None
    assert store.runs() == ()
    foreign.forget(active, force=True)
    saved = reserve_submitting(manager, proposed)
    assert saved.store is store
    assert proposed.store is None
    assert saved.file_state == RunFileState.WAITING
    assert store.get(saved.id) == saved


@pytest.mark.parametrize("operation", ["attach", "forget", "mark_failed", "retry_postprocessing"])
@pytest.mark.parametrize("by_id", [False, True])
def test_history_ownership_requires_a_store(tmp_path, operation, by_id):
    manager = RunManager()
    record = RunRecord.new(directory=tmp_path)
    with pytest.raises(RuntimeError, match="No run store is configured"):
        args = (lambda outcome: outcome,) if operation == "retry_postprocessing" else ()
        getattr(manager, operation)(record.id if by_id else record, *args)


@pytest.mark.parametrize("memory", [False, True])
def test_refresh_rejects_unbound_snapshot_without_changing_history(tmp_path, memory):
    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = reserve_submitting(manager, RunRecord.new(directory=tmp_path))
    stale = RunRecord.from_dict(record.to_dict())
    running = record.update_native(ExecutionStatus(RunState.RUNNING), backend_id="native")
    with pytest.raises(ValueError, match="store-bound RunRecords"):
        manager.refresh((stale,))
    updated = record.update_native(ExecutionStatus(RunState.QUEUED))
    assert updated == running
    assert updated.store is store
    assert stale.store is None
    assert store.get(record.id) == running

    local = RunRecord.new(directory=tmp_path)
    local_running = local.update_native(ExecutionStatus(RunState.RUNNING), backend_id="local")
    assert local_running.store is None
    assert local_running.execution.backend_id == "local"
    assert local_running.state == RunState.RUNNING
    assert store.runs() == (running,)


@pytest.mark.parametrize("memory", [False, True])
def test_conflicts_exclude_only_the_candidate_store_identity(tmp_path, memory):
    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    foreign = MemoryRunStore()
    files = FileManifest(outputs=OutputFiles(stdout=FileEntry(str(tmp_path / "out"))))
    first = reserve_submitting(RunManager(store),
        RunRecord.new(directory=tmp_path, run_id=dated_id("same"), files=files),
    )
    second = reserve_submitting(RunManager(foreign),
        RunRecord.new(directory=tmp_path, run_id=dated_id("same"), files=files),
    )
    manager = RunManager(store, conflict_stores=[foreign])
    unbound = RunRecord.from_dict(first.to_dict())

    assert manager.conflicts(unbound) == (second,)
    assert manager.conflicts(second) == (first,)
    assert unbound.store is None
    without_default = RunManager(conflict_stores=[store, foreign])
    assert {record.key for record in without_default.conflicts(unbound)} == {first.key, second.key}


@pytest.mark.parametrize("memory", [False, True])
def test_preprocessing_recovery_observes_foreign_owner_without_claiming_busy_files(tmp_path, memory):
    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(MemoryRunStore())
    record = RunManager(store).reserve(RunRecord.new(directory=tmp_path))
    other = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, run_id=record.id))
    owner = store.observation_lock(record)
    assert owner.acquire(blocking=False)
    try:
        latest = record.update_files(file_state=RunFileState.PREPROCESSING, file_message="newer")
        assert manager.recover_preprocessing(record) == latest
        with pytest.raises(RuntimeError, match="A live client owns this run"):
            manager.mark_failed(record)
        assert not store.observation_lock(record).acquire(blocking=False)
    finally:
        owner.release()
    recovered = manager.recover_preprocessing(record)
    assert recovered.store is store
    assert recovered.file_state == RunFileState.FAILED
    assert manager.store.get(other.id) == other


@pytest.mark.parametrize("memory", [False, True])
def test_foreign_collection_uses_record_owner_durability(tmp_path, monkeypatch, memory):
    from kkrunner.files import availability

    disk, transient = RunStore(tmp_path / "runs"), MemoryRunStore()
    owner, other = (transient, disk) if memory else (disk, transient)
    manager = RunManager(other)
    output = tmp_path / "out"
    output.write_text("finished")
    record = owner.save(RunRecord.new(store=owner,
        directory=tmp_path, run_id=dated_id("same"),
        files=FileManifest(outputs=OutputFiles(stdout=FileEntry(str(output)))),
    ))
    record = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                           file_state=RunFileState.DISCOVERING)
    unrelated = other.save(RunRecord.new(store=manager.store, directory=tmp_path, run_id=dated_id("same")))
    snapshot = availability.snapshot_result_files
    calls = []

    def observe(files, *, sync=True, **kwargs):
        calls.append(sync)
        return snapshot(files, sync=sync, **kwargs)

    monkeypatch.setattr(availability, "snapshot_result_files", observe)
    completed = manager.collect_files(record)
    assert calls == [owner.durable]
    assert completed.file_state == RunFileState.DONE
    assert completed.store is owner
    assert owner.get(record.id) == completed
    assert other.get(unrelated.id) == unrelated



@pytest.mark.parametrize("memory", [False, True])
def test_foreign_candidate_store_is_checked_even_if_not_configured(tmp_path, memory):
    import asyncio

    owner = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    producer = RunManager(owner)
    files = FileManifest(outputs=OutputFiles(stdout=FileEntry(str(tmp_path / "out"))))
    active = reserve_submitting(producer, RunRecord.new(store=producer.store, directory=tmp_path, files=files))
    active = active.update_native(ExecutionStatus(RunState.RUNNING))
    candidate = owner.save(replace(
        RunRecord.new(store=producer.store, directory=tmp_path, files=files),
        state=RunState.FINISHED, return_code=0, file_state=RunFileState.FAILED,
    ))

    # The caller need not configure the record's owner as a conflict store.
    for manager in (RunManager(), RunManager(MemoryRunStore())):
        assert manager.conflicts(candidate) == (active,)
        with manager._try_file_ownership(candidate, required=True) as (current, owned):
            assert owned
            with pytest.raises(DuplicateSubmissionError) as exc:
                asyncio.run(manager._reactivate_file_reservation(current, RunFileState.COLLECTING))
        assert exc.value.conflicts == (active,)
        assert owner.runs(active=True) == (active,)
        assert owner.get(candidate.id) == candidate



def test_forget_uses_store_deletion_without_preliminary_resolution(store, tmp_path, monkeypatch):
    from kkrunner.runs import manager as manager_module

    manager = RunManager(store)
    record = store.save(RunRecord.new(store=manager.store, directory=tmp_path))
    owner = store.observation_lock(record)
    forget = store.forget

    def checked(*args, **kwargs):
        assert not owner.acquire(blocking=False)
        return forget(*args, **kwargs)

    monkeypatch.setattr(manager_module, "resolve_record",
                        lambda *a, **k: pytest.fail("Deletion resolves its own record"))
    monkeypatch.setattr(store, "forget", checked)
    assert manager.forget(record, force=True) == record
    assert owner.acquire(blocking=False)
    owner.release()
    assert store.runs() == ()



@pytest.mark.parametrize("memory", [False, True])
def test_nonblocking_file_observation_skips_busy_read_and_releases_on_lookup_error(tmp_path, monkeypatch, memory):
    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = reserve_submitting(manager, RunRecord.new(store=manager.store, directory=tmp_path))
    record = record.update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
    assert record.file_state == RunFileState.DISCOVERING
    lock = store.observation_lock(record)

    def unexpected(*args):
        pytest.fail("Busy finalization must not read history again")

    with monkeypatch.context() as patch:
        patch.setattr(store, "get", unexpected)
        with lock:
            assert manager._apply_file_observation(record) == record

    def missing(*args):
        assert not lock.acquire(blocking=False)
        raise FileNotFoundError(record.id)

    monkeypatch.setattr(store, "get", missing)
    with pytest.raises(FileNotFoundError):
        with manager._try_file_ownership(record):
            pytest.fail("Missing record reached caller")
    assert lock.acquire(blocking=False)
    lock.release()


def test_conflict_inspection_does_not_block_independent_reservation(tmp_path, monkeypatch):
    from threading import Event

    first = RunManager(RunStore(tmp_path / "first"))
    second = RunManager(MemoryRunStore())
    first_record = RunRecord.new(store=first.store, directory=tmp_path, files=FileManifest(
        outputs=OutputFiles(stdout=FileEntry(str(tmp_path / "first.out"))),
    ))
    second_record = RunRecord.new(store=second.store, directory=tmp_path, files=FileManifest(
        outputs=OutputFiles(stdout=FileEntry(str(tmp_path / "second.out"))),
    ))
    entered, release = Event(), Event()
    original = first.store.runs

    def slow_history(**kwargs):
        entered.set()
        assert release.wait(timeout=10)
        return original(**kwargs)

    monkeypatch.setattr(first.store, "runs", slow_history)
    with ThreadPoolExecutor(max_workers=2) as pool:
        inspection = pool.submit(first.conflicts, first_record)
        try:
            assert entered.wait(timeout=5)
            assert pool.submit(second.reserve, second_record).result(timeout=5).id == second_record.id
        finally:
            release.set()
        assert inspection.result(timeout=5) == ()
