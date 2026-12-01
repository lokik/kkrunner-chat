from kkrunner.runs.stores import try_file_ownership
from tests._helpers import named_outputs
from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
from tests._helpers import execution_configuration, configured_run

from kkrunner import FilePlan
from ._helpers import mapped_file_session, save_snapshot

from kkrunner.execution import ExecutionStatus
"""Reservations protect files and identities before any backend side effects."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from kkrunner.files.availability import capture_result_files
from kkrunner import RunFileState
from kkrunner.runs import DuplicateSubmissionError
from kkrunner import ExecutionSpec, RunManager, RunStore
from kkrunner.files import FileEntry, FileManifest, FileMapping, OutputFiles
from kkrunner.targets import SshTarget
from kkrunner.files import FileMapping
from kkrunner.runs.conflicts import submission_conflicts


def test_default_remote_root_resolves_before_reservation_without_staging(tmp_path, monkeypatch):
    calls = []

    def fake_run(self, command, **kwargs):
        calls.append(command)
        assert command == ("sh", "-c", 'printf "%s" "$HOME"')
        return SimpleNamespace(stdout=b"/home/tester\n")

    monkeypatch.setattr(SshTarget, "run", fake_run)
    client = execution_configuration(target=SshTarget("cluster"))
    manager = RunManager(RunStore(tmp_path / "runs"))
    spec = ExecutionSpec(
        ["unused"],
        file_plan=FilePlan(
        directory=tmp_path / "case",
        output_file=tmp_path / "case/stdout",
        mapping=FileMapping(local_root=tmp_path),
    ),
    )
    first = configured_run(client, spec, tracked=manager)
    assert first.record.execution.directory.remote is None
    assert first.record.files.outputs.stdout.remote_path is None
    assert calls == []
    staging_directory, with_session = mapped_file_session(client, spec.file_plan)
    directory, files = staging_directory, with_session.files
    resolved = replace(first.record, execution=replace(first.record.execution, directory=directory), files=files)
    reserve_submitting(manager, resolved)

    second = configured_run(client, spec, tracked=manager)
    with pytest.raises(DuplicateSubmissionError):
        second.run()
    assert resolved.execution.directory.remote == "/home/tester/case"
    assert resolved.files.outputs.stdout.remote_path == "/home/tester/case/stdout"
    assert len(calls) == 1  # HOME lookup is cached; no mkdir, upload or submit.
    assert not (tmp_path / "case/stdout").exists()


def test_explicit_shared_filesystem_connects_different_host_aliases(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    first = RunRecord.new(store=manager.store,
        directory=tmp_path / "one",
        remote_directory="/shared/work",
        target=SshTarget("host-a"),
        files=FileManifest(
            outputs=OutputFiles((FileEntry(str(tmp_path / "one/out"), "/shared/work/out"),), stdout_index=0),
            mapping=FileMapping(str(tmp_path / "one"), "/shared/work", filesystem_id="shared"),
        ),
    )
    second = RunRecord.new(store=manager.store,
        directory=tmp_path / "two",
        remote_directory="/shared/work",
        target=SshTarget("host-b"),
        files=FileManifest(
            outputs=OutputFiles((FileEntry(str(tmp_path / "two/out"), "/shared/work/out"),), stdout_index=0),
            mapping=FileMapping(str(tmp_path / "two"), "/shared/work", filesystem_id="shared"),
        ),
    )
    assert submission_conflicts(first, second)
    other = replace(
        second,
        files=replace(
            second.files,
            mapping=replace(second.files.mapping, filesystem_id="separate"),
        ),
    )
    assert not submission_conflicts(first, other)


def test_harmless_observation_does_not_steal_processing_claim(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "out"
    output.write_text("answer")
    from kkrunner import RunState

    record = manager.store.save(RunRecord.new(store=manager.store,
        directory=tmp_path, processing_required=True, files=FileManifest(outputs=OutputFiles((FileEntry(str(output)),), stdout_index=0))
    ))
    record = save_snapshot(
        record,
        state=RunState.FINISHED,
        file_state=RunFileState.POSTPROCESSING,
        return_code=0,
        files=capture_result_files(record.files),
    )

    def process(outcome):
        manager.store.get(record.id).update_native(ExecutionStatus(RunState.FINISHED, return_code=0))
        return 42

    assert manager.retry_postprocessing(record.id, process) == 42
    assert manager.store.get(record.id).state == RunState.FINISHED


@pytest.mark.parametrize("policy", ["always", "changed", "missing", "never"])
def test_distinct_local_inputs_mapped_to_same_target_conflict_if_uploaded(tmp_path, policy):
    from kkrunner.runs.conflicts import conflicting_files

    manager = RunManager(RunStore(tmp_path / "runs"))
    def record(name):
        root = tmp_path / name
        return RunRecord.new(store=manager.store,
            directory=root, remote_directory="/shared", target=SshTarget("cluster"),
            files=FileManifest(
                inputs=(FileEntry(str(root / "Fe.pot"), "/shared/Fe.pot"),),
                outputs=OutputFiles((FileEntry(str(root / f"{name}.out"), f"/shared/{name}.out"),), stdout_index=0),
                mapping=FileMapping(str(root), "/shared"), input_sync=policy,
            ),
        )
    first, second = record("one"), record("two")
    assert submission_conflicts(first, second) == (policy != "never")
    assert bool(conflicting_files(first, second)) == (policy != "never")


def test_local_alias_and_canonical_wildcard_conflict(tmp_path):
    actual = tmp_path / "actual"
    actual.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(actual, target_is_directory=True)
    manager = RunManager(RunStore(tmp_path / "runs"))
    def record(path, *, output):
        return RunRecord.new(store=manager.store, directory=tmp_path, files=FileManifest.from_plan(
            ExecutionSpec(
                argv=(),
                file_plan=FilePlan(directory=tmp_path, **({"output_files": (path,)} if output else {"input_files": (path,)})),
            ).file_plan))
    assert submission_conflicts(record(alias / "*.dat", output=True),
                                record(actual / "result.dat", output=False))


def test_reservation_rejects_record_created_before_atomic_activation(tmp_path, monkeypatch):
    from kkrunner import RunState

    store = RunStore(tmp_path / "runs")
    peer = RunStore(store.directory)
    manager = RunManager(store)
    record = RunRecord.new(store=manager.store, directory=tmp_path)
    save = store.save

    def create_before_save(candidate):
        # A separate history writer may publish the identity before save().
        peer.save(replace(record, state=RunState.FAILED, file_state=RunFileState.DONE))
        return save(candidate)

    monkeypatch.setattr(store, "save", create_before_save)
    with pytest.raises(ValueError, match="already exists"):
        manager.reserve(record)
    assert peer.get(record.id).state == RunState.FAILED


@pytest.mark.parametrize("memory", [False, True])
def test_retry_reserves_captured_results_before_invoking_processor(tmp_path, memory):
    from kkrunner import MemoryRunStore, RunFileState, RunState
    from kkrunner.runs import FailurePhase
    from kkrunner.files.availability import capture_result_files

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    path = tmp_path / "result"
    path.write_text("answer")
    files = FileManifest(outputs=named_outputs(stdout=FileEntry(path)))
    historical = store.save(replace(
        RunRecord.new(directory=tmp_path, files=capture_result_files(files), processing_required=True),
        state=RunState.FINISHED, return_code=0, file_state=RunFileState.FAILED,
        file_failure_phase=FailurePhase.POSTPROCESSING,
    ))
    active = reserve_submitting(manager, RunRecord.new(directory=tmp_path, files=files))
    def process(outcome):
        return path.read_text()

    with pytest.raises(DuplicateSubmissionError) as error:
        manager.retry_postprocessing(historical, lambda _: pytest.fail("Conflicting retry started"))
    assert error.value.conflicts == (active,)
    assert store.get(historical.id) == historical
    manager.forget(active, force=True)
    assert manager.retry_postprocessing(historical, process) == "answer"
    assert store.get(historical.id).file_state == RunFileState.POSTPROCESSED


def test_reservations_lock_the_instance_that_writes_history(tmp_path, monkeypatch):
    from kkrunner import RunState
    from contextlib import contextmanager

    primary = RunStore(tmp_path / "runs")
    owner = RunStore(primary.directory)
    manager = RunManager(primary)
    files = FileManifest(outputs=OutputFiles((FileEntry(tmp_path / "out"),), stdout_index=0))
    historical = owner.save(replace(
        RunRecord.new(store=owner, directory=tmp_path, files=files),
        state=RunState.FINISHED, return_code=0, file_state=RunFileState.FAILED,
    ))
    acquired = []

    def observe(store):
        lock = store.submission_lock

        @contextmanager
        def submission_lock():
            with lock():
                acquired.append(store)
                yield

        monkeypatch.setattr(store, "submission_lock", submission_lock)

    observe(primary)
    observe(owner)
    with try_file_ownership(historical, required=True) as (current, owned):
        assert owned
        published = manager._reactivate_file_reservation(current, RunFileState.COLLECTING)
    assert acquired == [owner]
    assert published.store is owner

    acquired.clear()
    fresh = RunRecord.new(store=owner, directory=tmp_path)
    reserved = reserve_submitting(manager, fresh)
    assert acquired == [primary]
    assert reserved.store is primary


def test_scoped_operation_can_start_during_unrelated_store_scan(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from kkrunner import MemoryRunStore
    from kkrunner.runs import DuplicateSubmissionError

    store = RunStore(tmp_path / "runs")
    tracked = RunManager(store)
    scoped = RunManager(MemoryRunStore())
    entry = FileEntry(tmp_path / "input")
    candidate = RunRecord.new(store=tracked.store, directory=tmp_path, files=FileManifest(inputs=(entry,)))
    scanning, resume = Event(), Event()
    runs = store.runs

    def slow_scan(*args, **kwargs):
        scanning.set()
        assert resume.wait(10)
        return runs(*args, **kwargs)

    monkeypatch.setattr(store, "runs", slow_scan)
    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(tracked.reserve, candidate)
        try:
            assert scanning.wait(5)
            # This operation has a distinct store and need not wait for disk
            # history in the tracked reservation's domain.
            with scoped.file_mutation((FileEntry(tmp_path / "unrelated"),)):
                pass
            # A conflicting scope started during the scan must still be seen
            # before the tracked reservation is published.
            with scoped.file_mutation((entry,)):
                resume.set()
                with pytest.raises(DuplicateSubmissionError):
                    future.result(timeout=5)
        finally:
            resume.set()

    assert store.runs(active=True) == ()


def test_remote_mutation_checks_owning_store_outside_manager_domain(tmp_path):
    from kkrunner import RunState

    manager = RunManager(RunStore(tmp_path / "primary"))
    owner = RunManager(RunStore(tmp_path / "owner"))
    mapping = FileMapping(tmp_path, "/work")
    entry = FileEntry(tmp_path / "out", "/work/out")
    files = FileManifest(outputs=OutputFiles((entry,)), mapping=mapping)

    def record():
        return RunRecord.new(store=owner.store, directory=tmp_path, remote_directory="/work",
                                target=SshTarget("cluster"), files=files)

    active = reserve_submitting(owner, record())
    historical = owner.store.save(replace(
        record(), state=RunState.FINISHED, return_code=0, file_state=RunFileState.FAILED,
    ))
    with pytest.raises(DuplicateSubmissionError) as error:
        with manager.file_mutation((FileEntry(remote_path="/work/out"),), remote_of=historical):
            pytest.fail("A remote mutation must consult the source record's store")
    assert error.value.conflicts == (active,)

    with manager.file_mutation((FileEntry(remote_path="/work/unrelated"),), remote_of=historical):
        assert not manager.conflicts(active)

@pytest.mark.parametrize("memory", [False, True])
def test_reservation_is_atomic_and_never_refreshes_history(tmp_path, monkeypatch, memory):
    from kkrunner import MemoryRunStore, RunState

    store = MemoryRunStore() if memory else RunStore(tmp_path / "runs")
    manager = RunManager(store)
    files = FileManifest.from_plan(FilePlan(directory=tmp_path, output_file="out"))
    other = manager.reserve(RunRecord.new(store=store, directory=tmp_path, files=files))
    record = RunRecord.new(store=store, directory=tmp_path, files=files)

    def unexpected(*args, **kwargs):
        pytest.fail("Reservation must not refresh another run")

    with monkeypatch.context() as patch:
        patch.setattr(manager, "refresh", unexpected)
        with patch.context() as interrupted:
            def stop_scan(*args, **kwargs):
                raise KeyboardInterrupt("reservation interrupted")

            interrupted.setattr(store, "runs", stop_scan)
            with pytest.raises(KeyboardInterrupt, match="reservation interrupted"):
                manager.reserve(record)
        with pytest.raises(DuplicateSubmissionError) as error:
            manager.reserve(record)
    assert error.value.conflicts == (other,)
    assert store.get(other.id) == other
    with pytest.raises(FileNotFoundError):
        store.get(record.id)

    manager.refresh((other,))
    reserved = manager.reserve(record)
    assert store.get(record.id) == reserved
    assert (reserved.state, reserved.file_state) == (RunState.NEW, RunFileState.PREPROCESSING)
    submitted = reserved.begin_submission()
    assert store.get(record.id) == submitted
    assert (submitted.state, submitted.file_state) == (RunState.SUBMITTING, RunFileState.WAITING)
