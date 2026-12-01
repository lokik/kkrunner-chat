from kkrunner.files import InputFiles, OutputFiles, OutputDeclarations
import json
from dataclasses import replace

import pytest

from ._helpers import save_snapshot

from kkrunner.runs import CorruptRunRecord, ExecutionMetadata, RunRecord, WorkingDirectory
from kkrunner.runs.records import _RUN_RECORD_SCHEMA_VERSION
from kkrunner.targets import LocalTarget
from kkrunner.files import FileEntry, FileManifest
from kkrunner.files.versions import FileVersion
from kkrunner import RunFileState, RunState, RunStore


@pytest.mark.parametrize("schema_version", [*range(_RUN_RECORD_SCHEMA_VERSION), None,
                                            float(_RUN_RECORD_SCHEMA_VERSION), str(_RUN_RECORD_SCHEMA_VERSION)])
def test_only_current_run_record_schema_is_supported(tmp_path, schema_version):
    store = RunStore(tmp_path / "runs")
    created_at = "2026-10-17T12:34:56+00:00"
    directory = store.directory / "2026-10-17"
    directory.mkdir(parents=True)
    path = directory / "20261017-foreign.json"
    path.write_text(
        json.dumps(
            {
                "id": "20261017-foreign",
                "state": "finished",
                "created_at": created_at,
                "updated_at": created_at,
                "task": "DOS",
                "directory": str(tmp_path),
                "schema_version": schema_version,
            }
        )
    )
    with pytest.raises(CorruptRunRecord, match="unsupported schema version"):
        store.get("20261017-foreign")


@pytest.mark.parametrize("backend_id", (None, "backend-42"))
@pytest.mark.parametrize("backend_name", ("direct", "psij", "slurm", "kkrunner"))
def test_current_schema_round_trips_with_one_execution_identity(tmp_path, backend_id, backend_name):
    from kkrunner.backends.config import BackendConfig
    from kkrunner.targets import SshTarget

    target = LocalTarget() if backend_name == "direct" else SshTarget("cluster")
    directory = WorkingDirectory(str(tmp_path), None if target.is_local else "/work")
    store = RunStore(tmp_path / "runs")
    created_at = "2026-10-17T12:34:56+00:00"
    record = RunRecord(
        id="20261017-record",
        state=RunState.RUNNING,
        file_state=RunFileState.WAITING,
        created_at=created_at,
        updated_at=created_at,
        execution=ExecutionMetadata(target, directory, backend_id, backend=BackendConfig(backend_name)),
        files=FileManifest(),
        metadata={"test": {"task": "DOS"}},
        processing_required=True,
    )
    path = tmp_path / "input.dat"
    path.write_text("input")
    cache = FileEntry(remote_path="/remote/cache", remote_baseline=(1, 2, 3, 4, 5, 6))
    record = replace(record, files=FileManifest(
        inputs=InputFiles((FileEntry(path, version=FileVersion.capture(path)),)),
        outputs=OutputDeclarations(caches=(cache,)),
    ))
    saved = store.save(record)
    data = saved.to_dict()
    assert "store" not in data
    assert "target" not in data["execution"]
    assert data["execution"]["transport"] == record.execution.target.to_dict()
    assert "input_versions" not in data["files"]
    assert "output_versions" not in data["files"]
    assert "cache_baselines" not in data["files"]
    assert "initial_caches" not in data["files"]
    assert "caches" not in data["files"]
    assert data["files"]["outputs"]["caches"][0]["remote_baseline"] == cache.remote_baseline
    assert set(data["files"]["inputs"]) == {"entries"}
    assert data["files"]["inputs"]["entries"][0]["version"]["path"] == str(path)
    assert data["files"]["inputs"]["entries"][0]["version"]["digest"] == record.files.inputs.versions[0].digest
    assert RunRecord.from_dict(json.loads(json.dumps(data))) == record
    with pytest.raises(TypeError, match="ExecutionMetadata"):
        replace(record, execution=data["execution"])
    with pytest.raises(TypeError, match="FileManifest"):
        replace(record, files=data["files"])
    loaded = store.get(record.id)
    assert loaded == record
    assert data["schema_version"] == _RUN_RECORD_SCHEMA_VERSION
    assert loaded.to_dict()["schema_version"] == _RUN_RECORD_SCHEMA_VERSION
    assert not hasattr(loaded, "schema_version")
    assert loaded.file_state is RunFileState.WAITING
    assert loaded.execution.backend_id == backend_id
    for obsolete in (
        "backend_state",
        "requested_task",
        "reference",
        "submission",
        "endpoint",
        "directory",
        "result_files",
        "processing_attempt",
    ):
        assert not hasattr(loaded, obsolete)


def test_persisted_execution_identity_cannot_be_replaced(tmp_path):
    from dataclasses import replace

    from kkrunner.runs.manager import RunManager

    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(manager.new_record(directory=tmp_path, metadata={"test": {"task": "DOS"}}, processing_required=True))
    first = save_snapshot(record, state=RunState.RUNNING, execution=record.execution.submitted("job-42"))
    assert manager.store.get(record.id).execution.backend_id == "job-42"
    with pytest.raises(ValueError, match="Backend identity"):
        manager.store.update(first, lambda latest: replace(latest, execution=replace(first.execution, backend_id="job-43")))
    assert manager.store.get(record.id).execution.backend_id == "job-42"


def test_run_store_rejects_reused_id_and_mismatched_creation_date(tmp_path):
    store = RunStore(tmp_path / "runs")
    created = "2026-10-17T12:34:56+00:00"
    old = RunRecord(
        id="20261017-same-id",
        state=RunState.RUNNING,
        file_state=RunFileState.WAITING,
        created_at=created,
        updated_at=created,
        execution=ExecutionMetadata(LocalTarget(), WorkingDirectory(str(tmp_path))),
        files=FileManifest(),
        metadata={"test": {"task": "DOS"}},
        processing_required=True,
    )
    with pytest.raises(ValueError, match="date must match created_at"):
        replace(old, created_at="2026-10-19T12:34:56+00:00")
    newest = replace(
        old,
        created_at="2026-10-17T13:34:56+00:00",
        updated_at="2026-10-17T13:34:56+00:00",
        metadata={"test": {"task": "BSF"}},
    )
    store.save(old)
    with pytest.raises(ValueError, match="already exists"):
        store.save(newest)
    (store.directory / "unrelated-file.txt").write_text("not a shard")
    backup = store.directory / "backup"
    backup.mkdir()
    (backup / "20261017-same-id.json").write_text(json.dumps(newest.to_dict()))
    (backup / "not-a-record.json").write_text("{}")
    assert store.get("20261017-same-id") == old
    assert store.runs() == (old,)


def test_run_store_lookup_preserves_missing_directory_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing-run"):
        RunStore(tmp_path / "absent").get("20261017-missing-run")


def test_obsolete_processing_token_is_rejected_without_modifying_history(tmp_path):
    from kkrunner.runs.manager import RunManager

    store = RunStore(tmp_path / "runs")
    record = RunManager(store).new_record(directory=tmp_path)
    record = store.save(record)
    path = store._path(record)
    data = json.loads(path.read_text())
    assert "processing_attempt" not in data
    data["processing_attempt"] = "old-client-token"
    path.write_text(json.dumps(data))
    original = path.read_bytes()
    with pytest.raises(CorruptRunRecord, match="processing_attempt"):
        store.get(record.id)
    assert path.read_bytes() == original


@pytest.mark.parametrize("run_id", ["", "..", "a/b", "a\\b", "legacy-id", "20260230-invalid", "20260101-"])
def test_history_mutations_reject_invalid_run_ids(tmp_path, run_id):
    store = RunStore(tmp_path / "runs")
    with pytest.raises(ValueError, match="filename component"):
        store.get(run_id)
    assert not store.directory.exists()
    with pytest.raises(ValueError, match="filename component"):
        store.observation_lock(run_id)
    with pytest.raises(ValueError, match="filename component"):
        store.reassign_project(run_id, "project", expected_project_id=None)
    with pytest.raises(ValueError, match="filename component"):
        store.get(run_id)
    with pytest.raises(ValueError, match="filename component"):
        store.forget(run_id)
    assert store.runs() == ()


def test_history_mutations_require_existing_record(tmp_path):
    store = RunStore(tmp_path / "runs")
    with pytest.raises(FileNotFoundError):
        store.reassign_project("20261017-missing", "project", expected_project_id=None)
    with pytest.raises(FileNotFoundError):
        store.forget("20261017-missing")
    assert store.runs() == ()


def test_dated_history_lookup_and_order(tmp_path):
    store = RunStore(tmp_path / "runs")
    records = []
    for day in (19, 17, 18):
        created = f"2026-10-{day}T12:34:56+00:00"
        records.append(store.save(RunRecord(
            id=f"202610{day}-run", state=RunState.FINISHED, file_state=RunFileState.DONE,
            created_at=created, updated_at=created, finished_at=created, return_code=0,
            execution=ExecutionMetadata(LocalTarget(), WorkingDirectory(str(tmp_path))),
            files=FileManifest(),
        )))
    newest, oldest, middle = records
    assert store.runs(active=False) == (oldest, middle, newest)
    assert store.runs(active=False, newest=True, limit=2) == (newest, middle)
    assert store.get(middle.id) == middle

    path = store.directory / "2026-10-19" / f"{middle.id}.json"
    path.write_text(json.dumps(middle.to_dict()))
    # Direct lookup addresses the only legal bucket. A full history listing
    # still detects a misplaced record rather than treating it as another ID.
    assert store.get(middle.id) == middle
    with pytest.raises(CorruptRunRecord, match="identity does not match") as error:
        store.runs()
    assert error.value.path == path


def test_obsolete_cache_versions_are_rejected_without_modifying_history(tmp_path):
    from kkrunner import RunManager

    store = RunStore(tmp_path / "runs")
    record = store.save(RunManager(store).new_record(directory=tmp_path))
    path = store._path(record)
    data = json.loads(path.read_text())
    data["files"]["cache_versions"] = [{"obsolete": "cache metadata"}]
    path.write_text(json.dumps(data))
    original = path.read_bytes()
    with pytest.raises(CorruptRunRecord, match="cache_versions"):
        store.get(record.id)
    assert path.read_bytes() == original


@pytest.mark.parametrize("operation", ["update", "reassign"])
def test_noop_mutation_finishes_interrupted_history_move(tmp_path, operation):
    store = RunStore(tmp_path / "runs")
    record = store.save(RunRecord.new(directory=tmp_path))
    record = save_snapshot(record, state=RunState.FINISHED, return_code=0,
                           file_state=RunFileState.DONE)
    destination = store._path(record)
    active = store.directory / "active" / destination.name
    original = destination.read_bytes()
    before = destination.stat()
    destination.rename(active)

    def mutate():
        if operation == "update":
            return store.update(record, lambda current: current)
        return store.reassign_project(record.id, record.project_id,
                                      expected_project_id=record.project_id)

    # Recover the interrupted rename, then repeat the same no-op mutation.
    for _ in range(2):
        assert mutate() == record
        assert not active.exists()
        assert destination.read_bytes() == original
        assert store.get(record.id) == record
        assert destination.stat().st_ino == before.st_ino
        assert destination.stat().st_mtime_ns == before.st_mtime_ns


def test_failed_declarations_round_trip_as_diagnostics(tmp_path):
    declaration = FileEntry(tmp_path / "*.out", kind="pattern",
                            availability_state="failed", availability_message="not created")
    manifest = FileManifest(failed_declarations=(declaration,))
    from dataclasses import asdict
    restored = FileManifest.from_dict(json.loads(json.dumps(asdict(manifest))))
    assert restored == manifest
    assert restored.failed_declarations == (declaration,)
    assert restored.first_failed_file is restored.failed_declarations[0]
    assert not tuple(restored.namespace_entries())



def test_new_record_date_and_explicit_id_validation(tmp_path, monkeypatch):
    from kkrunner.runs import records

    monkeypatch.setattr(records, "_now", lambda: "2028-02-29T23:59:59+00:00")
    first = RunRecord.new(directory=tmp_path)
    second = RunRecord.new(directory=tmp_path)
    assert first.id.startswith("20280229-")
    assert len(first.id) == len("20280229-") + 32
    assert first.id != second.id
    assert RunRecord.new(directory=tmp_path, run_id="20280229-custom").id == "20280229-custom"
    for invalid in ("20280228-wrong-day", "20280230-invalid", "legacy", ""):
        with pytest.raises(ValueError):
            RunRecord.new(directory=tmp_path, run_id=invalid)


@pytest.mark.parametrize("entries", [(), (FileEntry("result.dat"),)])
def test_output_membership_round_trips_independently_of_publication(entries):
    from dataclasses import asdict

    files = FileManifest(outputs=OutputDeclarations(entries))
    frozen = files.freeze_outputs()
    assert frozen.outputs == OutputFiles(entries)
    assert frozen.captured_at is None
    data = asdict(frozen)
    assert set(data["outputs"]) == {"entries", "caches", "stdout", "stderr", "captured_at"}
    assert data["outputs"]["captured_at"] is None
    restored = FileManifest.from_dict(json.loads(json.dumps(data)))
    assert restored == frozen
    assert restored.freeze_outputs() is restored
    assert type(files.outputs) is OutputDeclarations
    captured = replace(frozen, outputs=replace(frozen.outputs, captured_at="captured"))
    data = json.loads(json.dumps(asdict(captured)))
    assert "captured_at" not in data
    assert data["outputs"]["captured_at"] == "captured"
    assert FileManifest.from_dict(data) == captured



def test_materialized_output_rejects_unexpanded_cache_on_decode(tmp_path):
    from dataclasses import asdict

    files = FileManifest(outputs=OutputDeclarations(caches=(FileEntry(tmp_path / "*.cache", kind="pattern"),)))
    data = asdict(files)
    data["outputs"]["captured_at"] = None
    with pytest.raises(ValueError, match="concrete result manifest"):
        FileManifest.from_dict(json.loads(json.dumps(data)))


def test_output_and_cache_membership_round_trip_together(tmp_path):
    from dataclasses import asdict

    output = FileEntry(tmp_path / "result")
    cache = FileEntry(tmp_path / "cache", "/remote/cache", remote_baseline=(1, 2))
    stream = FileEntry(tmp_path / "combined.log", "/remote/combined.log")
    declared = FileManifest(outputs=OutputDeclarations((output,), (cache,), stdout=stream, stderr=stream))
    data = asdict(declared)
    assert "stdout" not in data and "stderr" not in data
    assert FileManifest.from_dict(json.loads(json.dumps(data))) == declared
    frozen = declared.freeze_outputs()
    assert frozen.outputs == OutputFiles((output,), (cache,), stdout=stream, stderr=stream)
    assert frozen.stdout is frozen.outputs.stdout
    assert frozen.stderr is frozen.outputs.stderr
    assert frozen.output_files == (stream.local_path, output.local_path)
    assert frozen.outputs.caches[0].remote_baseline == (1, 2)
    with pytest.raises(TypeError):
        FileManifest(stdout=stream)
    assert frozen.caches is frozen.outputs.caches
    assert "caches" not in asdict(frozen)
    assert FileManifest.from_dict(json.loads(json.dumps(asdict(frozen)))) == frozen


@pytest.mark.parametrize("field,value", [
    ("execution", []), ("transport", []), ("files", []),
])
def test_history_rejects_non_object_nested_data(tmp_path, field, value):
    store = RunStore(tmp_path / "runs")
    record = store.save(RunRecord.new(directory=tmp_path))
    path = store._path(record)
    data = json.loads(path.read_text())
    target = data["execution"] if field == "transport" else data
    target[field] = value
    path.write_text(json.dumps(data))
    original = path.read_bytes()
    with pytest.raises(CorruptRunRecord, match="JSON object"):
        store.get(record.id)
    assert path.read_bytes() == original


@pytest.mark.parametrize("missing", ["backend", "name", "options"])
def test_history_never_defaults_missing_backend_configuration(tmp_path, missing):
    from kkrunner.backends import BackendConfig

    store = RunStore(tmp_path / "runs")
    record = store.save(RunRecord.new(directory=tmp_path, backend=BackendConfig("slurm")))
    path = store._path(record)
    data = json.loads(path.read_text())
    execution = data["execution"]
    if missing == "backend":
        del execution["backend"]
    else:
        del execution["backend"][missing]
    path.write_text(json.dumps(data))
    original = path.read_bytes()
    with pytest.raises(CorruptRunRecord, match="backend"):
        store.get(record.id)
    assert path.read_bytes() == original


@pytest.mark.parametrize("name,value", [
    ("state", "running"), ("file_state", "waiting"),
    ("failure_phase", "execution"), ("file_failure_phase", "download"),
])
def test_record_runtime_requires_typed_lifecycle_values(tmp_path, name, value):
    record = RunRecord.new(directory=tmp_path)
    with pytest.raises(TypeError, match="typed"):
        replace(record, **{name: value})
    data = json.loads(json.dumps(record.to_dict()))
    data[name] = value
    restored = RunRecord.from_dict(data)
    assert getattr(restored, name).value == value
    data[name] = "invalid"
    with pytest.raises(ValueError):
        RunRecord.from_dict(data)
