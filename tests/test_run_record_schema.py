from tests._helpers import named_outputs
from kkrunner.files import OutputFiles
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
    from kkrunner.files import FileMapping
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
    cache = FileEntry(remote_path="/remote/cache")
    baselines = ((cache.remote_path, (1, 2, 3, 4, 5, 6)),)
    record = replace(record, files=FileManifest(
        inputs_materialized=True, inputs=(FileEntry(path, None if target.is_local else "/work/input.dat",
                                                    version=FileVersion.capture(path)),),
        outputs=OutputFiles(caches=(cache,), cache_baselines=baselines),
        mapping=None if target.is_local else FileMapping(tmp_path, "/work"),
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
    assert data["files"]["outputs"]["cache_baselines"] == baselines
    assert "remote_baseline" not in data["files"]["outputs"]["caches"][0]
    assert data["files"]["inputs_materialized"] is True
    assert data["files"]["inputs"][0]["local_path"] == str(path)
    assert "path" not in data["files"]["inputs"][0]["version"]
    assert data["files"]["inputs"][0]["version"]["digest"] == record.files.inputs[0].version.digest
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
    record = manager.store.save(RunRecord.new(store=manager.store, directory=tmp_path, metadata={"test": {"task": "DOS"}}, processing_required=True))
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


def test_failed_declarations_round_trip_as_diagnostics(tmp_path):
    declaration = FileEntry(tmp_path / "*.out", kind="pattern",
                            availability_state="failed", availability_message="not created")
    manifest = FileManifest(outputs=OutputFiles(failed_declarations=(declaration,)))
    from dataclasses import asdict
    restored = FileManifest.from_dict(json.loads(json.dumps(asdict(manifest))))
    assert restored == manifest
    assert restored.outputs.failed_declarations == (declaration,)
    assert restored.outputs.first_failed_file is restored.outputs.failed_declarations[0]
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

    files = FileManifest(outputs=OutputFiles(entries))
    frozen = files.with_outputs(files.outputs.freeze())
    assert frozen.outputs == OutputFiles(entries, materialized=True)
    assert frozen.outputs.captured_at is None
    data = asdict(frozen)
    assert data["outputs"]["materialized"] is True
    assert data["outputs"]["captured_at"] is None
    restored = FileManifest.from_dict(json.loads(json.dumps(data)))
    assert restored == frozen
    assert restored.with_outputs(restored.outputs.freeze()) is restored
    assert not files.outputs.materialized
    assert not FileManifest.from_dict(json.loads(json.dumps(asdict(files)))).outputs.materialized
    captured = replace(frozen, outputs=replace(frozen.outputs, captured_at="captured"))
    data = json.loads(json.dumps(asdict(captured)))
    assert "captured_at" not in data
    assert data["outputs"]["captured_at"] == "captured"
    assert FileManifest.from_dict(data) == captured



def test_unmaterialized_output_cannot_be_captured_on_decode():
    from dataclasses import asdict

    data = asdict(FileManifest())
    data["outputs"]["captured_at"] = "captured"
    with pytest.raises(ValueError, match="Final capture requires materialized outputs"):
        FileManifest.from_dict(data)


def test_materialized_output_rejects_unexpanded_cache_on_decode(tmp_path):
    from dataclasses import asdict

    files = FileManifest(outputs=OutputFiles(caches=(FileEntry(tmp_path / "*.cache", kind="pattern"),)))
    data = asdict(files)
    data["outputs"]["materialized"] = True
    with pytest.raises(ValueError, match="concrete result manifest"):
        FileManifest.from_dict(json.loads(json.dumps(data)))


def test_output_and_cache_membership_round_trip_together(tmp_path):
    from dataclasses import asdict

    output = FileEntry(tmp_path / "result")
    cache = FileEntry(tmp_path / "cache", "/remote/cache")
    baselines = ((cache.remote_path, (1, 2)),)
    stream = FileEntry(tmp_path / "combined.log", "/remote/combined.log")
    declared = FileManifest(outputs=named_outputs((output,), (cache,), stdout=stream, stderr=stream,
                                                     cache_baselines=baselines))
    data = asdict(declared)
    assert "stdout" not in data and "stderr" not in data
    assert "stdout" not in data["outputs"] and "stderr" not in data["outputs"]
    assert data["outputs"]["stdout_index"] == data["outputs"]["stderr_index"] == 0
    assert len(data["outputs"]["entries"]) == 2
    assert FileManifest.from_dict(json.loads(json.dumps(data))) == declared
    frozen = declared.with_outputs(declared.outputs.freeze())
    assert frozen.outputs == named_outputs((output,), (cache,), stdout=stream, stderr=stream, cache_baselines=baselines, materialized=True)
    assert frozen.outputs.cache_baselines == baselines
    with pytest.raises(TypeError):
        FileManifest(stdout=stream)
    assert "caches" not in asdict(frozen)
    assert FileManifest.from_dict(json.loads(json.dumps(asdict(frozen)))) == frozen


_MISSING = object()


@pytest.mark.parametrize("keys, value, error", [
    ((), [], "must be a JSON object"),
    ((), None, "must be a JSON object"),
    ((), 42, "must be a JSON object"),
    (("schema_version",), 99, "unsupported schema version"),
    (("processing_attempt",), "old-client-token", "processing_attempt"),
    (("files", "cache_versions"), [{"obsolete": "cache metadata"}], "cache_versions"),
    (("execution",), [], "JSON object"),
    (("execution", "transport"), [], "JSON object"),
    (("files",), [], "JSON object"),
    (("execution",), "not an execution", None),
    (("files",), None, None),
    (("created_at",), "yesterday", None),
    (("id",), "../another-record", None),
    (("return_code",), "0", None),
    (("message",), {}, None),
    (("execution", "backend"), _MISSING, "backend"),
    (("execution", "backend", "name"), _MISSING, "backend"),
    (("execution", "backend", "options"), _MISSING, "backend"),
])
def test_history_rejects_malformed_records_without_rewriting(tmp_path, keys, value, error):
    from kkrunner.backends import BackendConfig

    store = RunStore(tmp_path / "runs")
    config = {"backend": BackendConfig("slurm")} if value is _MISSING else {}
    record = store.save(RunRecord.new(directory=tmp_path, **config))
    path = store._path(record)
    data = json.loads(path.read_text())
    if keys:
        target = data
        for key in keys[:-1]:
            target = target[key]
        if value is _MISSING:
            del target[keys[-1]]
        else:
            target[keys[-1]] = value
    else:
        data = value
    path.write_text(json.dumps(data))
    original = path.read_bytes()
    with pytest.raises(CorruptRunRecord, match=error) as caught:
        store.get(record.id)
    assert caught.value.path == path
    if keys == ("schema_version",):
        with pytest.raises(CorruptRunRecord, match=error):
            store.runs()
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
