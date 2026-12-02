from tests._helpers import selected_outputs
from tests._helpers import named_outputs
from kkrunner.files import OutputFiles
from kkrunner.files.fingerprints import FileFingerprint
import json
from dataclasses import replace

import pytest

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


@pytest.mark.parametrize("backend_id, backend_name", [
    (None, "direct"), ("backend-42", "psij"), ("backend-42", "slurm"), (None, "kkrunner"),
])
def test_current_schema_round_trips_with_one_execution_identity(tmp_path, backend_id, backend_name):
    from kkrunner.backends.config import BackendConfig
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget

    target = LocalTarget() if backend_name == "direct" else SshTarget("cluster",
        options=("-p", "2222"), compression="zstd", python_command=("python3.12",))
    backend = BackendConfig(backend_name, {"executor_name": "slurm", "url": "local://slurm"} if backend_name == "psij" else {})
    directory = WorkingDirectory(str(tmp_path), None if target.is_local else "/work")
    store = RunStore(tmp_path / "runs")
    created_at = "2026-10-17T12:34:56+00:00"
    record = RunRecord(
        id="20261017-record",
        state=RunState.RUNNING,
        file_state=RunFileState.WAITING,
        created_at=created_at,
        updated_at=created_at,
        execution=ExecutionMetadata(target, directory, backend_id, backend=backend),
        files=FileManifest(),
        metadata={"test": {"task": "DOS"}},
        processing_required=True,
    )
    path = tmp_path / "input.dat"
    path.write_text("input")
    cache = FileEntry(remote_path="/remote/cache")
    baselines = ((cache.remote_path, FileFingerprint(1, 2, 3, 4, 5, 6)),)
    record = replace(record, files=FileManifest(input_declarations=None, input_members=(FileEntry(path, None if target.is_local else "/work/input.dat",
                                                    version=FileVersion.capture(path)),),
        outputs=OutputFiles(caches=(cache,), cache_baselines=baselines),
        mapping=None if target.is_local else FileMapping(tmp_path, "/work")))
    saved = store.save(record)
    data = saved.to_dict()
    assert data["execution"]["transport"] == record.execution.target.to_dict()
    assert data["files"]["outputs"]["cache_baselines"] == baselines
    assert data["files"]["outputs"]["caches"][0]["availability_state"] == "pending"
    assert data["files"]["input_declarations"] is None
    assert data["files"]["input_members"][0]["local_path"] == str(path)
    assert data["files"]["input_members"][0]["version"]["digest"] == record.files.inputs[0].version.digest
    assert RunRecord.from_dict(json.loads(json.dumps(data))) == record
    loaded = RunStore(store.directory).get(record.id)
    assert loaded == record
    assert data["schema_version"] == _RUN_RECORD_SCHEMA_VERSION
    assert loaded.to_dict()["schema_version"] == _RUN_RECORD_SCHEMA_VERSION
    assert loaded.file_state is RunFileState.WAITING
    assert loaded.execution.backend_id == backend_id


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
        RunRecord.from_dict(dict(old.to_dict(), created_at="2026-10-19T12:34:56+00:00"))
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


def test_direct_lookup_ignores_misplaced_history_but_listing_rejects_it(tmp_path):
    store = RunStore(tmp_path / "runs")
    created = "2026-10-18T12:34:56+00:00"
    record = store.save(RunRecord(
        id="20261018-run", state=RunState.FINISHED, file_state=RunFileState.DONE,
        created_at=created, updated_at=created, finished_at=created, return_code=0,
        execution=ExecutionMetadata(LocalTarget(), WorkingDirectory(str(tmp_path))),
        files=FileManifest(),
    ))
    directory = store.directory / "2026-10-19"
    directory.mkdir()
    path = directory / f"{record.id}.json"
    path.write_text(json.dumps(record.to_dict()))
    assert store.get(record.id) == record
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

    declared = FileManifest(outputs=OutputFiles(declarations=entries))
    frozen = declared.with_outputs(selected_outputs(declared.outputs))
    captured = replace(frozen, outputs=replace(frozen.outputs, captured_at="captured"))
    for files in (declared, frozen, captured):
        assert FileManifest.from_dict(json.loads(json.dumps(asdict(files)))) == files


def test_unmaterialized_output_cannot_be_captured_on_decode():
    from dataclasses import asdict

    data = asdict(FileManifest())
    data["outputs"]["captured_at"] = "captured"
    with pytest.raises(ValueError, match="Final capture requires materialized outputs"):
        FileManifest.from_dict(data)


@pytest.mark.parametrize("role", ["members", "caches"])
def test_materialized_output_rejects_unexpanded_member_on_decode(tmp_path, role):
    from dataclasses import asdict

    data = asdict(FileManifest())
    data["outputs"]["declarations"] = None
    data["outputs"][role] = [asdict(FileEntry(tmp_path / "*.cache", kind="pattern"))]
    with pytest.raises(ValueError, match="concrete"):
        FileManifest.from_dict(data)


def test_materialized_input_rejects_unexpanded_member_on_decode():
    from dataclasses import asdict

    data = asdict(FileManifest(input_declarations=None))
    data["input_members"] = [asdict(FileEntry("*.dat", kind="pattern"))]
    with pytest.raises(ValueError, match="require literal"):
        FileManifest.from_dict(data)


def test_output_and_cache_membership_round_trip_together(tmp_path):
    from dataclasses import asdict

    output = FileEntry(tmp_path / "result")
    cache = FileEntry(tmp_path / "cache", "/remote/cache")
    baselines = ((cache.remote_path, FileFingerprint(1, 2, 3, 4, 5, 6)),)
    stream = FileEntry(tmp_path / "combined.log", "/remote/combined.log")
    declared = FileManifest(outputs=named_outputs((output,), (cache,), stdout=stream, stderr=stream,
                                                     cache_baselines=baselines))
    data = asdict(declared)
    assert "stdout" not in data and "stderr" not in data
    assert "stdout" not in data["outputs"] and "stderr" not in data["outputs"]
    assert data["outputs"]["stdout_index"] == data["outputs"]["stderr_index"] == 0
    assert len(data["outputs"]["declarations"]) == 2
    decoded = FileManifest.from_dict(json.loads(json.dumps(data)))
    assert decoded == declared
    assert isinstance(decoded.outputs.cache_baselines[0][1], FileFingerprint)
    frozen = declared.with_outputs(selected_outputs(declared.outputs))
    assert frozen.outputs == named_outputs((output,), (cache,), stdout=stream, stderr=stream, cache_baselines=baselines, concrete=True)
    assert frozen.outputs.cache_baselines == baselines
    with pytest.raises(TypeError):
        FileManifest(stdout=stream)
    assert asdict(frozen)["outputs"]["caches"] == data["outputs"]["caches"]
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
    (("updated_at",), "yesterday", None),
    (("finished_at",), "yesterday", None),
    (("project_id",), {}, None),
    (("detached",), "false", None),
    (("processing_required",), 1, None),
    (("id",), "../another-record", None),
    (("return_code",), "0", None),
    (("message",), {}, None),
    (("execution", "backend_id"), "", "backend_id"),
    (("execution", "backend_id"), 42, "backend_id"),
    (("execution", "submission_key"), "", "submission_key"),
    (("files", "input_sync"), "unsupported", "input_sync"),
    (("files", "outputs", "stdout_index"), 1, "Named stream indices"),
    (("files", "outputs", "caches"), {}, "arrays"),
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
def test_history_decodes_typed_lifecycle_values(tmp_path, name, value):
    record = RunRecord.new(directory=tmp_path)
    data = json.loads(json.dumps(record.to_dict()))
    data[name] = value
    restored = RunRecord.from_dict(data)
    assert getattr(restored, name).value == value
    data[name] = "invalid"
    with pytest.raises(ValueError):
        RunRecord.from_dict(data)


def test_record_persists_immutable_json_metadata(tmp_path):
    from kkrunner.runs.manager import RunManager

    manager = RunManager(RunStore(tmp_path / "runs"))
    source = {
        "test": {"task": "SPLEED", "input_definition": "ARPES"},
        "items": [{"value": 42}, ("text", True, None, 1.5)],
    }
    record = RunRecord.new(store=manager.store, directory=tmp_path, metadata=source, processing_required=True)
    updated = replace(record, state=RunState.RUNNING)
    source["items"][0]["value"] = 99
    source["test"]["task"] = "changed"
    expected = {
        "test": {"task": "SPLEED", "input_definition": "ARPES"},
        "items": [{"value": 42}, ["text", True, None, 1.5]],
    }
    manager.store.save(record)
    with pytest.raises(ValueError, match="identity or metadata"):
        manager.store.update(record, lambda current: replace(current, metadata={"other": {}}))
    with pytest.raises(ValueError):
        manager.store.save(replace(record, metadata={"other": {}}))
    loaded = manager.store.get(record.id)
    assert loaded == record
    for metadata in (updated.metadata, loaded.metadata):
        assert metadata["items"][1] == ("text", True, None, 1.5)
        assert json.loads(json.dumps(metadata)) == expected
        with pytest.raises(TypeError, match="immutable"):
            metadata["items"][0]["value"] = 1
    with pytest.raises(ValueError, match="Out of range"):
        replace(updated, metadata={"task": float("nan")})
    with pytest.raises(TypeError):
        RunRecord.new(directory=tmp_path, metadata={"example": object()})


@pytest.mark.parametrize("value, exception, message", [
    ([], TypeError, "must be a mapping"),
    ({1: "not a string key"}, TypeError, "keys must be strings"),
    ({"nested": [{1: "not a string key"}]}, TypeError, "keys must be strings"),
    ({"nested": [object()]}, TypeError, "JSON serializable"),
    ({"nested": [float("nan")]}, ValueError, "Out of range"),
    ({"nested": [float("inf")]}, ValueError, "Out of range"),
])
def test_metadata_rejects_non_json_values_and_keys(tmp_path, value, exception, message):
    with pytest.raises(exception, match=message):
        RunRecord.new(directory=tmp_path, metadata=value)
