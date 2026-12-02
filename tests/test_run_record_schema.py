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
                                            float(_RUN_RECORD_SCHEMA_VERSION), str(_RUN_RECORD_SCHEMA_VERSION), 99])
def test_only_current_run_record_schema_is_supported(schema_version):
    with pytest.raises(ValueError, match="unsupported schema version"):
        RunRecord.from_dict({"schema_version": schema_version})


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
    fingerprint = loaded.files.inputs[0].version.fingerprint
    assert isinstance(fingerprint, FileFingerprint)
    assert fingerprint == record.files.inputs[0].version.fingerprint
    assert isinstance(loaded.files.outputs.cache_baselines[0][1], FileFingerprint)
    assert loaded.file_state is RunFileState.WAITING
    assert loaded.execution.backend_id == backend_id
    assert loaded.execution.backend.implementation is backend.implementation
    assert loaded.execution.target == target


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


@pytest.mark.parametrize("field, name", [
    ("local_path", "relative"), ("local_path", "/local/../input"),
    ("remote_path", "~/input"), ("remote_path", "/remote/../input"),
    ("input_path", "relative"), ("stdin_path", "/local/../input"), ("optional", True),
])
def test_file_decoder_rejects_invalid_names_and_roles(field, name):
    from dataclasses import asdict

    data = asdict(FileManifest(input_declarations=(FileEntry("/local/input", "/remote/input"),),
                               input_path="/local/input", stdin_path="/local/input"))
    if field in ("local_path", "remote_path", "optional"):
        data["input_declarations"][0][field] = name
    else:
        data[field] = name
        with pytest.raises(ValueError, match="literal input declaration"):
            FileManifest.from_dict(data)
        data["input_declarations"] = None
    error = "required literal input declaration" if field == "optional" else "canonical absolute pathname"
    with pytest.raises(ValueError, match=error):
        FileManifest.from_dict(data)


@pytest.mark.parametrize("role, error", [
    ("captured_at", "Final capture requires materialized outputs"),
    ("members", "concrete"), ("caches", "concrete"), ("input_members", "require literal"),
])
def test_decoder_rejects_inconsistent_membership(tmp_path, role, error):
    from dataclasses import asdict

    data = asdict(FileManifest())
    entry = asdict(FileEntry(tmp_path / "*.cache", kind="pattern"))
    if role == "captured_at":
        data["outputs"][role] = "captured"
    elif role == "input_members":
        data["input_declarations"] = None
        data[role] = [entry]
    else:
        data["outputs"]["declarations"] = None
        data["outputs"][role] = [entry]
    with pytest.raises(ValueError, match=error):
        FileManifest.from_dict(data)


@pytest.mark.parametrize("empty", [False, True])
def test_output_and_cache_membership_round_trip_together(tmp_path, empty):
    from dataclasses import asdict

    output = FileEntry(tmp_path / "result")
    cache = FileEntry(tmp_path / "cache", "/remote/cache")
    baselines = ((cache.remote_path, FileFingerprint(1, 2, 3, 4, 5, 6)),)
    stream = FileEntry(tmp_path / "combined.log", "/remote/combined.log")
    declared = FileManifest(outputs=OutputFiles(declarations=())) if empty else FileManifest(
        outputs=named_outputs((output,), (cache,), stdout=stream, stderr=stream, cache_baselines=baselines))
    if empty:
        frozen = declared.with_outputs(selected_outputs(declared.outputs))
        for files in (declared, frozen, replace(frozen, outputs=replace(frozen.outputs, captured_at="captured"))):
            assert FileManifest.from_dict(json.loads(json.dumps(asdict(files)))) == files
        return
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
    for files in (frozen, frozen.with_outputs(frozen.outputs.publish_results(captured_at="captured"))):
        assert FileManifest.from_dict(json.loads(json.dumps(asdict(files)))) == files


_MISSING = object()


@pytest.mark.parametrize("keys, value, error", [
    ((), [], "must be a JSON object"),
    ((), None, "must be a JSON object"),
    ((), 42, "must be a JSON object"),
    (("processing_attempt",), "old-client-token", "processing_attempt"),
    (("files", "cache_versions"), [{"obsolete": "cache metadata"}], "cache_versions"),
    (("execution",), [], "JSON object"),
    (("execution", "transport"), [], "JSON object"),
    (("files",), [], "JSON object"),
    (("execution",), "not an execution", None),
    (("files",), None, None),
    (("created_at",), "yesterday", None),
    (("created_at",), "2000-01-01T12:34:56+00:00", "date must match created_at"),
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
    (("execution", "directory", "local"), "relative", "canonical absolute"),
    (("execution", "directory", "local"), "/work/../case", "canonical absolute"),
    (("files", "input_sync"), "unsupported", "input_sync"),
    (("files", "outputs", "stdout_index"), 1, "Named stream indices"),
    (("files", "outputs", "caches"), {}, "arrays"),
    (("files", "outputs", "cache_baselines"), [["/work/cache", "invalid"]], "array"),
    (("execution", "backend"), _MISSING, "backend"),
    (("execution", "backend", "name"), _MISSING, "backend"),
    (("execution", "backend", "options"), _MISSING, "backend"),
])
def test_record_decoder_rejects_malformed_external_data(tmp_path, keys, value, error):
    from kkrunner.backends import BackendConfig

    config = {"backend": BackendConfig("slurm")} if value is _MISSING else {}
    data = json.loads(json.dumps(RunRecord.new(directory=tmp_path, **config).to_dict()))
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
    with pytest.raises((ValueError, TypeError, KeyError), match=error):
        RunRecord.from_dict(data)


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
    loaded = manager.store.get(record.id)
    assert loaded == record
    for metadata in (updated.metadata, loaded.metadata):
        assert metadata["items"][1] == ("text", True, None, 1.5)
        assert json.loads(json.dumps(metadata)) == expected
        with pytest.raises(TypeError, match="immutable"):
            metadata["items"][0]["value"] = 1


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
