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


@pytest.mark.parametrize("backend_id, backend_name, empty", [
    (None, "direct", False), ("backend-42", "psij", False), ("backend-42", "slurm", False), (None, "kkrunner", True),
])
def test_current_schema_round_trips_with_one_execution_identity(tmp_path, backend_id, backend_name, empty):
    from kkrunner.backends.config import BackendConfig
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget

    target = LocalTarget() if backend_name == "direct" else SshTarget("cluster",
        options=("-p", "2222"), compression="zstd", python_command=("python3.12",))
    backend = BackendConfig(backend_name, {"executor_name": "slurm", "url": "local://slurm"} if backend_name == "psij" else {})
    directory = WorkingDirectory(str(tmp_path), None if target.is_local else "/work")
    store = RunStore(tmp_path / "runs")
    created_at = "2026-10-17T12:34:56+00:00"
    metadata = {"test": {"task": "DOS"}, "items": [{"value": 42}, ("text", True, None, 1.5)]}
    record = RunRecord(
        id="20261017-record",
        state=RunState.RUNNING,
        file_state=RunFileState.WAITING,
        created_at=created_at,
        updated_at=created_at,
        execution=ExecutionMetadata(target, directory, backend_id, backend=backend),
        files=FileManifest(),
        metadata=metadata,
        processing_required=True,
    )
    metadata["items"][0]["value"] = 99
    metadata["test"]["task"] = "changed"
    path = tmp_path / "input.dat"
    path.write_text("input")
    stream = FileEntry(tmp_path / "combined.log", None if target.is_local else "/work/combined.log")
    cache = FileEntry(remote_path="/remote/cache")
    baselines = ((cache.remote_path, FileFingerprint(1, 2, 3, 4, 5, 6)),)
    diagnostic = FileEntry(tmp_path / "*.out", kind="pattern", availability_state="failed", availability_message="not created")
    outputs = OutputFiles(failed_declarations=(diagnostic,)) if empty else named_outputs(
        (FileEntry(tmp_path / "result"),), (cache,), stdout=stream, stderr=stream, cache_baselines=baselines)
    record = replace(record, files=FileManifest(input_declarations=None, input_members=(FileEntry(path, None if target.is_local else "/work/input.dat",
                                                    version=FileVersion.capture(path)),),
        outputs=outputs,
        mapping=None if target.is_local else FileMapping(tmp_path, "/work")))
    saved = store.save(record)
    data = saved.to_dict()
    assert data["schema_version"] == _RUN_RECORD_SCHEMA_VERSION
    assert data["execution"]["transport"] == target.to_dict()
    assert data["files"]["input_declarations"] is None
    loaded = RunStore(store.directory).get(record.id)
    assert loaded == record
    for value in (record.metadata, loaded.metadata):
        assert json.loads(json.dumps(value)) == {"test": {"task": "DOS"},
            "items": [{"value": 42}, ["text", True, None, 1.5]]}
        assert value["items"][1] == ("text", True, None, 1.5)
        with pytest.raises(TypeError, match="immutable"):
            value["items"][0]["value"] = 1
    assert isinstance(loaded.files.inputs[0].version.fingerprint, FileFingerprint)
    frozen = selected_outputs(outputs)
    for state in (outputs, frozen, frozen.publish_results(captured_at="captured")):
        files = replace(record.files, outputs=state)
        restored = RunRecord.from_dict(replace(record, files=files).to_dict()).files
        assert restored == files
        if empty:
            assert not restored.outputs.entries and restored.outputs.first_failed_file == diagnostic
        else:
            assert restored.outputs.stdout is restored.outputs.stderr
            if state.captured_at is None:
                assert isinstance(restored.outputs.cache_baselines[0][1], FileFingerprint)
            else:
                assert not restored.outputs.cache_baselines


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


@pytest.mark.parametrize("field, value, materialized, error", [
    ("local_path", "relative", False, "canonical absolute pathname"),
    ("local_path", "/local/../input", False, "canonical absolute pathname"),
    ("remote_path", "~/input", False, "canonical absolute pathname"),
    ("remote_path", "/remote/../input", False, "canonical absolute pathname"),
    ("input_path", "relative", False, "literal input declaration"),
    ("stdin_path", "/local/../input", False, "literal input declaration"),
    ("input_path", "relative", True, "canonical absolute pathname"),
    ("stdin_path", "/local/../input", True, "canonical absolute pathname"),
    ("optional", True, False, "required literal input declaration"),
    ("captured_at", "captured", False, "Final capture requires materialized outputs"),
    ("members", "pattern", True, "concrete"), ("caches", "pattern", True, "concrete"),
    ("input_members", "pattern", True, "require literal"),
    ("members", "duplicate", True, "Duplicate recorded result member"),
    ("caches", "duplicate", True, "Duplicate recorded result member"),
])
def test_file_decoder_rejects_inconsistent_membership(field, value, materialized, error):
    from dataclasses import asdict

    entry = asdict(FileEntry("/local/input", "/remote/input"))
    data = asdict(FileManifest())
    if field in ("local_path", "remote_path", "optional", "input_path", "stdin_path"):
        data.update(input_path="/local/input", stdin_path="/local/input",
                    input_declarations=None if materialized else [entry])
        if field in ("input_path", "stdin_path"):
            data[field] = value
        else:
            entry[field] = value
    elif field == "captured_at":
        data["outputs"][field] = value
    elif field == "input_members":
        data.update(input_declarations=None, input_members=[asdict(FileEntry("/local/*.cache", kind="pattern"))])
    else:
        outputs = data["outputs"]
        outputs["declarations"] = None
        if value == "duplicate":
            outputs["members"] = [entry]
            outputs[field] = [*outputs[field], entry]
        else:
            outputs[field] = [asdict(FileEntry("/local/*.cache", kind="pattern"))]
    with pytest.raises(ValueError, match=error):
        FileManifest.from_dict(data)


_MISSING = object()


@pytest.mark.parametrize("keys, value, error", [
    *[(("schema_version",), version, "unsupported schema version") for version in
      (*range(_RUN_RECORD_SCHEMA_VERSION), None, float(_RUN_RECORD_SCHEMA_VERSION), str(_RUN_RECORD_SCHEMA_VERSION), 99)],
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
    *[((field,), "invalid", None) for field in ("state", "file_state", "failure_phase", "file_failure_phase")],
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
