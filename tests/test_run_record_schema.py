from tests._helpers import selected_outputs
from tests._helpers import named_outputs
from kkrunner.files import OutputFiles
from kkrunner.files.fingerprints import FileFingerprint
import json
from dataclasses import replace

import pytest

from kkrunner.runs import ExecutionMetadata, RunRecord, WorkingDirectory
from kkrunner.runs.records import _RUN_RECORD_SCHEMA_VERSION
from kkrunner.targets import LocalTarget
from kkrunner.files import FileEntry, FileManifest
from kkrunner.files.versions import FileVersion
from kkrunner import RunFileState, RunState, RunStore
from kkrunner.backends import DirectBackend, PsijBackend, SlurmBackend, SupervisedBackend, available_backend_names, configured_backend


@pytest.mark.parametrize("backend_id, implementation, empty", [
    (None, DirectBackend, False), ("backend-42", PsijBackend, False),
    ("backend-42", SlurmBackend, False), (None, SupervisedBackend, True),
])
def test_current_schema_round_trips_with_one_execution_identity(tmp_path, backend_id, implementation, empty):
    from kkrunner.backends.config import BackendConfig
    from kkrunner.files import FileMapping
    from kkrunner.targets import SshTarget

    backend_name = implementation.name
    target = LocalTarget() if implementation is DirectBackend else SshTarget("cluster",
        options=("-p", "2222"), compression="zstd", python_command=("python3.12",))
    options = {"executor_name": "slurm", "url": "local://slurm"} if implementation is PsijBackend else {}
    backend = configured_backend(implementation, options=options)
    assert backend.implementation is implementation
    assert configured_backend(backend_name, options=options) == configured_backend(backend) == backend
    assert implementation.status([]) == []
    for invalid in (("one", [None], [""]) if implementation is DirectBackend else ([None],)):
        with pytest.raises(ValueError, match="list of nonempty native identities"):
            implementation.status(invalid)
    if implementation is DirectBackend:
        from kkrunner.backends.contracts import Backend

        assert available_backend_names() == {"direct", "kkrunner", "psij", "slurm"}
        for unsupported in (Backend, BackendConfig("unavailable")):
            with pytest.raises(ValueError, match="Unsupported"):
                configured_backend(unsupported)
    elif implementation is PsijBackend:
        default_url = BackendConfig("psij", {"executor_name": "pbs"})
        assert configured_backend(default_url) == default_url
        assert dict(default_url.options) == {"executor_name": "pbs", "url": None}
        with pytest.raises(ValueError, match="existing backend configuration"):
            configured_backend(backend, options={"executor_name": "slurm"})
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
    cache = FileEntry(tmp_path / "cache", None if target.is_local else "/work/cache")
    cache_input = replace(cache, cache_only=True, optional=True, availability_state="available",
                          version=FileVersion(FileFingerprint(1, 2, 0o100644, 4, 5, 6)))
    diagnostic = FileEntry(tmp_path / "*.out", kind="pattern", availability_state="failed", availability_message="not created")
    outputs = OutputFiles(failed_declarations=(("output", diagnostic),)) if empty else named_outputs(
        (FileEntry(tmp_path / "result"),), (cache,), stdout=stream, stderr=stream)
    record = replace(record, files=FileManifest(input_declarations=None, input_members=(FileEntry(path, None if target.is_local else "/work/input.dat",
                                                    version=FileVersion.capture(path)), cache_input),
        outputs=outputs,
        mapping=None if target.is_local else FileMapping(tmp_path, "/work")))
    saved = store.save(record)
    data = saved.to_dict()
    assert data["schema_version"] == _RUN_RECORD_SCHEMA_VERSION
    assert data["execution"]["transport"] == target.to_dict()
    assert data["files"]["input_declarations"] is None
    loaded = RunStore(store.directory).get(record.id)
    assert loaded == record
    assert loaded.execution.backend.implementation is implementation
    for value in (record.metadata, loaded.metadata):
        assert json.loads(json.dumps(value)) == {"test": {"task": "DOS"},
            "items": [{"value": 42}, ["text", True, None, 1.5]]}
        assert value["items"][1] == ("text", True, None, 1.5)
        with pytest.raises(TypeError, match="immutable"):
            value["items"][0]["value"] = 1
    assert isinstance(loaded.files.inputs[0].version.fingerprint, FileFingerprint)
    frozen = selected_outputs(outputs)
    for state in (outputs, frozen, replace(frozen, captured_at="captured")):
        files = replace(record.files, outputs=state)
        restored = loaded.files if state is outputs else RunRecord.from_dict(replace(record, files=files).to_dict()).files
        assert restored == files
        assert restored.input_members[-1] == cache_input
        assert isinstance(restored.input_members[-1].version.fingerprint, FileFingerprint)
        assert cache_input not in restored.inputs
        if empty:
            assert not restored.outputs.entries and restored.outputs.first_failed_file == diagnostic
        else:
            assert restored.outputs.stdout is restored.outputs.stderr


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
    ("pathless", None, False, "location"),
    *(( "availability", kind, False, "Only concrete file entries") for kind in ("pattern", "tree")),
])
def test_file_decoder_rejects_inconsistent_membership(field, value, materialized, error):
    from dataclasses import asdict

    entry = asdict(FileEntry("/local/input", "/remote/input"))
    data = asdict(FileManifest())
    if field == "pathless":
        entry.update(local_path=None, remote_path=None)
        data["outputs"]["declarations"] = [entry]
    elif field == "availability":
        entry.update(kind=value, availability_state="available")
        data["outputs"]["declarations"] = [entry]
    elif field in ("local_path", "remote_path", "optional", "input_path", "stdin_path"):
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
    (("file_state",), "new", None),
    (("failure_phase",), "submission", None),
    (("file_failure_phase",), "preprocessing", None),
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
    *((("files", name), "unsupported", name) for name in ("input_sync", "output_sync")),
    (("files", "outputs", "stdout_index"), 1, "Named stream indices"),
    (("files", "outputs", "caches"), {}, "arrays"),
    (("execution", "backend"), _MISSING, "backend"),
    *((("execution", "backend"), {"name": kind, "options": options}, message) for kind, options, message in (
        *((kind, {"unexpected": True}, "Unknown .* backend options") for kind in ("direct", "psij", "kkrunner", "slurm")),
        ("psij", {"executor_name": []}, None), ("psij", {"url": {}}, None),
        ("slurm", {"cluster": 42}, None), ("psij", {"url": float("nan")}, None),
        ("psij", {"executor_name": ""}, "nonempty"), ("psij", {"url": ""}, "nonempty"),
    )),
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
    exception = ValueError if keys == ("execution", "backend") and value is not _MISSING else (ValueError, TypeError, KeyError)
    with pytest.raises(exception, match=error):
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
