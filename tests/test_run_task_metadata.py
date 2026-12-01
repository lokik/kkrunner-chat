from kkrunner.runs.records import RunRecord
import json

import pytest

from kkrunner import RunStore
from kkrunner.runs.manager import RunManager


def test_record_persists_immutable_json_metadata(tmp_path):
    from dataclasses import replace
    from kkrunner import RunState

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
def test_metadata_rejects_non_json_values_and_keys(value, exception, message):
    from kkrunner.runs.metadata import freeze_metadata

    with pytest.raises(exception, match=message):
        freeze_metadata(value)
