import json

import pytest

from kkrunner import RunStore
from kkrunner.runs.manager import RunManager


def test_run_record_persists_task_and_schema(tmp_path):
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.new_record(
        directory=tmp_path, metadata={"test": {"task": "SPLEED", "input_definition": "ARPES"}}, processing_required=True
    )
    manager.store.save(record)
    loaded = manager.store.get(record.id)
    assert loaded.metadata["test"]["task"] == "SPLEED"
    assert loaded.metadata["test"]["input_definition"] == "ARPES"
    assert not hasattr(loaded, "requested_task")


def test_metadata_freezes_nested_containers_and_remains_json_encodable():
    from kkrunner.runs.metadata import freeze_metadata

    source = {"items": [{"value": 42}, ("text", True, None, 1.5)]}
    frozen = freeze_metadata(source)
    source["items"][0]["value"] = 99
    assert frozen["items"][0]["value"] == 42
    assert frozen["items"][1] == ("text", True, None, 1.5)
    with pytest.raises(TypeError, match="immutable"):
        frozen["items"][0]["value"] = 1
    assert json.loads(json.dumps(frozen)) == {
        "items": [{"value": 42}, ["text", True, None, 1.5]],
    }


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


def test_record_updates_reuse_validated_immutable_metadata(tmp_path):
    from dataclasses import replace
    from kkrunner import RunState

    manager = RunManager(RunStore(tmp_path / "runs"))
    source = {"task": {"arguments": [1, 2]}}
    record = manager.new_record(directory=tmp_path, metadata=source)
    updated = replace(record, state=RunState.RUNNING)
    assert updated.metadata is record.metadata
    source["task"]["arguments"].append(3)
    assert updated.metadata["task"]["arguments"] == (1, 2)
    with pytest.raises(TypeError, match="immutable"):
        updated.metadata["task"]["arguments"] = ()
    with pytest.raises(ValueError, match="Out of range"):
        replace(updated, metadata={"task": float("nan")})
