"""Historical replay uses only committed named stream identities."""
from dataclasses import replace

import pytest

from tests._helpers import named_outputs, forbidden
from kkrunner import RunFileState, RunState
from kkrunner.targets import SshTarget
from kkrunner.backends.config import BackendConfig
from kkrunner.files import FileEntry, FileManifest, FileVersion
from kkrunner.runs import RunRecord


def test_historical_replay_only_uses_captured_named_streams(tmp_path, monkeypatch):
    from kkrunner.runs import observation
    from kkrunner.support import client_loop

    unexpected = forbidden("Captured replay must not enter the client loop")
    monkeypatch.setattr(client_loop, "run_on_client_loop_sync", unexpected)
    monkeypatch.setattr(SshTarget, "call", unexpected)
    monkeypatch.setattr(SshTarget, "call_stream", unexpected)

    out, err, other = (tmp_path / name for name in ("out", "err", "result"))
    out.write_bytes(b"stdout")
    err.write_bytes(b"stderr")
    other.write_bytes(b"not a stream")
    out_entry, err_entry, other_entry = (FileEntry(path, version=FileVersion.capture(path))
                                          for path in (out, err, other))
    other.write_bytes(b"overwritten non-stream result")
    original = RunRecord.new(directory=tmp_path, target=SshTarget("cluster"), remote_directory="/work/case",
        backend=BackendConfig("psij"), processing_required=True)
    record = replace(original, execution=original.execution.submitted("native"),
                     state=RunState.FINISHED, return_code=0, file_state=RunFileState.DONE)
    stdout, stderr = (b"stdout", "out"), (b"stderr", "err")

    def replay(output, error, expected, *, state=RunFileState.DONE, changed=False, receive=None):
        saved = replace(record, file_state=state, files=FileManifest(outputs=named_outputs(
            (other_entry,), stdout=output, stderr=error, captured_at="captured", concrete=True)))
        seen = []

        def observe(data, kind):
            seen.append((data, kind))
            if receive is not None:
                receive(data, kind)

        if changed:
            with pytest.raises(ValueError, match="Captured output has changed"):
                observation.follow_record(saved, observe, from_start=True)
        else:
            facts = observation.follow_record(saved, observe, from_start=True)
            assert (facts["state"], facts["file_state"]) == ("finished", state.value)
        assert seen == expected

    metadata = replace(err_entry, version=FileVersion.capture(err, digest=False))
    for output, error, expected, state in (
        (None, None, [], RunFileState.DONE),
        (out_entry, out_entry, [stdout], RunFileState.READY),
        (out_entry, replace(err_entry, version=None), [stdout], RunFileState.DONE),
        (None, err_entry, [stderr], RunFileState.DONE),
        (out_entry, metadata, [stdout, stderr], RunFileState.DONE),
    ):
        replay(output, error, expected, state=state)

    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"stderr")
    replacement.replace(err)
    replay(out_entry, err_entry, [stdout, stderr])
    err.write_bytes(b"overwritten stderr")
    replay(out_entry, metadata, [], changed=True)
    err.write_bytes(b"stderr")

    original_open = observation.open_regular_file

    def open_replaced(path, **kwargs):
        if path == str(err):
            replacement.write_bytes(b"newerr")
            replacement.replace(err)
        return original_open(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(observation, "open_regular_file", open_replaced)
        replay(out_entry, err_entry, [], changed=True)
    err.write_bytes(b"stderr")

    def replace_during_replay(data, kind):
        if kind == "out":
            with out.open("ab") as stream:
                stream.write(b"later output")
            replacement.write_bytes(b"other execution")
            replacement.replace(err)

    replay(out_entry, err_entry, [stdout, stderr], receive=replace_during_replay)
