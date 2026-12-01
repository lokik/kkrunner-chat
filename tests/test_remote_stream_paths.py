"""Backend execution handles contain identity, never file path metadata."""

from kkrunner.remote.handles import decode_handle, encode_handle


def test_scheduler_handle_contains_only_native_execution_identity():
    identity = {"kind": "psij", "executor_name": "slurm", "url": None, "native_id": "123"}
    handle = encode_handle(identity)
    assert decode_handle(handle) == identity
