"""Backend execution handles contain identity, never file path metadata."""

from kkrunner.remote.handles import decode_handle, encode_handle
from kkrunner.backends.implementations.supervised import mailbox
from kkrunner.backends import SupervisedBackend


def test_scheduler_handle_contains_only_native_execution_identity():
    identity = {"kind": "psij", "executor_name": "slurm", "url": None, "native_id": "123"}
    handle = encode_handle(identity)
    assert decode_handle(handle) == identity
    assert all(key not in decode_handle(handle) for key in (
        "directory", "output_file", "error_file", "run_id",
    ))


def test_recovery_returns_identity_without_stream_locations(tmp_path, monkeypatch):
    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path))
    handle = encode_handle({
        "kind": "kkrunner",
        "identity": {"pid": 123, "start_time": 456, "time_basis": "linux-ticks", "boot_id": "12345678-1234-4234-8234-123456789abc"},
        "receipt_id": "a" * 32,
        "socket_path": str(tmp_path / "socket"),
    })
    key = "b" * 32
    mailbox.publish_submission(key, handle)
    assert SupervisedBackend.recover(key, {}) == {"remote_id": handle}
    assert "output_file" not in decode_handle(handle)
    assert "error_file" not in decode_handle(handle)
