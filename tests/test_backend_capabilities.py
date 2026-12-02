"""Backend capabilities belong to immutable configurations, not transport endpoints."""

from tests._helpers import execution_configuration, cancel_execution


import pytest

from kkrunner.backends import (
    DirectBackend, PsijBackend, SupervisedBackend, SlurmBackend, available_backend_names, backend_class, configured_backend,
)
from kkrunner.backends.contracts import UnsupportedCapability
from kkrunner.targets import LocalTarget
from kkrunner.backends.config import BackendConfig


@pytest.mark.parametrize("kind", ["nonexistent", "process"])
def test_unknown_backend_name_is_rejected(kind):
    with pytest.raises(ValueError, match="Unsupported"):
        backend_class(kind)
    saved = BackendConfig(kind)
    assert not saved.available
    with pytest.raises(ValueError, match="Unsupported"):
        saved.implementation


def test_create_backend_from_name_class_or_config():
    implementations = (DirectBackend, SupervisedBackend, PsijBackend, SlurmBackend)
    assert available_backend_names() == {"direct", "kkrunner", "psij", "slurm"}
    for implementation in implementations:
        assert configured_backend(implementation.name).implementation is implementation
        assert configured_backend(implementation).implementation is implementation
        assert implementation.status([]) == []
        for invalid in ("one", [None], [""]):
            with pytest.raises(ValueError, match="list of nonempty native identities"):
                implementation.status(invalid)
    from kkrunner.backends.contracts import Backend
    with pytest.raises(ValueError, match="Unsupported"):
        configured_backend(Backend)
    with pytest.raises(ValueError, match="Unsupported"):
        configured_backend(BackendConfig("unavailable"))
    backend = BackendConfig("psij", {"executor_name": "pbs"})
    assert configured_backend(backend) == backend
    assert dict(backend.options) == {"executor_name": "pbs", "url": None}
    with pytest.raises(ValueError, match="existing backend configuration"):
        configured_backend(backend, options={"executor_name": "slurm"})


@pytest.mark.parametrize("kind, options, message", [
    *((kind, {"unexpected": True}, "Unknown .* backend options") for kind in ("direct", "psij", "kkrunner", "slurm")),
    ("psij", {"executor_name": []}, None), ("psij", {"url": {}}, None),
    ("slurm", {"cluster": 42}, None), ("psij", {"url": float("nan")}, None),
    ("psij", {"executor_name": ""}, "nonempty"), ("psij", {"url": ""}, "nonempty"),
])
def test_backend_configuration_rejects_invalid_options(kind, options, message):
    with pytest.raises(ValueError, match=message):
        BackendConfig(kind, options)


def test_unsupported_native_cancellation_is_reported(monkeypatch, tmp_path):
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory

    def cancel(identity):
        raise NotImplementedError("native cancellation unavailable")

    monkeypatch.setattr(DirectBackend, "cancel", staticmethod(cancel))
    execution = ExecutionMetadata(LocalTarget(), WorkingDirectory(tmp_path),
                                  backend=BackendConfig("direct"), backend_id="native-id")
    with pytest.raises(UnsupportedCapability, match="native cancellation unavailable"):
        cancel_execution(execution)
