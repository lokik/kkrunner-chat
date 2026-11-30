"""Backend kinds resolve to static operation classes, without a registry."""

import pytest

from kkrunner.backends import available_backend_names, backend_class
from kkrunner.targets.contracts import Operation


def test_backend_selection_matches_target_capabilities():

    from kkrunner.backends.config import BackendConfig
    from kkrunner.backends.contracts import BackendCapability

    assert available_backend_names() == {"direct", "kkrunner", "psij", "slurm"}
    for kind in available_backend_names():
        assert BackendConfig(kind).available
    assert not BackendConfig("nonexistent").available
    for kind in available_backend_names():
        cls = backend_class(kind)
        assert {BackendCapability.STATUS, BackendCapability.CANCEL,
                BackendCapability.REATTACH} <= cls.supports
        for method in ("status", "cancel"):
            assert isinstance(vars(cls)[method], staticmethod)
            operation = Operation.for_backend(cls, method)
            assert operation.backend is cls
            assert operation.method == method


def test_backend_selection_rejects_unknown_kind_or_invalid_operation():
    with pytest.raises(ValueError, match="Unsupported"):
        backend_class("nonexistent")
    with pytest.raises(ValueError, match="static backend operation"):
        Operation.for_backend(backend_class("kkrunner"), "not-a-function!")


def test_removed_process_backend_name_is_rejected():
    from kkrunner.backends.config import BackendConfig

    with pytest.raises(ValueError, match="Unsupported"):
        backend_class("process")
    saved = BackendConfig("process")
    assert not saved.available
    with pytest.raises(ValueError, match="Unsupported"):
        saved.implementation


def test_direct_backend_is_portable_without_agent():
    from kkrunner.targets.implementations.ssh.helpers import ssh_function
    direct = backend_class("direct")
    assert ssh_function(Operation.for_backend(direct, "status")) is direct.status


@pytest.mark.parametrize("kind, direct", [
    ("direct", True),
    ("kkrunner", False),
    ("psij", False),
    ("slurm", False),
])
def test_execution_binding_depends_only_on_backend(kind, direct):
    from kkrunner.backends.config import BackendConfig
    from kkrunner.client.backend_execution import ExecutionBinding
    from kkrunner.targets import LocalTarget

    backend = BackendConfig(kind)
    target = LocalTarget()
    binding = ExecutionBinding(backend, target)
    assert type(binding) is ExecutionBinding
    assert hasattr(backend.implementation, "stream") is direct
    assert hasattr(backend.implementation, "submit") is not direct
    assert not hasattr(backend.implementation, "execution_mode")
    assert binding.backend is backend
    assert binding.target is target
    assert not hasattr(binding, "backend_id")
    assert not hasattr(binding, "_submission_key")
