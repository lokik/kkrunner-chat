"""Backend kinds resolve to static operation classes, without a registry."""

import pytest

from kkrunner.backends import available_backend_names, backend_class
from kkrunner.targets.contracts import Operation


def test_backend_selection_matches_target_capabilities():

    from kkrunner.backends.config import BackendConfig

    assert available_backend_names() == {"direct", "kkrunner", "psij", "slurm"}
    for kind in available_backend_names():
        assert BackendConfig(kind).available
    assert not BackendConfig("nonexistent").available
    for kind in available_backend_names():
        cls = backend_class(kind)
        assert isinstance(vars(cls)["status"], staticmethod)
        operation = Operation.for_backend(cls, "status")
        assert operation.backend is cls
        assert operation.method == "status"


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


@pytest.mark.parametrize("kind, identity, direct", [
    ("direct", None, True),
    ("direct", "saved", False),
    ("kkrunner", None, False),
    ("kkrunner", "saved", False),
])
def test_execution_binding_selects_native_submission_or_saved_observation(kind, identity, direct):
    from kkrunner.backends.config import BackendConfig
    from kkrunner.client.backend_execution import bind_execution, DirectExecution, ManagedExecution
    from kkrunner.targets import LocalTarget

    backend = BackendConfig(kind)
    target = LocalTarget()
    binding = bind_execution(backend, target, attachment=identity is not None, submission_key="submission")
    assert type(binding) is (DirectExecution if direct else ManagedExecution)
    assert binding.backend is backend
    assert binding.target is target
    assert not hasattr(binding, "backend_id")
    assert binding._submission_key == (None if kind == "direct" and identity is not None else "submission")
