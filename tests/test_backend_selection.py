"""Backend kinds resolve to static operation classes, without a registry."""

import pytest

from kkrunner.backends import available_backend_names, backend_class
from kkrunner.targets.contracts import Operation


def test_backend_selection_matches_target_capabilities():

    from kkrunner.backends.config import BackendConfig

    assert available_backend_names() == {"direct", "kkrunner", "psij", "slurm"}
    assert not BackendConfig("nonexistent").available
    for kind in available_backend_names():
        assert BackendConfig(kind).available
        cls = backend_class(kind)
        for method in ("status", "cancel"):
            operation = Operation.for_backend(cls, method)
            assert operation.backend is cls
            assert operation.method == method


@pytest.mark.parametrize("kind", ["nonexistent", "process"])
def test_unknown_backend_name_is_rejected(kind):
    from kkrunner.backends.config import BackendConfig

    with pytest.raises(ValueError, match="Unsupported"):
        backend_class(kind)
    saved = BackendConfig(kind)
    assert not saved.available
    with pytest.raises(ValueError, match="Unsupported"):
        saved.implementation
