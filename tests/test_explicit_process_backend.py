"""Direct/supervised process strategy is an explicit backend decision."""

from tests._helpers import restored_configuration, execution_configuration, configured_run

from kkrunner import FilePlan
from tests._helpers import create_native_run_parts

import pytest

from kkrunner import ExecutionSpec, RunManager, RunStore
from kkrunner.targets import LocalTarget
from kkrunner.backends import SupervisedBackend
from kkrunner.runs.run import Run
from kkrunner.backends.config import BackendConfig


def test_direct_mode_never_switches_implicitly(tmp_path):
    backend = execution_configuration()
    spec = ExecutionSpec(("echo", "example"), file_plan=FilePlan(directory=str(tmp_path)))
    assert isinstance(create_native_run_parts(backend, spec)[0], Run)
    assert isinstance(create_native_run_parts(backend, spec, submission_key="run-id")[0], Run)
    manager = RunManager(RunStore(tmp_path / "runs"))
    assert configured_run(backend, spec, tracked=manager).record is not None


def test_supervised_mode_is_explicit_and_persistable(tmp_path):
    backend = execution_configuration(SupervisedBackend)
    spec = ExecutionSpec(("echo", "example"), file_plan=FilePlan(directory=str(tmp_path)))
    assert isinstance(create_native_run_parts(backend, spec)[0], Run)
    assert isinstance(create_native_run_parts(backend, spec, submission_key="run-id")[0], Run)
    assert backend.target == LocalTarget()
    assert backend.backend == BackendConfig("kkrunner")
    restored = restored_configuration(backend.target.to_dict(), backend.backend)
    assert restored.backend.implementation is SupervisedBackend
    assert restored_configuration(LocalTarget().to_dict(), BackendConfig()).backend == execution_configuration().backend
    assert backend.backend != execution_configuration().backend


def test_native_client_capabilities_match_backend(tmp_path):
    direct = execution_configuration()
    supervised = execution_configuration(SupervisedBackend)
    assert callable(direct.backend.implementation.stream)
    assert callable(supervised.backend.implementation.submit)
    assert not hasattr(supervised.backend.implementation, "stream")


def test_backend_status_uses_shared_state_enum_without_client_phases():
    from kkrunner.execution import ExecutionStatus
    from kkrunner.runs.base import RunState
    from kkrunner.execution import RunState as SharedState
    assert RunState is SharedState
    assert ExecutionStatus("running").state is RunState.RUNNING
    with pytest.raises(ValueError, match="not a valid RunState"):
        ExecutionStatus("collecting")
