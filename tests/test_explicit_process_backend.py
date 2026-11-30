"""Direct/supervised process strategy is an explicit backend decision."""

from kkrunner import FilePlan
from tests._helpers import create_native_run_parts

import pytest

from kkrunner import ExecutionSpec, RunManager, RunStore
from kkrunner.client import ExecutionClient, LocalTarget
from kkrunner.backends import SupervisedBackend
from kkrunner.runs.run import Run
from kkrunner.backends.config import BackendConfig


def test_direct_mode_never_switches_implicitly(tmp_path):
    backend = ExecutionClient()
    spec = ExecutionSpec(("echo", "example"), file_plan=FilePlan(directory=str(tmp_path)))
    assert isinstance(create_native_run_parts(backend, spec)[0], Run)
    assert isinstance(create_native_run_parts(backend, spec, submission_key="run-id")[0], Run)
    manager = RunManager(RunStore(tmp_path / "runs"))
    assert backend.create_run(spec, tracked=manager).record is not None


def test_supervised_mode_is_explicit_and_persistable(tmp_path):
    backend = ExecutionClient(SupervisedBackend)
    spec = ExecutionSpec(("echo", "example"), file_plan=FilePlan(directory=str(tmp_path)))
    assert isinstance(create_native_run_parts(backend, spec)[0], Run)
    assert isinstance(create_native_run_parts(backend, spec, submission_key="run-id")[0], Run)
    assert backend.target == LocalTarget()
    assert backend.backend == BackendConfig("kkrunner")
    restored = ExecutionClient.from_config(backend.target.to_dict(), backend.backend)
    assert restored.backend.implementation is SupervisedBackend
    assert ExecutionClient.from_config(LocalTarget().to_dict(), BackendConfig()).backend == ExecutionClient().backend
    assert backend.backend != ExecutionClient().backend


def test_native_client_capabilities_match_backend(tmp_path):
    direct = ExecutionClient()
    supervised = ExecutionClient(SupervisedBackend)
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
