"""Public names and dependency boundaries for the standalone package."""

import ast
import importlib
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest

import kkrunner


def test_all_runtime_modules_import_without_optional_scheduler_dependency():
    for module in pkgutil.walk_packages(kkrunner.__path__, kkrunner.__name__ + "."):
        if not module.name.endswith("__main__"):
            importlib.import_module(module.name)


def test_file_and_support_layers_do_not_depend_on_orchestration():
    root = Path(kkrunner.__file__).parent
    for package in ("files", "support"):
        for path in (root / package).glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith(
                        (
                            "kkrunner.runs",
                            "kkrunner.projects",
                            "kkrunner.remote",
                            "kkrunner.backends",
                        )
                    ), (path.name, node.module)


def test_root_exports_common_execution_entry_points():
    assert set(kkrunner.__all__) - {"__version__"} == {
        "ExecutionSpec",
        "ExecutionOutcome", "ExecutionStatus",
        "RunManager",
        "RunStore",
        "MemoryRunStore",
        "RunState", "RunFileState",
        "FileSpec",
        "ProcessingPending",
        "Run", "run", "FilePlan", "FileMapping", "MpiSpec",
        "Target", "LocalTarget", "SshTarget", "DirectBackend", "SupervisedBackend",
        "PsijBackend", "SlurmBackend", "ProjectRepository",
    }
    for name in (
        "ExecutionClient",
        "LocalExecutor",
        "PsijExecutor",
        "RemoteEndpointExecutor",
        "LocalRunner",
        "PsijRunner",
        "RemoteRunner",
        "PostprocessingRunner",
    ):
        assert not hasattr(kkrunner, name)


def test_contract_import_does_not_load_backend_implementations():
    code = """
import sys
from kkrunner.files import FileSpec
from kkrunner import ExecutionSpec, RunStore, backends
assert 'DirectBackend' in dir(backends)
assert all(name not in sys.modules for name in (
    'kkrunner.backends.implementations.psij', 'kkrunner.targets.implementations.ssh.target', 'kkrunner.projects', 'psij',
))
from kkrunner.backends import DirectBackend
assert backends.DirectBackend is DirectBackend
assert 'kkrunner.backends.implementations.psij' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=10)



def test_direct_process_import_does_not_load_supervisor():
    code = """
import sys
from kkrunner.runs.run import Run
assert 'kkrunner.backends.implementations.supervised' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=10)


def test_slurm_native_module_does_not_load_psij_executor():
    code = """
import sys
from kkrunner.backends.implementations.slurm.backend import SlurmBackend
assert callable(SlurmBackend.status)
assert "kkrunner.backends.implementations.psij" not in sys.modules
assert 'psij' not in sys.modules
assert 'kkrunner.backends.implementations.psij.executor' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=10)


def test_psij_follow_import_does_not_load_executor_implementation():
    # Importing backend operations does not load the optional PSI/J executor.
    code = """
import sys
from kkrunner.backends.implementations.psij import PsijBackend
assert callable(PsijBackend.follow)
assert 'kkrunner.backends.implementations.psij' in sys.modules
assert 'psij' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=10)


def test_facade_exports_resolve_without_optional_scheduler_dependency():
    code = """
import importlib
for module in ("kkrunner", "kkrunner.runs", "kkrunner.files", "kkrunner.backends",
               "kkrunner.projects", "kkrunner.remote"):
    package = importlib.import_module(module)
    for name in package.__all__:
        value = getattr(package, name)
        assert value is not None, (module, name)
        assert getattr(package, name) is value, (module, name)
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=10)
    with pytest.raises(AttributeError, match="has no attribute"):
        _ = kkrunner.backends.not_a_backend


def test_root_import_is_lazy():
    code = """\
import kkrunner
import sys
assert all(name not in sys.modules for name in (
    'kkrunner.runs', 'kkrunner.files', 'kkrunner.backends',
    'kkrunner.remote', 'kkrunner.projects', 'psutil',
))
assert 'ExecutionSpec' in dir(kkrunner)
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=10)


def test_transport_contracts_are_lazy_without_concrete_backends():
    script = """
import sys
from kkrunner.targets import Target
from kkrunner.targets.contracts import Operation
assert 'kkrunner.backends.implementations.direct' not in sys.modules
assert 'kkrunner.backends.implementations.psij' not in sys.modules
assert 'kkrunner.targets.implementations.ssh.target' not in sys.modules
assert Target is not None and Operation is not None
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=10)


def test_local_run_construction_does_not_load_ssh():
    script = """
import sys
from kkrunner import LocalTarget, Run
module = 'kkrunner.targets.implementations.ssh.target'
local = Run.create("program")
assert type(local.execution.target) is LocalTarget
assert Run.create("program", target=local.execution.target).execution.target is local.execution.target
assert module not in sys.modules

remote = Run.create("program", target="cluster")
assert module in sys.modules
from kkrunner import SshTarget
assert remote.execution.target == SshTarget("cluster")
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=10)


def test_execution_specs_can_share_a_file_plan():
    from kkrunner import ExecutionSpec, FilePlan, FileMapping

    plan = FilePlan(input_files="input.dat")
    first = ExecutionSpec(("serial",), file_plan=plan)
    second = ExecutionSpec(("parallel",), file_plan=plan, mpi=4)
    assert first.file_plan == second.file_plan == plan
    with pytest.raises(TypeError, match="file_plan"):
        ExecutionSpec(("program",), file_plan={})
    with pytest.raises(TypeError, match="mapping"):
        FilePlan(mapping={"local_root": "/local"})
    assert FileMapping().local_root is None
