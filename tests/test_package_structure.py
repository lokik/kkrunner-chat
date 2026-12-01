from kkrunner import FilePlan
from tests._helpers import create_native_run_parts
from kkrunner.backends.config import BackendConfig
"""Public names and dependency boundaries for the standalone package."""

import ast
import importlib
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest

import kkrunner
import kkrunner.projects
import kkrunner.remote


def test_public_managers_have_one_unambiguous_name():
    assert kkrunner.RunManager.__module__ == "kkrunner.runs.manager"
    from kkrunner.client.execution_client import ExecutionClient
    from kkrunner.targets.implementations.ssh.target import SshTarget
    from kkrunner.runs.run import Run

    assert ExecutionClient.__module__ == "kkrunner.client.execution_client"
    assert SshTarget.__module__ == "kkrunner.targets.implementations.ssh.target"
    assert Run.__module__ == "kkrunner.runs.run"
    assert not hasattr(kkrunner, "ExecutionManager")
    assert not hasattr(kkrunner, "RemoteExecutor")
    assert not hasattr(importlib.import_module("kkrunner.runs.manager"), "ExecutionManager")


def test_run_and_job_ownership_boundaries_are_explicit():
    from kkrunner.backends import DirectBackend, SupervisedBackend, PsijBackend, SlurmBackend
    from kkrunner.client import ExecutionClient, LocalTarget

    for backend in (DirectBackend, SupervisedBackend, PsijBackend, SlurmBackend):
        assert not hasattr(backend, "create_job")
        client = ExecutionClient(backend, target=LocalTarget())
        assert not hasattr(client, "create_run_parts")
    assert BackendConfig("direct").reattach_unavailable_reason("job", stream_paths=("out",)) is None
    assert BackendConfig("direct").reattach_unavailable_reason("job") is not None
    assert BackendConfig("kkrunner").reattach_unavailable_reason("job") is None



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
        "Run", "run", "ExecutionClient", "FilePlan", "FileMapping", "MpiSpec",
        "Target", "LocalTarget", "SshTarget", "DirectBackend", "SupervisedBackend",
        "PsijBackend", "SlurmBackend", "ProjectRepository",
    }
    for name in (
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



def test_process_strategies_have_distinct_implementations():
    from kkrunner.backends import DirectBackend, SupervisedBackend
    assert DirectBackend.__module__ == "kkrunner.backends.implementations.direct.backend"
    assert SupervisedBackend.__module__ == "kkrunner.backends.implementations.supervised.backend"


def test_local_process_backend_selects_one_execution_strategy(tmp_path):
    from kkrunner import ExecutionSpec
    from kkrunner.client import ExecutionClient
    from kkrunner.backends import SupervisedBackend
    from kkrunner.runs.run import Run

    client = ExecutionClient()
    spec = ExecutionSpec(argv=("dummy",), file_plan=FilePlan(directory=str(tmp_path), input_file=None))
    assert isinstance(create_native_run_parts(client, spec)[0], Run)
    assert isinstance(create_native_run_parts(client, spec, submission_key="run-1")[0], Run)
    assert isinstance(create_native_run_parts(ExecutionClient(SupervisedBackend), spec, submission_key="run-1")[0], Run)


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
    for package in (kkrunner.runs, kkrunner.files, kkrunner.backends, kkrunner.projects, kkrunner.remote):
        for name in package.__all__:
            assert getattr(package, name) is not None, (package.__name__, name)
    with pytest.raises(AttributeError, match="has no attribute"):
        _ = kkrunner.backends.not_a_backend


def test_generic_manager_has_no_application_methods():
    from kkrunner.runs.manager import RunManager

    assert not hasattr(RunManager, "load_result")
    assert not hasattr(RunManager, "attach_sprkkr")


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


@pytest.mark.parametrize(
    "module_name",
    ("kkrunner", "kkrunner.files", "kkrunner.runs", "kkrunner.remote", "kkrunner.backends"),
)
def test_lazy_facade_exports_are_cached(module_name):
    # Exercise all public names in a fresh process; other tests have already
    # imported implementation modules and would conceal broken lazy paths.
    code = """
import importlib
import sys
package = importlib.import_module(sys.argv[1])
resolved = {}
for name in package.__all__:
    value = getattr(package, name)
    assert package.__dict__[name] is value, name
    resolved[name] = value

def forbidden(name):
    raise AssertionError("cached attribute unexpectedly resolved again: " + name)

original = getattr(package, "__getattr__", None)
if original is not None:
    package.__getattr__ = forbidden
try:
    for name, value in resolved.items():
        assert getattr(package, name) is value, name
finally:
    if original is not None:
        package.__getattr__ = original
"""
    subprocess.run([sys.executable, "-c", code, module_name], check=True, timeout=10)


def test_all_backends_have_local_packages():
    from pathlib import Path
    import kkrunner.backends
    root = Path(kkrunner.backends.__file__).parent
    for name in ("direct", "supervised", "psij", "slurm"):
        assert (root / "implementations" / name / "backend.py").is_file()
    assert (root / "support").is_dir()


def test_concrete_implementations_are_separated_from_contracts():
    import kkrunner.backends
    import kkrunner.targets
    from kkrunner.backends import DirectBackend, SupervisedBackend, PsijBackend, SlurmBackend
    from kkrunner.targets import LocalTarget, SshTarget

    root = Path(kkrunner.__file__).parent
    backend_impls = root / "backends" / "implementations"
    transport_impls = root / "targets" / "implementations"
    assert {p.name for p in backend_impls.iterdir() if p.is_dir() and p.name != "__pycache__"} == {
        "direct", "supervised", "psij", "slurm"
    }
    assert (transport_impls / "local" / "target.py").is_file()
    assert (transport_impls / "local" / "call.py").is_file()
    assert (transport_impls / "ssh" / "target.py").is_file()
    assert (transport_impls / "ssh" / "call.py").is_file()
    assert not (transport_impls / "local.py").exists()
    assert not (transport_impls / "local_call.py").exists()
    assert (transport_impls / "unavailable.py").is_file()
    # Ignored __pycache__ artifacts can survive a package move in a local tree.
    # Assert the old Python sources are gone without requiring empty directories.
    assert not list((root / "client" / "targets").rglob("*.py"))
    assert all(cls.__module__.startswith("kkrunner.backends.implementations.")
               for cls in (DirectBackend, SupervisedBackend, PsijBackend, SlurmBackend))
    assert all(cls.__module__.startswith("kkrunner.targets.implementations.")
               for cls in (LocalTarget, SshTarget))
    assert all(not hasattr(cls, "SshHelper") for cls in (DirectBackend, SupervisedBackend, PsijBackend, SlurmBackend))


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


def test_transport_implementations_have_symmetric_package_exports():
    from kkrunner.targets import LocalTarget, SshTarget, target_from_dict
    from kkrunner.client import LocalTarget as ClientLocalTransport
    from kkrunner.targets.implementations.local import LocalTarget as LocalFromPackage
    from kkrunner.targets.implementations.ssh import SshTarget as SshFromPackage
    from kkrunner.targets.implementations.local.call import LocalCall
    from kkrunner.targets.implementations.ssh.call import SshCall

    assert LocalFromPackage is LocalTarget is ClientLocalTransport
    assert SshFromPackage is SshTarget
    assert LocalTarget.__module__ == "kkrunner.targets.implementations.local.target"
    assert SshTarget.__module__ == "kkrunner.targets.implementations.ssh.target"
    assert LocalCall.__module__ == "kkrunner.targets.implementations.local.call"
    assert SshCall.__module__ == "kkrunner.targets.implementations.ssh.call"
    assert isinstance(target_from_dict({"kind": "local"}), LocalTarget)
    assert isinstance(target_from_dict({"kind": "ssh", "host": "example"}), SshTarget)


def test_local_client_construction_does_not_load_ssh():
    script = """
import sys
from kkrunner import ExecutionClient, LocalTarget
module = 'kkrunner.targets.implementations.ssh.target'
client = ExecutionClient()
assert type(client.target) is LocalTarget
assert ExecutionClient(target=client.target).target is client.target
assert module not in sys.modules

remote = ExecutionClient(target="cluster")
assert module in sys.modules
from kkrunner import SshTarget
assert remote.target == SshTarget("cluster")
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=10)


def test_file_plan_is_the_only_file_declaration_layout():
    from dataclasses import fields
    from kkrunner import ExecutionSpec, FilePlan, FileMapping

    assert not issubclass(ExecutionSpec, FilePlan)
    assert {field.name for field in fields(ExecutionSpec)} == {
        "argv", "file_plan", "mpi_argv", "mpi", "mpi_uses_stdin",
    }
    plan = FilePlan(input_files="input.dat")
    first = ExecutionSpec(("serial",), file_plan=plan)
    second = ExecutionSpec(("parallel",), file_plan=plan, mpi=4)
    assert first.file_plan is second.file_plan is plan
    assert not hasattr(first, "input_files")
    with pytest.raises(TypeError, match="file_plan"):
        ExecutionSpec(("program",), file_plan={})
    assert not hasattr(kkrunner, "StagingSpec")
    with pytest.raises(TypeError, match="mapping"):
        FilePlan(mapping={"local_root": "/local"})
    assert FileMapping().local_root is None
