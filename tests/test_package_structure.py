"""Runtime package and shared execution declaration contracts."""

import importlib
import pkgutil

import pytest

import kkrunner


def test_all_runtime_modules_import_without_optional_scheduler_dependency():
    for module in pkgutil.walk_packages(kkrunner.__path__, kkrunner.__name__ + "."):
        if not module.name.endswith("__main__"):
            importlib.import_module(module.name)


def test_execution_specs_can_share_a_file_plan():
    from kkrunner import ExecutionSpec, FileMapping, FileManifest

    plan = FileManifest.from_declarations(input_files="input.dat")
    first = ExecutionSpec(("serial",), files=plan)
    second = ExecutionSpec(("parallel",), files=plan, mpi=4)
    assert first.files is second.files is plan
    with pytest.raises(TypeError, match="files"):
        ExecutionSpec(("program",), files={})
    with pytest.raises(TypeError, match="mapping"):
        ExecutionSpec.from_declarations(("true",),mapping={"local_root": "/local"})
    assert FileMapping().local_root is None
