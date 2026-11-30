"""MPI intent stays in ExecutionSpec; launchers resolve only on the target."""

from kkrunner import FilePlan
import json
import os
import shutil
import sys
from dataclasses import asdict, replace

import pytest

from kkrunner import ExecutionSpec
from kkrunner.execution import MpiSpec
from kkrunner.backends.support import process as mpi_runtime
from tests._helpers import local_execution_request


def prepared_argv(monkeypatch, mpi):
    """Exercise launcher selection with simulated host executables."""
    monkeypatch.setattr(mpi_runtime, "validate_executable", lambda *args, **kwargs: None)
    reply = mpi_runtime.prepare_mpi({"argv": ["serial"], "mpi_argv": ["parallel"], "mpi": asdict(mpi)})
    return tuple(reply["request"]["argv"])


@pytest.mark.parametrize(
    "slurm, available, expected, probed",
    [
        (True, "srun", ("srun",), ("srun",)),
        (True, "mpirun", ("mpirun",), ("srun", "mpirun")),
        (False, "mpiexec", ("mpiexec",), ("mpirun", "mpirun.opmpirun", "mpirun.mpich", "mpiexec")),
    ],
)
def test_mpi_launcher_selection_and_probe_order(monkeypatch, slurm, available, expected, probed):
    if slurm:
        monkeypatch.setenv("SLURM_NODELIST", "node[01-02]")
    else:
        monkeypatch.delenv("SLURM_NODELIST", raising=False)
    seen = []

    def which(name):
        seen.append(name)
        return f"/usr/bin/{name}" if name == available else None

    monkeypatch.setattr(shutil, "which", which)
    assert prepared_argv(monkeypatch, MpiSpec(required=True, autodetect=True)) == (*expected, "parallel")
    assert seen == list(probed)


def test_mpi_spec_distinguishes_required_auto_and_explicit_launchers():
    required = MpiSpec.from_value(True)
    automatic = MpiSpec.from_value("auto")
    explicit = MpiSpec.from_value(("custom-mpi", "--bind"))
    assert required.required and required.autodetect
    assert automatic.autodetect and not automatic.required
    assert explicit.required and not explicit.autodetect
    assert explicit.launcher == ("custom-mpi", "--bind")
    assert required.requested and automatic.requested and explicit.requested
    assert not MpiSpec.from_value(False).requested
    assert required.process_count is None
    assert MpiSpec.from_value(1).process_count == 1
    assert MpiSpec.from_value(True, process_count=4, warning=False) == MpiSpec.from_value(4, warning=False)
    with pytest.raises(ValueError, match="specified twice"):
        MpiSpec.from_value(4, process_count=2)
    with pytest.raises(ValueError, match="must be required"):
        MpiSpec(launcher=("custom-mpi",))
    with pytest.raises(ValueError, match="requires MPI"):
        MpiSpec(process_count=4)


def test_mpi_spec_json_roundtrip_and_immutable_execution_spec():
    mpi = MpiSpec.from_value(4)
    encoded = json.loads(json.dumps(asdict(mpi)))
    assert encoded == {
        "required": True, "autodetect": True, "launcher": [],
        "process_count": 4, "warning": True,
    }
    assert MpiSpec(**encoded) == mpi
    spec = ExecutionSpec(("serial",), mpi_argv=("parallel",), mpi=mpi)
    before = asdict(spec)
    request = local_execution_request(spec)
    assert request["mpi"] == encoded
    assert request["mpi_argv"] == ["parallel"]
    assert asdict(spec) == before

    explicit = replace(spec, mpi=MpiSpec.from_value(("mpirun", "--bind"), process_count=3, warning=False))
    request = local_execution_request(explicit)
    assert request["mpi"] == json.loads(json.dumps(asdict(explicit.mpi)))
    request["mpi"]["launcher"].append("extra")
    assert explicit.mpi.launcher == ("mpirun", "--bind")


def test_auto_disables_mpi_when_only_one_cpu_is_available(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {3})
    monkeypatch.setattr(shutil, "which", lambda _: pytest.fail("single CPU must not probe MPI"))
    assert prepared_argv(monkeypatch, MpiSpec.from_value("auto")) == ("serial",)


@pytest.mark.parametrize("affinity", [None, {2, 7}])
def test_auto_probes_host_when_multiple_cpus_are_available(monkeypatch, affinity):
    if affinity is None:
        monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    else:
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: affinity)
    monkeypatch.setattr(shutil, "which", lambda n: "/bin/mpirun" if n == "mpirun" else None)
    assert prepared_argv(monkeypatch, MpiSpec.from_value("auto")) == ("mpirun", "parallel")


def test_explicit_mpi_command_does_not_probe_host(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: pytest.fail("explicit launcher must not probe host"))
    mpi = MpiSpec.from_value(("custom-mpi", "--bind"))
    assert prepared_argv(monkeypatch, mpi) == ("custom-mpi", "--bind", "parallel")


@pytest.mark.parametrize("launcher,option", [("mpirun", "-np"), ("srun", "-n")])
def test_process_count_is_materialized_on_execution_host(monkeypatch, launcher, option):
    monkeypatch.setattr(shutil, "which", lambda n: "/bin/" + n if n == launcher else None)
    if launcher == "srun":
        monkeypatch.setenv("SLURM_NODELIST", "node1")
    else:
        monkeypatch.delenv("SLURM_NODELIST", raising=False)
    assert prepared_argv(monkeypatch, MpiSpec.from_value(4)) == (launcher, option, "4", "parallel")


def test_target_prepares_serial_or_parallel_command_without_changing_source(monkeypatch, tmp_path):
    monkeypatch.setenv("SLURM_NODELIST", "node1")
    monkeypatch.setenv("PATH", str(tmp_path))
    launcher = tmp_path / "srun"
    launcher.write_text("#!/bin/sh\nexit 0\n")
    launcher.chmod(0o755)
    parallel = tmp_path / "parallel-program"
    parallel.write_text("#!/bin/sh\nexit 0\n")
    parallel.chmod(0o755)
    spec = ExecutionSpec(
        ("serial-program",),
        mpi_argv=(str(parallel), "run.inp"),
        mpi=MpiSpec.from_value(16),
        file_plan=FilePlan(stdin="run.inp", directory=str(tmp_path)),
    )
    request = local_execution_request(spec)
    outcome = mpi_runtime.prepare_mpi(request)
    assert outcome["request"]["argv"] == ["srun", "-n", "16", str(parallel), "run.inp"]
    assert outcome["request"]["stdin"] == str(tmp_path / "run.inp")
    assert request["argv"] == ["serial-program"]
    assert spec.argv == ("serial-program",)


@pytest.mark.parametrize("mpi, parallel", [
    (True, None), ("auto", None), (("custom-mpi",), None), (False, ["parallel"]),
])
def test_serial_preparation_validates_only_serial_command(monkeypatch, mpi, parallel):
    checked = []
    monkeypatch.setattr(mpi_runtime, "validate_executable",
                        lambda executable, *, directory: checked.append((executable, directory)))
    monkeypatch.setattr(shutil, "which", lambda _: pytest.fail("serial launch must not probe MPI"))
    request = {
        "argv": ["serial"], "mpi_argv": parallel, "mpi": MpiSpec.from_value(mpi).to_dict(),
        "directory": "/work", "stdin": "input", "mpi_uses_stdin": False,
    }
    assert mpi_runtime.prepare_mpi(request) == {
        "request": request, "warning": None, "use_stdin": True,
    }
    assert checked == [("serial", "/work")]


def test_required_mpi_without_launcher_fails(monkeypatch, tmp_path):
    monkeypatch.delenv("SLURM_NODELIST", raising=False)
    monkeypatch.setattr(shutil, "which", lambda _: None)
    spec = ExecutionSpec(
        ("serial",),
        mpi_argv=("parallel",),
        mpi=MpiSpec.from_value(True),
        file_plan=FilePlan(directory=str(tmp_path)),
    )
    with pytest.raises(FileNotFoundError, match="no MPI launcher"):
        mpi_runtime.prepare_mpi(local_execution_request(spec))


@pytest.mark.parametrize("warn", [True, False])
def test_auto_mpi_fallback_retains_serial_command_and_warning_policy(monkeypatch, warn):
    monkeypatch.delenv("SLURM_NODELIST", raising=False)
    monkeypatch.setattr(shutil, "which", lambda _: None)
    spec = ExecutionSpec((sys.executable,), mpi_argv=("parallel",),
                         mpi=MpiSpec.from_value("auto", warning=warn))
    resolved = mpi_runtime.prepare_mpi(local_execution_request(spec))
    assert resolved["request"]["argv"] == [sys.executable]
    assert bool(resolved["warning"]) is warn
    if warn:
        assert "without MPI" in resolved["warning"]


def test_mpi_stdin_policy_is_explicit_and_serial_fallback_unchanged():
    spec = ExecutionSpec(
        ("serial",),
        mpi_argv=(sys.executable,),
        mpi=MpiSpec.from_value((sys.executable,)),
        file_plan=FilePlan(stdin="separate.inp"),
    )
    with_stdin = mpi_runtime.prepare_mpi(local_execution_request(spec))
    without_stdin = mpi_runtime.prepare_mpi(local_execution_request(replace(spec, mpi_uses_stdin=False)))
    assert with_stdin["request"]["stdin"] is not None
    assert without_stdin["request"]["stdin"] is None
    assert without_stdin["use_stdin"] is False


@pytest.mark.parametrize("parallel", [False, True])
def test_local_direct_mpi_stdin_selection_with_borrowed_stream(tmp_path, parallel):
    import io
    from kkrunner.backends import DirectBackend
    from kkrunner.client import ExecutionClient

    command = (sys.executable, "-c", "import sys; print(sys.stdin.read())")
    launcher = (sys.executable, "-c", "import os,sys; os.execv(sys.argv[1], sys.argv[1:])")
    spec = ExecutionSpec(
        command,
        mpi_argv=command,
        mpi=MpiSpec.from_value(launcher if parallel else False),
        mpi_uses_stdin=False,
        file_plan=FilePlan(stdin=io.BytesIO(b"payload"), output_file="out", directory=tmp_path),
    )
    result = ExecutionClient(DirectBackend).create_run(spec, detached=False).run()
    assert result.return_code == 0
    assert (tmp_path / "out").read_text() == ("\n" if parallel else "payload\n")


def test_explicit_mpi_launcher_uses_common_path_normalization(tmp_path):
    launcher = tmp_path / "custom-mpi"
    direct = MpiSpec(required=True, launcher=launcher)
    assert MpiSpec.from_value(launcher) == direct
    assert MpiSpec.from_value(str(launcher)) == direct
    args = (launcher, "--bind")
    assert MpiSpec.from_value(iter(args)) == MpiSpec(required=True, launcher=args)
    assert MpiSpec.from_value(args).launcher == (str(launcher), "--bind")
    with pytest.raises(ValueError, match="nonempty strings"):
        MpiSpec.from_value((launcher, ""))


def test_direct_mpi_fallback_warning_is_returned_to_client_once(monkeypatch, tmp_path):
    from kkrunner.backends import DirectBackend
    from kkrunner.client import ExecutionClient
    from kkrunner.execution import MpiNotFoundWarning

    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    monkeypatch.delenv("SLURM_NODELIST", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    command = (sys.executable, "-c", "print('serial')")
    spec = ExecutionSpec(
        command,
        mpi_argv=("missing-parallel",),
        mpi="auto",
        file_plan=FilePlan(directory=tmp_path, output_file="out"),
    )
    run = ExecutionClient(DirectBackend).create_run(spec, detached=False)
    with pytest.warns(MpiNotFoundWarning, match="without MPI") as captured:
        assert run.run().return_code == 0
    assert len(captured) == 1
    assert (tmp_path / "out").read_text() == "serial\n"
