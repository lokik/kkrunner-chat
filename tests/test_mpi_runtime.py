"""MPI intent stays in ExecutionSpec; launchers resolve only on the target."""

from tests._helpers import execution_configuration, configured_run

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
    argv, _, _ = mpi_runtime.prepare_mpi({"argv": ["serial"], "mpi_argv": ["parallel"],
                                              "mpi_uses_stdin": True, "mpi": asdict(mpi)})
    return tuple(argv)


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
    for value in (None, False, True, 4, "auto", "mpiexec", ("mpiexec", "-n", "4")):
        assert ExecutionSpec("program", mpi=value).mpi == MpiSpec.from_value(value)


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


@pytest.mark.parametrize("affinity", [None, {2, 7}, {3}])
def test_auto_mpi_launcher_selection_respects_cpu_affinity(monkeypatch, affinity):
    if affinity is None:
        monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    else:
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: affinity, raising=False)
    monkeypatch.delenv("SLURM_NODELIST", raising=False)

    def which(name):
        assert affinity != {3}, "single CPU must not probe MPI"
        return "/bin/mpirun" if name == "mpirun" else None

    monkeypatch.setattr(shutil, "which", which)
    assert prepared_argv(monkeypatch, MpiSpec.from_value("auto")) == (
        ("serial",) if affinity == {3} else ("mpirun", "parallel")
    )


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
    spec = ExecutionSpec.from_declarations(
        ("serial-program",),
        mpi_argv=(str(parallel), "run.inp"),
        mpi=MpiSpec.from_value(16),stdin="run.inp", directory=str(tmp_path))
    request = local_execution_request(spec)
    argv, use_stdin, warning = mpi_runtime.prepare_mpi(request)
    assert argv == ["srun", "-n", "16", str(parallel), "run.inp"]
    assert use_stdin and warning is None
    assert request["stdin"] == str(tmp_path / "run.inp")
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
    argv, use_stdin, warning = mpi_runtime.prepare_mpi(request)
    assert argv is request["argv"]
    assert use_stdin and warning is None
    assert checked == [("serial", "/work")]


@pytest.mark.parametrize("mode, warn", [(True, True), ("auto", True), ("auto", False)])
def test_missing_mpi_launcher_respects_required_and_warning_policy(monkeypatch, tmp_path, mode, warn):
    monkeypatch.delenv("SLURM_NODELIST", raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    monkeypatch.setattr(shutil, "which", lambda _: None)
    spec = ExecutionSpec.from_declarations(
        (sys.executable,), mpi_argv=("parallel",),
        mpi=MpiSpec.from_value(mode, warning=warn),directory=tmp_path)
    request = local_execution_request(spec)
    if mode is True:
        with pytest.raises(FileNotFoundError, match="no MPI launcher"):
            mpi_runtime.prepare_mpi(request)
    else:
        argv, use_stdin, warning = mpi_runtime.prepare_mpi(request)
        assert argv is request["argv"] and use_stdin
        assert bool(warning) is warn
        if warn:
            assert "without MPI" in warning


def test_mpi_stdin_policy_is_explicit_and_serial_fallback_unchanged():
    spec = ExecutionSpec.from_declarations(
        ("serial",),
        mpi_argv=(sys.executable,),
        mpi=MpiSpec.from_value((sys.executable,)),stdin="separate.inp")
    with_stdin = mpi_runtime.prepare_mpi(local_execution_request(spec))
    without_stdin = mpi_runtime.prepare_mpi(local_execution_request(replace(spec, mpi_uses_stdin=False)))
    assert with_stdin[1] is True
    assert without_stdin[1] is False


@pytest.mark.parametrize("parallel", [False, True])
def test_local_direct_mpi_stdin_selection_with_borrowed_stream(tmp_path, parallel):
    import io
    from kkrunner.backends import DirectBackend

    command = (sys.executable, "-c", "import sys; print(sys.stdin.read())")
    launcher = (sys.executable, "-c", "import os,sys; os.execv(sys.argv[1], sys.argv[1:])")
    spec = ExecutionSpec.from_declarations(
        command,
        mpi_argv=command,
        mpi=MpiSpec.from_value(launcher if parallel else False),
        mpi_uses_stdin=False,stdin=io.BytesIO(b"payload"), output_file="out", directory=tmp_path)
    result = configured_run(execution_configuration(DirectBackend), spec, detached=False).run()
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

    from kkrunner.execution import MpiNotFoundWarning

    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    monkeypatch.delenv("SLURM_NODELIST", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    command = (sys.executable, "-c", "print('serial')")
    spec = ExecutionSpec.from_declarations(
        command,
        mpi_argv=("missing-parallel",),
        mpi="auto",directory=tmp_path, output_file="out")
    run = configured_run(execution_configuration(DirectBackend), spec, detached=False)
    with pytest.warns(MpiNotFoundWarning, match="without MPI") as captured:
        assert run.run().return_code == 0
    assert len(captured) == 1
    assert (tmp_path / "out").read_text() == "serial\n"


@pytest.mark.parametrize("mpi, parallel, use_stdin", [
    (False, None, True), (True, None, True), (False, ["parallel"], True),
    (True, ["parallel"], False), ("auto", ["parallel"], False),
])
def test_scheduler_payload_uses_shared_selection(mpi, parallel, use_stdin):
    from kkrunner.backends.support.scheduler import scheduler_payload

    request = {"argv": ["serial"], "mpi_argv": parallel,
               "mpi": MpiSpec.from_value(mpi).to_dict(),
               "mpi_uses_stdin": False, "stdin": "/work/input"}
    argv, stdin, active = scheduler_payload(request)
    assert argv is (request["argv"] if use_stdin else parallel)
    assert stdin == ("/work/input" if use_stdin else None)
    assert active is (None if use_stdin else request["mpi"])


def test_direct_ignored_stdin_remains_protected(tmp_path):
    from kkrunner.backends import DirectBackend

    source = tmp_path / "input.dat"
    source.write_text("original")
    command = (sys.executable, "-c", "import sys; assert sys.stdin.read() == ''")
    launcher = (sys.executable, "-c", "import os,sys; os.execv(sys.argv[1], sys.argv[1:])")
    spec = ExecutionSpec.from_declarations(
        command, directory=tmp_path, stdin=source, output_files=("*.dat",),
        mpi_argv=command, mpi=launcher, mpi_uses_stdin=False,
    )
    result = configured_run(execution_configuration(DirectBackend), spec, detached=False).run()
    assert result.return_code == 0
    assert source.read_text() == "original"
