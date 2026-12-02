"""MPI intent stays in ExecutionSpec; launchers resolve only on the target."""

from tests._helpers import execution_configuration, configured_run

import os
import sys
from dataclasses import asdict

import pytest

from kkrunner import ExecutionSpec
from kkrunner.execution import MpiSpec
from kkrunner.backends.support import process as mpi_runtime


def prepared_argv(monkeypatch, tmp_path, mpi, *available):
    """Use a real relative PATH on the execution host, not a second lookup mock."""
    for name in ("serial", "parallel", *available):
        path = tmp_path / name
        path.touch()
        path.chmod(0o755)
    monkeypatch.setenv("PATH", ".")
    argv, _, _ = mpi_runtime.prepare_mpi({"argv": ["serial"], "mpi_argv": ["parallel"],
                                        "directory": str(tmp_path),
                                        "mpi_uses_stdin": True, "mpi": asdict(mpi)})
    return tuple(argv)


@pytest.mark.parametrize(
    "slurm, available, expected, count",
    [
        (True, ("srun", "mpirun"), "srun", True),
        (True, ("mpirun", "mpiexec"), "mpirun", True),
        (False, ("srun", "mpiexec"), "mpiexec", True),
        (False, ("mpirun.opmpirun", "mpirun.mpich"), "mpirun.opmpirun", True),
        (True, ("srun",), "srun", 4), (False, ("mpirun",), "mpirun", 4),
    ],
)
def test_mpi_launcher_selection_and_probe_order(monkeypatch, tmp_path, slurm, available, expected, count):
    if slurm:
        monkeypatch.setenv("SLURM_NODELIST", "node[01-02]")
    else:
        monkeypatch.delenv("SLURM_NODELIST", raising=False)
    options = () if count is True else ("-n" if slurm else "-np", str(count))
    assert prepared_argv(monkeypatch, tmp_path, MpiSpec.from_value(count), *available) == (expected, *options, "parallel")


def test_mpi_spec_distinguishes_required_auto_and_explicit_launchers(tmp_path):
    required = MpiSpec.from_value(True)
    automatic = MpiSpec.from_value("auto")
    explicit = MpiSpec.from_value(("custom-mpi", "--bind"))
    assert required.required and required.autodetect
    assert automatic.autodetect and not automatic.required
    assert explicit.required and not explicit.autodetect
    assert explicit.launcher == ("custom-mpi", "--bind")
    assert MpiSpec.from_value(1).process_count == 1
    assert MpiSpec.from_value(True, process_count=4, warning=False) == MpiSpec.from_value(4, warning=False)
    with pytest.raises(ValueError, match="specified twice"):
        MpiSpec.from_value(4, process_count=2)
    with pytest.raises(ValueError, match="must be required"):
        MpiSpec(launcher=("custom-mpi",))
    with pytest.raises(ValueError, match="requires MPI"):
        MpiSpec(process_count=4)
    launcher = tmp_path / "custom-mpi"
    direct = MpiSpec(required=True, launcher=launcher)
    assert MpiSpec.from_value(launcher) == direct
    assert MpiSpec.from_value(str(launcher)) == direct
    args = (launcher, "--bind")
    assert MpiSpec.from_value(iter(args)) == MpiSpec(required=True, launcher=args)
    assert MpiSpec.from_value(args).launcher == (str(launcher), "--bind")
    with pytest.raises(ValueError, match="nonempty strings"):
        MpiSpec.from_value((launcher, ""))


@pytest.mark.parametrize("affinity", [None, {2, 7}, {3}])
def test_auto_mpi_launcher_selection_respects_cpu_affinity(monkeypatch, tmp_path, affinity):
    if affinity is None:
        monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    else:
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: affinity, raising=False)
    monkeypatch.delenv("SLURM_NODELIST", raising=False)

    assert prepared_argv(monkeypatch, tmp_path, MpiSpec.from_value("auto"), "mpirun") == (
        ("serial",) if affinity == {3} else ("mpirun", "parallel")
    )


@pytest.mark.parametrize("mode, named, warn", [
    ("disabled", False, False), ("explicit", False, False), ("explicit", True, False),
    ("serial_required", False, False), ("serial_auto", False, False), ("serial_explicit", False, False),
    ("required_missing", True, True), ("auto_missing", True, True), ("auto_missing", True, False),
])
def test_direct_mpi_selects_payload_and_stdin_without_touching_protected_input(
    tmp_path, monkeypatch, mode, named, warn,
):
    import io
    import warnings
    from kkrunner.backends import DirectBackend
    from kkrunner.backends.contracts import SubmissionNotStarted
    from kkrunner.execution import MpiNotFoundWarning

    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    monkeypatch.delenv("SLURM_NODELIST", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    command = (sys.executable, "-c", "import sys; print(sys.stdin.read())")
    launcher = (sys.executable, "-c", "import os,sys; os.execv(sys.argv[1], sys.argv[1:])")
    mpi = {"disabled": False, "explicit": launcher, "serial_required": True, "serial_auto": "auto",
           "serial_explicit": ("missing-launcher",), "required_missing": True, "auto_missing": "auto"}[mode]
    parallel = None if mode.startswith("serial_") else command if mode == "explicit" else ("missing-parallel",)
    source = tmp_path / "input.dat"
    if named:
        source.write_bytes(b"payload")
    spec = ExecutionSpec.from_declarations(
        command, mpi_argv=parallel, mpi=MpiSpec.from_value(mpi, warning=warn),
        mpi_uses_stdin=False, stdin=source if named else io.BytesIO(b"payload"),
        output_files=("*.dat",) if named else (), output_file="out", error_file="err", directory=tmp_path)
    run = configured_run(execution_configuration(DirectBackend), spec, detached=False)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", MpiNotFoundWarning)
        if mode == "required_missing":
            with pytest.raises(SubmissionNotStarted, match="no MPI launcher"):
                run.run()
            assert run.backend_id is None
            assert not (tmp_path / "out").exists()
        else:
            assert run.run().return_code == 0
            assert (tmp_path / "out").read_text() == ("\n" if mode == "explicit" else "payload\n")
    mpi_warnings = [item for item in captured if issubclass(item.category, MpiNotFoundWarning)]
    assert len(mpi_warnings) == int(mode == "auto_missing" and warn)
    if mpi_warnings:
        assert "without MPI" in str(mpi_warnings[0].message)
    assert spec.argv == command and spec.mpi_argv == parallel
    assert run.record.files.outputs.stdout.local_path == str(tmp_path / "out")
    assert run.record.files.outputs.stderr.local_path == str(tmp_path / "err")
    if named:
        assert source.read_bytes() == b"payload"
