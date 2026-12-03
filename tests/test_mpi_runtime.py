"""MPI intent stays in ExecutionSpec; launchers resolve only on the target."""

from tests._helpers import execution_configuration, configured_run

import os
import sys
from dataclasses import asdict

import pytest

from kkrunner import ExecutionSpec
from kkrunner.execution import MpiSpec
from kkrunner.backends.support import process as mpi_runtime


@pytest.mark.parametrize("slurm, available, expected, count, affinity", [
    (True, ("srun", "mpirun"), "srun", True, None),
    (True, ("mpirun", "mpiexec"), "mpirun", True, None),
    (False, ("srun", "mpiexec"), "mpiexec", True, None),
    (False, ("mpirun.opmpirun", "mpirun.mpich"), "mpirun.opmpirun", True, None),
    (True, ("srun",), "srun", 4, None), (False, ("mpirun",), "mpirun", 4, None),
    *((False, ("mpirun",), "serial" if affinity == {3} else "mpirun", "auto", affinity)
      for affinity in (None, {2, 7}, {3})),
])
def test_mpi_launcher_selection_and_probe_order(monkeypatch, tmp_path, slurm, available, expected, count, affinity):
    if slurm:
        monkeypatch.setenv("SLURM_NODELIST", "node[01-02]")
    else:
        monkeypatch.delenv("SLURM_NODELIST", raising=False)
    if count == "auto":
        if affinity is None:
            monkeypatch.delattr(os, "sched_getaffinity", raising=False)
        else:
            monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: affinity, raising=False)
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    for name in ("serial", "parallel", *available):
        path = second / name
        path.touch()
        path.chmod(0o755)
    blocked = first / "serial"
    blocked.touch()
    blocked.chmod(0o644)
    monkeypatch.setenv("PATH", os.pathsep.join(("first", "second", "first")))
    options = () if count in (True, "auto") else ("-n" if slurm else "-np", str(count))
    request = dict(argv=["serial"], mpi_argv=["parallel"], directory=str(tmp_path),
                   mpi_uses_stdin=True, mpi=asdict(MpiSpec.from_value(count)))
    assert tuple(mpi_runtime.prepare_mpi(request)[0]) == (
        ("serial",) if expected == "serial" else (expected, *options, "parallel")
    )
    if expected == "serial" and os.name == "posix":
        def prepare(name="serial"):
            return mpi_runtime.prepare_mpi({"argv": [name], "directory": str(tmp_path)})[0]

        for name in ("./second/serial", "second/serial"):
            assert prepare(name) == [name]
        with monkeypatch.context() as patch:
            patch.setenv("PATH", "elsewhere")
            with pytest.raises(FileNotFoundError, match="Executable not found"):
                prepare()
            assert prepare("./second/serial") == ["./second/serial"]
        (second / "serial").unlink()
        with pytest.raises(PermissionError, match="not runnable"):
            prepare()
        blocked.unlink()
        with pytest.raises(FileNotFoundError, match="Executable not found"):
            prepare()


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


@pytest.mark.parametrize("mode, named, warn, remote", [
    ("disabled", False, False, False), ("explicit", False, False, False), ("explicit", True, False, False),
    ("serial_required", False, False, False), ("serial_auto", False, False, False), ("serial_explicit", False, False, False),
    ("required_missing", True, True, False), ("auto_missing", True, True, False), ("auto_missing", True, False, False),
    ("explicit", True, False, True),
    *((mode, True, False, remote) for mode in ("invalid_serial", "invalid_payload") for remote in (False, True)),
])
def test_direct_mpi_selects_payload_and_stdin_without_touching_protected_input(
    tmp_path, monkeypatch, mode, named, warn, remote,
):
    import io
    import warnings
    from kkrunner.backends import DirectBackend
    from kkrunner.backends.contracts import SubmissionNotStarted
    from kkrunner.execution import MpiNotFoundWarning, FailurePhase
    from kkrunner import RunManager, MemoryRunStore
    from kkrunner.files import FileMapping
    from .transfer_helpers import LoopbackSshTransport

    class Target(LoopbackSshTransport):
        def call(self, operation, *args, **kwargs):
            assert operation.function is not mpi_runtime.prepare_mpi
            return super().call(operation, *args, **kwargs)

        async def call_async(self, operation, *args, **kwargs):
            assert operation.function is not mpi_runtime.prepare_mpi
            return await super().call_async(operation, *args, **kwargs)

    local = tmp_path / "local" if remote else tmp_path
    target_dir = tmp_path / "remote" if remote else local
    local.mkdir(exist_ok=True)
    target_dir.mkdir(exist_ok=True)
    invalid = mode.startswith("invalid_")
    previous = target_dir / "previous.dat"
    if invalid:
        previous.write_text("previous result")

    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    monkeypatch.delenv("SLURM_NODELIST", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    command = (sys.executable, "-c", "import sys; print(sys.stdin.read())")
    launcher = (sys.executable, "-c", "import os,sys; os.execv(sys.argv[1], sys.argv[1:])")
    mpi = {"disabled": False, "explicit": launcher, "serial_required": True, "serial_auto": "auto",
           "serial_explicit": ("missing-launcher",), "required_missing": True, "auto_missing": "auto",
           "invalid_serial": False, "invalid_payload": launcher}[mode]
    missing = str(target_dir / ("missing-program" if mode == "invalid_serial" else "missing-parallel"))
    if mode == "invalid_serial":
        command = (missing,)
    parallel = (None if mode.startswith("serial_") or mode == "invalid_serial" else
                (sys.executable, "-c", "import sys; print('parallel:' + sys.stdin.read())") if mode == "explicit"
                else (missing,))
    source = local / "input.dat"
    if named:
        source.write_bytes(b"payload")
    spec = ExecutionSpec.from_declarations(
        command, mpi_argv=parallel, mpi=MpiSpec.from_value(mpi, warning=warn),
        mpi_uses_stdin=False, stdin=source if named else io.BytesIO(b"payload"),
        output_files=("*.dat",) if named else (), output_file="out", error_file="err", directory=local,
        mapping=FileMapping(local, target_dir) if remote else FileMapping())
    manager = RunManager(MemoryRunStore()) if invalid and not remote else False
    client = execution_configuration(DirectBackend, target=Target(isolated=True) if remote else None)
    run = configured_run(client, spec, tracked=manager, detached=False)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", MpiNotFoundWarning)
        if mode == "required_missing" or invalid:
            with pytest.raises(SubmissionNotStarted, match=missing if invalid else "no MPI launcher") as error:
                run.run()
            assert run.backend_id is None and run.exception is error.value
            assert not (local / "out").exists()
            if invalid:
                assert run.record.failure_phase == FailurePhase.LAUNCH
                assert missing in run.record.message
                assert previous.read_text() == "previous result"
                if manager:
                    assert manager.store.get(run.id) == run.record
        else:
            assert run.run().return_code == 0
            assert (local / "out").read_text() == ("parallel:\n" if mode == "explicit" else "payload\n")
    mpi_warnings = [item for item in captured if issubclass(item.category, MpiNotFoundWarning)]
    assert len(mpi_warnings) == int(mode == "auto_missing" and warn)
    if mpi_warnings:
        assert "without MPI" in str(mpi_warnings[0].message)
    assert spec.argv == command and spec.mpi_argv == parallel
    assert run.record.files.outputs.stdout.local_path == str(local / "out")
    assert run.record.files.outputs.stderr.local_path == str(local / "err")
    if named:
        assert source.read_bytes() == b"payload"
