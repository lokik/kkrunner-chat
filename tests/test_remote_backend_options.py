from tests._helpers import stage_request
from tests._helpers import ordinary_outputs
from tests._helpers import execution_configuration

from ._helpers import mapped_file_session
from kkrunner.backends.config import BackendConfig
"""Backend selection and file staging have one target-only wire request."""

import json
from dataclasses import asdict

from kkrunner import ExecutionSpec
from kkrunner.execution import MpiSpec

from kkrunner.files import FileMapping
from kkrunner import Run
from kkrunner.backends import PsijBackend, DirectBackend, SupervisedBackend

import pytest

from .test_transport import _LoopbackSshTransport


def test_remote_request_carries_target_backend_options_and_mpi_intent(tmp_path):
    local_root, remote_root = tmp_path / "local", tmp_path / "remote"
    directory = local_root / "calculation"
    directory.mkdir(parents=True)
    remote_root.mkdir()
    input_file = directory / "run.inp"
    input_file.write_text("input")
    potential = directory / "start.pot"
    potential.write_text("potential")

    client = execution_configuration(
        BackendConfig("psij", {"executor_name": "slurm"}),
        target=_LoopbackSshTransport(),
    )
    spec = ExecutionSpec.from_declarations(
        argv=("program",),
        mpi_argv=("programMPI", str(input_file)),
        mpi=MpiSpec.from_value(16),
        mapping=FileMapping(local_root=local_root, remote_root=remote_root),
        input_file=input_file,
        output_file=directory / "run.out",
        directory=str(directory),
        stdin=input_file,
        input_files=(input_file, potential),
    )
    staging_directory, part_files = mapped_file_session(client, spec)
    request, manifest = stage_request(part_files.target, part_files.files, staging_directory,
                                      spec=spec, backend=client.backend, detached=True,
                                      submission_key="test-run")
    remote_directory = remote_root / "calculation"
    assert request["backend_options"] == {"executor_name": "slurm", "url": None}
    assert request["submission_key"] == "test-run"
    assert request["argv"] == ["program"]
    assert request["mpi_uses_stdin"] is True
    assert request["mpi"] == json.loads(json.dumps(asdict(spec.mpi)))
    assert request["mpi_argv"][0] == "programMPI"
    assert request["mpi_argv"][1] == str(remote_directory / "run.inp")
    assert request["directory"] == str(remote_directory)
    assert "staging" not in request
    assert "local_root" not in request
    assert "client_sync" not in request
    assert request["input_file"] == str(remote_directory / "run.inp")
    assert request["stdin"] == str(remote_directory / "run.inp")
    assert request["output_file"] == str(remote_directory / "run.out")
    assert request["output_declarations"] == []
    assert request["protected_patterns"] == []
    assert set(request["protected_files"]) == {
        str(remote_directory / "run.inp"), str(remote_directory / "start.pot"),
    }
    assert (remote_directory / "run.inp").read_text() == "input"
    assert (remote_directory / "start.pot").read_text() == "potential"
    assert manifest.mapping.local_root == str(local_root)
    assert manifest.mapping.remote_root == str(remote_root)
    assert manifest.inputs


def test_untracked_remote_request_has_no_client_submission_key(tmp_path):
    root, remote_root = tmp_path / "local", tmp_path / "remote"
    directory = root / "work"
    directory.mkdir(parents=True)
    remote_root.mkdir()
    client = execution_configuration(BackendConfig("psij"), target=_LoopbackSshTransport())
    spec = ExecutionSpec.from_declarations(
        argv=("program",),directory=directory, mapping=FileMapping(local_root=root, remote_root=remote_root))
    staging_directory, part_files = mapped_file_session(client, spec)
    complete, _ = stage_request(part_files.target, part_files.files, staging_directory,
                                spec=spec, backend=client.backend, detached=True)
    assert complete["submission_key"] is None


def test_remote_file_declarations_are_target_only_and_single_sourced(tmp_path):
    root, remote_root = tmp_path / "local", tmp_path / "remote"
    directory = root / "work"
    directory.mkdir(parents=True)
    remote_root.mkdir()
    cache = directory / "restart.dat"
    cache.write_text("restart")
    client = execution_configuration(DirectBackend, target=_LoopbackSshTransport())
    spec = ExecutionSpec.from_declarations(
        argv=("program",),
        directory=directory,
        output_file=directory / "run.out",
        output_files=(directory / "plot-*.dat",),
        cache_files=(cache,),
        mapping=FileMapping(local_root=root, remote_root=remote_root),
    )
    staging_directory, part_files = mapped_file_session(client, spec)
    complete, manifest = stage_request(part_files.target, part_files.files, staging_directory,
                                       spec=spec, backend=client.backend, detached=False)
    remote_dir = remote_root / "work"
    assert complete["output_declarations"] == [[str(remote_dir / "plot-*.dat"), "pattern"]]
    assert complete["protected_files"] == [str(remote_dir / "restart.dat")]
    assert complete["protected_patterns"] == []
    assert complete["output_file"] == str(remote_dir / "run.out")
    assert "client_sync" not in complete
    assert "staging" not in complete
    assert ordinary_outputs(manifest.outputs)[0].remote_path == str(remote_dir / "plot-*.dat")
    assert manifest.outputs.caches[0].remote_path == str(remote_dir / "restart.dat")


@pytest.mark.parametrize("backend,detached,tracked", [
    (DirectBackend, True, True), (SupervisedBackend, False, False), (PsijBackend, True, False),
])
def test_run_dispatches_complete_request(tmp_path, monkeypatch, backend, detached, tracked):
    from kkrunner.runs.manager import RunManager
    from kkrunner.runs.records import RunStore
    from kkrunner.targets import LocalTarget

    captured = []
    accepted = {"remote_id": "accepted", "state": "running"}

    class Call:
        async def wait(self, subscription=None, *, acceptance=False):
            if acceptance:
                return accepted
            return dict(accepted, state="finished", return_code=0, output_drained=True)

        async def close(self):
            return None

    async def open_call(self, operation, request, on_output, **options):
        assert operation.method == "stream"
        captured.append(request)
        return Call()

    def call(self, operation, request):
        assert operation.method == "submit"
        captured.append(request)
        return accepted

    monkeypatch.setattr(LocalTarget, "open_call", open_call)
    monkeypatch.setattr(LocalTarget, "call", call)
    spec = ExecutionSpec.from_declarations(("true",), directory=tmp_path)
    config = execution_configuration(backend)
    manager = RunManager(RunStore(tmp_path / "history")) if tracked else False
    run = Run.create(spec, backend=config.backend, tracked=manager, detached=detached)
    if detached:
        run.submit()
    else:
        run.run()
    request, = captured
    assert request["backend_options"] == dict(config.backend.options)
    assert request["submission_key"] == run.record.execution.submission_key
    assert bool(request["submission_key"]) is tracked
    assert request["detached"] is detached
    assert request["argv"] == ["true"]
    assert request["directory"] == str(tmp_path)
    assert run.backend_id == "accepted"
