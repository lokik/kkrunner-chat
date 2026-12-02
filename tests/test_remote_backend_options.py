import kkrunner.client.file_session as file_session_module
from tests._helpers import ordinary_outputs
from tests._helpers import execution_configuration

from kkrunner.backends.contracts import decode_reply
from ._helpers import mapped_file_session
from kkrunner.backends.config import BackendConfig
"""Backend selection and file staging have one target-only wire request."""

import json
from dataclasses import asdict, replace

from kkrunner import ExecutionSpec
from kkrunner.execution import MpiSpec

from kkrunner.files import FileMapping
from kkrunner import Run
from kkrunner.backends import PsijBackend, DirectBackend, SupervisedBackend

import pytest

from .transfer_helpers import LoopbackSshTransport as _LoopbackSshTransport


@pytest.mark.parametrize("backend, submission_key, parallel_stdin", [
    (PsijBackend, None, True), (PsijBackend, "test-run", False), (DirectBackend, None, False),
])
def test_remote_request_carries_only_prepared_target_namespace(tmp_path, backend, submission_key, parallel_stdin):
    local_root, remote_root = tmp_path / "local", tmp_path / "remote"
    directory = local_root / "calculation"
    directory.mkdir(parents=True)
    remote_root.mkdir()
    for name in ("run.inp", "start.pot", "restart.dat"):
        (directory / name).write_text(name)
    input_file = directory / "run.inp"
    config = BackendConfig("psij", {"executor_name": "slurm"}) if backend is PsijBackend else BackendConfig("direct")
    client = execution_configuration(config, target=_LoopbackSshTransport())
    spec = ExecutionSpec.from_declarations(
        argv=("program", "run.inp"), mpi_argv=("programMPI", str(input_file)),
        mpi=MpiSpec.from_value(16), mpi_uses_stdin=parallel_stdin,
        mapping=FileMapping(local_root=local_root, remote_root=remote_root),
        input_file=input_file, stdin=input_file, input_files=(input_file, "start.pot"),
        output_file="run.out", output_files=("plot-*.dat",), cache_files=("restart.dat",),
        directory=directory,
    )
    _, session = mapped_file_session(client, spec)
    record = replace(session.record, detached=backend is PsijBackend,
                     execution=replace(session.record.execution, submission_key=submission_key))
    request, manifest = file_session_module.prepare_submission(record, spec=spec)
    remote = remote_root / "calculation"
    assert request["backend_options"] == dict(config.options)
    assert request["submission_key"] == submission_key
    assert request["argv"] == ["program", str(remote / "run.inp")]
    assert request["mpi_argv"] == ["programMPI", str(remote / "run.inp")]
    assert request["mpi_uses_stdin"] is parallel_stdin
    assert request["mpi"] == json.loads(json.dumps(asdict(spec.mpi)))
    assert request["directory"] == str(remote)
    assert request["stdin"] == str(remote / "run.inp")
    assert request["output_file"] == str(remote / "run.out")
    assert request["output_declarations"] == [[str(remote / "plot-*.dat"), "pattern"]]
    assert {tuple(item) for item in request["protected_declarations"]} == {
        (str(remote / name), "file") for name in ("run.inp", "start.pot", "restart.dat")
    }
    assert not {"staging", "local_root", "client_sync"} & request.keys()
    for name in ("run.inp", "start.pot", "restart.dat"):
        assert (remote / name).read_text() == name
    assert manifest.mapping.local_root == str(local_root)
    assert manifest.mapping.remote_root == str(remote_root)
    assert manifest.inputs
    assert ordinary_outputs(manifest.outputs)[0].remote_path == str(remote / "plot-*.dat")
    assert manifest.outputs.caches[0].remote_path == str(remote / "restart.dat")
    assert spec.argv == ("program", "run.inp")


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
                return accepted, None
            return decode_reply(dict(accepted, state="finished", return_code=0, output_drained=True))

        async def close(self):
            return None

    async def open_call(self, operation, request, on_output, **options):
        assert operation.method == "stream"
        captured.append(request)
        return Call()

    def call(self, operation, request):
        if operation.method == "acknowledge":
            assert request == "accepted"
            return True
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
