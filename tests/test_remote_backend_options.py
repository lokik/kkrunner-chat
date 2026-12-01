from tests._helpers import ordinary_outputs
from tests._helpers import execution_configuration

from kkrunner.targets import Target as TransportTarget
from ._helpers import mapped_file_session
import kkrunner.client.file_session as file_session_module
from kkrunner import FilePlan
from kkrunner.backends.config import BackendConfig
"""Backend selection and file staging have one target-only wire request."""

from threading import get_ident
import json
from dataclasses import asdict

from kkrunner import ExecutionSpec
from kkrunner.execution import MpiSpec

from kkrunner.files import FileMapping
from kkrunner import Run
from kkrunner.runs.records import RunRecord
from kkrunner.backends import PsijBackend, DirectBackend, SupervisedBackend

import pytest
from kkrunner.files import FileManifest

from .test_transport import _LoopbackSshTransport


def submitted_request(backend, request, *, detached, submission_key=None):
    captured = []
    facts = {"remote_id": "accepted", "state": "running"}

    caller = get_ident()

    class CaptureTarget(TransportTarget):
        def call(self, operation, request):
            assert get_ident() == caller
            assert operation.method == "submit"
            captured.append(request)
            return facts

        async def open_call(self, operation, request, on_output, **options):
            assert get_ident() != caller
            assert operation.method == "stream"
            captured.append(request)
            return self

        async def wait(self, *, acceptance=False):
            assert acceptance
            return facts

        async def close(self):
            pass

    binding = Run(record=RunRecord.new(directory=".", target=CaptureTarget(), backend=backend,
                                       submission_key=submission_key, detached=detached))
    try:
        identity, status, interrupted = binding._submit_native(
            binding.record, request, submit_only=True,
            follow_options=dict(stdout_offset=0, stderr_offset=0, stdout_path=None, stderr_path=None),
        )
        assert identity == "accepted"
        assert status.state.value == "running"
        assert interrupted is None
    finally:
        assert binding._close_call() == (None, None)
    result, = captured
    return result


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
    spec = ExecutionSpec(
        argv=("program",),
        mpi_argv=("programMPI", str(input_file)),
        mpi=MpiSpec.from_value(16),
        file_plan=FilePlan(
        mapping=FileMapping(local_root=local_root, remote_root=remote_root),
        input_file=input_file,
        output_file=directory / "run.out",
        directory=str(directory),
        stdin=input_file,
        input_files=(input_file, potential),
    ),
    )
    staging_directory, part_files = mapped_file_session(client, spec.file_plan)
    request, staged_files = file_session_module.prepare_submission(part_files.target, part_files.files, staging_directory, spec=spec)
    manifest = staged_files
    request = submitted_request(client.backend, request, detached=True, submission_key="test-run")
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
    spec = ExecutionSpec(
        argv=("program",),
        file_plan=FilePlan(directory=directory, mapping=FileMapping(local_root=root, remote_root=remote_root)),
    )
    staging_directory, part_files = mapped_file_session(client, spec.file_plan)
    request, _ = file_session_module.prepare_submission(part_files.target, part_files.files, staging_directory, spec=spec)
    complete = submitted_request(client.backend, request, detached=True)
    assert complete["submission_key"] is None


def test_remote_file_declarations_are_target_only_and_single_sourced(tmp_path):
    root, remote_root = tmp_path / "local", tmp_path / "remote"
    directory = root / "work"
    directory.mkdir(parents=True)
    remote_root.mkdir()
    cache = directory / "restart.dat"
    cache.write_text("restart")
    client = execution_configuration(DirectBackend, target=_LoopbackSshTransport())
    spec = ExecutionSpec(
        argv=("program",),
        file_plan=FilePlan(
        directory=directory,
        output_file=directory / "run.out",
        output_files=(directory / "plot-*.dat",),
        cache_files=(cache,),
        mapping=FileMapping(local_root=root, remote_root=remote_root),
    ),
    )
    staging_directory, part_files = mapped_file_session(client, spec.file_plan)
    request, staged_files = file_session_module.prepare_submission(part_files.target, part_files.files, staging_directory, spec=spec)
    manifest = staged_files
    complete = submitted_request(client.backend, request, detached=False)
    remote_dir = remote_root / "work"
    assert complete["output_declarations"] == [[str(remote_dir / "plot-*.dat"), "pattern"]]
    assert complete["protected_files"] == [str(remote_dir / "restart.dat")]
    assert complete["protected_patterns"] == []
    assert complete["output_file"] == str(remote_dir / "run.out")
    assert "client_sync" not in complete
    assert "staging" not in complete
    assert ordinary_outputs(manifest.outputs)[0].remote_path == str(remote_dir / "plot-*.dat")
    assert manifest.outputs.caches[0].remote_path == str(remote_dir / "restart.dat")


@pytest.mark.parametrize("backend,detached", [(DirectBackend, True), (SupervisedBackend, False)])
def test_submission_binding_owns_effective_detachment(tmp_path, backend, detached):
    client = execution_configuration(backend)
    spec = ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path))
    staging_directory, part_files = mapped_file_session(client, spec.file_plan)
    prepared, _ = file_session_module.prepare_submission(part_files.target, part_files.files, staging_directory, spec=spec)
    assert not {"backend", "backend_options", "submission_key", "detached"}.intersection(prepared)
    request = submitted_request(client.backend, prepared, detached=detached, submission_key="native-submission")
    assert request["backend_options"] == dict(client.backend.options)
    assert request["submission_key"] == "native-submission"
    assert request["detached"] is detached
