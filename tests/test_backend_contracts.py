"""Backend contract invariants, independent of backend implementation."""

from tests._helpers import create_job_parts, native_job

import pytest

from kkrunner.execution import ExecutionStatus, FailurePhase, RunState

from kkrunner.backends.contracts import (
    BackendCapability,
    decode_job_status,
)




@pytest.mark.parametrize("state", ("preprocessing", "collecting", "postprocessing", "submitting"))
def test_client_phases_are_not_backend_statuses(state):
    with pytest.raises(ValueError):
        decode_job_status({"state": state})


def test_submitting_is_a_client_execution_status():
    assert ExecutionStatus(RunState.SUBMITTING).state is RunState.SUBMITTING


@pytest.mark.parametrize("phase", ("preprocessing", "files", "download", "postprocessing"))
def test_native_reply_rejects_client_failure_phases(phase):
    with pytest.raises(ValueError):
        decode_job_status({"state": "failed", "failure_phase": phase})


@pytest.mark.parametrize("phase", (FailurePhase.SUBMISSION, FailurePhase.LAUNCH,
                                  FailurePhase.EXECUTION, FailurePhase.OUTPUT))
def test_native_reply_preserves_backend_failure_phase(phase):
    assert decode_job_status({
        "state": "failed", "return_code": 7, "failure_phase": phase.value, "error": "exit 7",
    }) == ExecutionStatus(RunState.FAILED, return_code=7, failure_phase=phase, message="exit 7")



def test_status_validates_execution_facts_without_client_phases():
    status = ExecutionStatus("failed", return_code=7, failure_phase="execution", message="exit 7")
    assert status.state is RunState.FAILED
    assert status.failure_phase is FailurePhase.EXECUTION
    with pytest.raises(ValueError):
        ExecutionStatus("downloading")
    with pytest.raises(TypeError):
        ExecutionStatus(RunState.FINISHED, return_code=True)


def test_backends_are_namespaces_and_endpoints_own_jobs(tmp_path):
    from kkrunner.backends import DirectBackend, SupervisedBackend, PsijBackend
    from kkrunner.backends.contracts import Backend
    from kkrunner.client import ExecutionClient
    from kkrunner.client.job import Job
    from kkrunner.runs.base import ExecutionSpec

    for backend in (DirectBackend, SupervisedBackend, PsijBackend):
        assert issubclass(backend, Backend)
        assert not hasattr(backend, "create_job")
        assert not hasattr(backend, "create_run_parts")
        endpoint = ExecutionClient(backend)
        assert callable(endpoint.create_run_parts)
        spec = ExecutionSpec(("true",), directory=str(tmp_path))
        binding, files = endpoint.create_run_parts(spec)
        assert not isinstance(binding, Job)
        assert not hasattr(files, "spec")
        run = endpoint.create_run(spec)
        assert run.spec is spec
        job = run._job
        assert type(job) is Job
        assert job._run is run
        assert run.record.state is RunState.NEW
        assert job.execution.backend is endpoint.backend
        assert job.execution.target is endpoint.target
        assert all(hasattr(job, name) for name in ("execute", "cancel"))
        assert not any(hasattr(job, name) for name in ("submit", "wait", "run", "status", "refresh_status", "state", "backend_id"))

    assert DirectBackend.execution_mode == "direct"
    assert SupervisedBackend.execution_mode == PsijBackend.execution_mode == "managed"


def test_direct_reattachment_does_not_imply_submission_recovery():
    from kkrunner.backends import DirectBackend
    from kkrunner.client import ExecutionClient

    capabilities = ExecutionClient(DirectBackend).backend.supports
    assert BackendCapability.REATTACH in capabilities
    assert BackendCapability.RECOVER not in capabilities


def test_local_and_ssh_managed_endpoints_use_one_client_job_class(tmp_path):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.client import ExecutionClient, SshTarget, StagingSpec
    from kkrunner.client.job import Job
    from kkrunner.runs.base import ExecutionSpec

    spec = ExecutionSpec(
        ("true",), directory=str(tmp_path),
        staging=StagingSpec(local_root=str(tmp_path), remote_root=str(tmp_path / "remote")),
    )
    local = create_job_parts(ExecutionClient(SupervisedBackend), spec)[0]
    remote = create_job_parts(ExecutionClient(SupervisedBackend, target=SshTarget("example")), spec)[0]
    assert type(local) is type(remote) is Job
    assert local.execution.target.is_local
    assert not remote.execution.target.is_local
    assert local.execution.backend.name == remote.execution.backend.name == "kkrunner"


def test_scheduler_rejects_attached_configuration(tmp_path):
    from kkrunner.backends import PsijBackend
    from kkrunner.client import ExecutionClient
    from kkrunner.runs.base import ExecutionSpec

    client = ExecutionClient(PsijBackend)
    spec = ExecutionSpec(("true",), directory=str(tmp_path))
    assert client.create_run(spec, detached=True).detached
    with pytest.raises(ValueError, match="fixed by the selected backend"):
        client.create_run(spec, detached=False)


def test_client_execution_binding_provides_backend_identity(tmp_path):
    from kkrunner.backends import PsijBackend
    from kkrunner.client import ExecutionClient
    from kkrunner.client.backend_execution import bind_execution
    from kkrunner.client.job import Job

    endpoint = ExecutionClient(PsijBackend)
    execution = bind_execution(
        endpoint.backend, endpoint.target,
        attachment=True,
    )
    job = native_job(execution, client=endpoint, backend_id="opaque-id", initial_status=ExecutionStatus(RunState.RUNNING))
    assert job._run.backend_id == "opaque-id"
    assert job._run.record.observed_status().state is RunState.RUNNING


@pytest.mark.parametrize("state, code, phase, message", [
    (RunState.UNKNOWN, None, None, "scheduler unavailable"),
    (RunState.FINISHED, None, None, None),
    (RunState.FAILED, 7, FailurePhase.EXECUTION, "native failure"),
    (RunState.CANCELLED, -15, None, None),
])
def test_native_status_projection_preserves_facts_without_file_diagnostics(state, code, phase, message):
    from kkrunner.backends.support.messages import native_status_reply

    status = ExecutionStatus(state, code, phase, message,
                             output_pending=state.is_terminal, file_error="output unavailable")
    reply = native_status_reply(status)
    assert reply == {
        "state": state.value, "return_code": code,
        "failure_phase": None if phase is None else phase.value, "error": message,
    }
    assert decode_job_status(reply) == ExecutionStatus(state, code, phase, message)
