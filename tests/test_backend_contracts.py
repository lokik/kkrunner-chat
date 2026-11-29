"""Backend contract invariants, independent of backend implementation."""

from dataclasses import FrozenInstanceError

import pytest

from kkrunner.execution import RunState

from kkrunner.backends.contracts import (
    BackendCapability,
    JobFailurePhase,
    JobRef,
    JobStatus,
    RecoveryDisposition,
    RecoveryResult,
    decode_job_status,
)




@pytest.mark.parametrize("state", ("preprocessing", "collecting", "postprocessing", "submitting"))
def test_client_phases_are_not_backend_statuses(state):
    with pytest.raises(ValueError):
        JobStatus(state)
    with pytest.raises(ValueError):
        decode_job_status({"state": state})


@pytest.mark.parametrize("phase", ("preprocessing", "artifacts", "download", "postprocessing"))
def test_native_reply_rejects_client_failure_phases(phase):
    with pytest.raises(ValueError):
        decode_job_status({"state": "failed", "failure_phase": phase})


@pytest.mark.parametrize("phase", tuple(JobFailurePhase))
def test_native_reply_preserves_backend_failure_phase(phase):
    assert decode_job_status({
        "state": "failed", "return_code": 7, "failure_phase": phase.value, "error": "exit 7",
    }) == JobStatus(RunState.FAILED, return_code=7, failure_phase=phase, message="exit 7")



def test_job_ref_contains_backend_scoped_identity():
    ref = JobRef("psij", "opaque-native-job")
    assert ref.backend == "psij"
    assert ref.token == "opaque-native-job"
    with pytest.raises(FrozenInstanceError):
        ref.token = "replacement"
    with pytest.raises(ValueError, match="nonempty"):
        JobRef("", "a")
    with pytest.raises(ValueError, match="nonempty"):
        JobRef("kkrunner", "")



def test_recovery_result_requires_job_identity_only_if_found():
    ref = JobRef("kkrunner", "opaque")
    result = RecoveryResult.found(ref)
    assert result.disposition is RecoveryDisposition.FOUND
    assert result.ref == ref
    for result in (RecoveryResult.indeterminate(), RecoveryResult.unsupported()):
        assert result.ref is None
    with pytest.raises(ValueError, match="Exactly FOUND"):
        RecoveryResult(RecoveryDisposition.FOUND)
    with pytest.raises(ValueError, match="Exactly FOUND"):
        RecoveryResult(RecoveryDisposition.INDETERMINATE, ref)


def test_status_validates_execution_facts_without_client_phases():
    status = JobStatus("failed", return_code=7, failure_phase="execution", message="exit 7")
    assert status.state is RunState.FAILED
    assert status.failure_phase is JobFailurePhase.EXECUTION
    with pytest.raises(ValueError):
        JobStatus("downloading")
    with pytest.raises(TypeError):
        JobStatus(RunState.FINISHED, return_code=True)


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
        job = endpoint.create_run_parts(
            ExecutionSpec(("true",), directory=str(tmp_path))
        )[0]
        assert type(job) is Job
        assert job.execution.backend is endpoint.backend
        assert job.execution.target is endpoint.target
        assert all(hasattr(job, name) for name in ("submit", "wait", "cancel", "status", "ref"))

    assert DirectBackend().execution_mode == "direct"
    assert SupervisedBackend().execution_mode == PsijBackend().execution_mode == "managed"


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
    local = ExecutionClient(SupervisedBackend).create_run_parts(spec)[0]
    remote = ExecutionClient(SupervisedBackend, target=SshTarget("example")).create_run_parts(spec)[0]
    assert type(local) is type(remote) is Job
    assert local.execution.target.is_local
    assert not remote.execution.target.is_local
    assert local.execution.backend.name == remote.execution.backend.name == "kkrunner"


def test_scheduler_rejects_attached_configuration(tmp_path):
    from kkrunner.backends import PsijBackend
    from kkrunner.client import ExecutionClient
    from kkrunner.runs.base import ExecutionSpec

    part_job, part_files = ExecutionClient(PsijBackend).create_run_parts(
        ExecutionSpec(("true",), directory=str(tmp_path))
    )
    part_job.configure_detached(True)
    with pytest.raises(ValueError, match="fixed by the selected backend"):
        part_job.configure_detached(False)


def test_client_execution_binding_provides_backend_identity_for_job_ref(tmp_path):
    from kkrunner.backends import PsijBackend
    from kkrunner.client import ExecutionClient
    from kkrunner.client.backend_execution import bind_execution
    from kkrunner.client.job import Job

    endpoint = ExecutionClient(PsijBackend)
    execution = bind_execution(
        endpoint.backend, endpoint.target,
        ref=JobRef("psij", "opaque-id"), status={"state": "running"},
    )
    job = Job(execution)
    assert job.ref == JobRef("psij", "opaque-id")
    assert job.backend_id == "opaque-id"
    assert job.status().state is RunState.RUNNING
