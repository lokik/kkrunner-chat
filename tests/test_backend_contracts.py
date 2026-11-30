"""Backend contract invariants, independent of backend implementation."""

from kkrunner import FilePlan
from tests._helpers import create_native_run_parts, native_run

import pytest

from kkrunner.execution import ExecutionStatus, FailurePhase, RunState

from kkrunner.backends.contracts import (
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
    from kkrunner.runs.run import Run
    from kkrunner.runs.base import ExecutionSpec

    for backend in (DirectBackend, SupervisedBackend, PsijBackend):
        assert issubclass(backend, Backend)
        assert not hasattr(backend, "create_job")
        assert not hasattr(backend, "create_run_parts")
        endpoint = ExecutionClient(backend)
        assert not hasattr(endpoint, "create_run_parts")
        spec = ExecutionSpec(("true",), file_plan=FilePlan(directory=str(tmp_path)))
        run = endpoint.create_run(spec)
        assert not hasattr(run, "_file_session")
        assert not isinstance(run._binding, Run)
        assert run.spec is spec
        assert type(run) is Run
        assert run.record.state is RunState.NEW
        assert run._binding.backend is endpoint.backend
        assert run._binding.target is endpoint.target
        assert not hasattr(run, "_job")
        assert not hasattr(run, "execute")
        assert callable(run._execute_native)

    assert hasattr(DirectBackend, "stream")
    assert not hasattr(SupervisedBackend, "stream")
    assert not hasattr(PsijBackend, "stream")


def test_direct_reattachment_does_not_imply_submission_recovery():
    from kkrunner.backends import DirectBackend
    from kkrunner.client import ExecutionClient

    backend = ExecutionClient(DirectBackend).backend
    assert backend.reattach_unavailable_reason("opaque", stream_paths=("out",)) is None
    assert not hasattr(DirectBackend, "recover")


def test_local_and_ssh_managed_endpoints_use_one_client_job_class(tmp_path):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.client import ExecutionClient, SshTarget
    from kkrunner.files import FileMapping
    from kkrunner.runs.run import Run
    from kkrunner.runs.base import ExecutionSpec

    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
        directory=str(tmp_path),
        mapping=FileMapping(local_root=str(tmp_path), remote_root=str(tmp_path / "remote")),
    ),
    )
    local = create_native_run_parts(ExecutionClient(SupervisedBackend), spec)[0]
    remote = create_native_run_parts(ExecutionClient(SupervisedBackend, target=SshTarget("example")), spec)[0]
    assert type(local) is type(remote) is Run
    assert local.execution.target.is_local
    assert not remote.execution.target.is_local
    assert local.execution.backend.name == remote.execution.backend.name == "kkrunner"


def test_scheduler_rejects_attached_configuration(tmp_path):
    from kkrunner.backends import PsijBackend
    from kkrunner.client import ExecutionClient
    from kkrunner.runs.base import ExecutionSpec

    client = ExecutionClient(PsijBackend)
    spec = ExecutionSpec(("true",), file_plan=FilePlan(directory=str(tmp_path)))
    assert client.create_run(spec, detached=True).detached
    with pytest.raises(ValueError, match="fixed by the selected backend"):
        client.create_run(spec, detached=False)


def test_client_execution_binding_provides_backend_identity(tmp_path):
    from kkrunner.backends import PsijBackend
    from kkrunner.client import ExecutionClient
    from kkrunner.client.backend_execution import ExecutionBinding
    endpoint = ExecutionClient(PsijBackend)
    execution = ExecutionBinding(
        endpoint.backend, endpoint.target,
    )
    job = native_run(execution, client=endpoint, backend_id="opaque-id", initial_status=ExecutionStatus(RunState.RUNNING), detached=True)
    assert job.backend_id == "opaque-id"
    assert job.record.observed_status().state is RunState.RUNNING


@pytest.mark.parametrize("state, code, phase, message", [
    (RunState.UNKNOWN, None, None, "scheduler unavailable"),
    (RunState.FINISHED, None, None, None),
    (RunState.FAILED, 7, FailurePhase.EXECUTION, "native failure"),
    (RunState.CANCELLED, -15, None, None),
])
def test_native_status_reply_roundtrip(state, code, phase, message):
    from kkrunner.backends.support.messages import status_reply

    reply = status_reply(state, code, failure_phase=phase, error=message)
    assert reply == {
        "state": state.value, "return_code": code,
        "failure_phase": None if phase is None else phase.value, "error": message,
    }
    assert decode_job_status(reply) == ExecutionStatus(state, code, phase, message)


@pytest.mark.parametrize("backend", ["direct", "kkrunner", "psij", "slurm"])
def test_client_status_observes_each_native_identity_once(monkeypatch, tmp_path, backend):
    from kkrunner.backends.support.messages import status_reply
    from kkrunner.client import ExecutionClient
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
    from kkrunner.targets import LocalTarget

    client = ExecutionClient(backend)
    first, second = (
        ExecutionMetadata(client.target, WorkingDirectory(tmp_path), backend_id=identity,
                          backend=client.backend)
        for identity in ("first", "second")
    )
    calls = []

    def status(identities):
        calls.append(("status", identities))
        assert identities == ["first", "second"]
        return [status_reply(RunState.RUNNING), status_reply(RunState.UNKNOWN, error="unavailable")]

    monkeypatch.setattr(client.backend.implementation, "status", staticmethod(status))
    facts = client.status(first, second, first, second)
    assert [status.state for status in facts] == [
        RunState.RUNNING, RunState.UNKNOWN, RunState.RUNNING, RunState.UNKNOWN,
    ]
    assert facts[0] is facts[2] and facts[1] is facts[3]
    assert calls == [("status", ["first", "second"])]
    assert client.status() == ()
    with pytest.raises(ValueError, match="lacks a backend identity"):
        client.status(first, ExecutionMetadata(client.target, first.directory, backend=client.backend))
    assert len(calls) == 1

@pytest.mark.parametrize("failure", ["transport", "cardinality"])
def test_distinct_status_batch_failure(monkeypatch, tmp_path, failure):
    from kkrunner.client import ExecutionClient
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
    from kkrunner.targets import LocalTarget

    client = ExecutionClient("slurm")
    record = ExecutionMetadata(client.target, WorkingDirectory(tmp_path),
                               backend_id="one", backend=client.backend)

    async def call(self, operation, identities):
        assert operation.method == "status"
        assert identities == ["one"]
        if failure == "transport":
            raise OSError("unavailable")
        return []

    monkeypatch.setattr(LocalTarget, "call_async", call)
    if failure == "cardinality":
        with pytest.raises(ValueError, match="cardinality"):
            client.status(record, record)
    else:
        first, second = client.status(record, record)
        assert first is second
        assert first.state is RunState.UNKNOWN
        assert first.message == "Cannot query execution status: unavailable"


@pytest.mark.parametrize("kind", ["psij", "kkrunner"])
def test_managed_batch_preserves_independent_observation_failures(monkeypatch, kind):
    from subprocess import CalledProcessError
    from kkrunner.backends import backend_class

    backend = backend_class(kind)
    calls = []

    def observe(identity):
        calls.append(identity)
        if identity == "missing":
            raise OSError("missing")
        if identity == "scheduler":
            raise CalledProcessError(1, ["scheduler"])
        if identity == "invalid":
            raise ValueError("invalid identity")
        return {"state": "running"}

    from importlib import import_module
    monkeypatch.setattr(import_module(backend.__module__), "_status_for_identity", observe)
    facts = backend.status(["first", "missing", "scheduler", "last"])
    assert calls == ["first", "missing", "scheduler", "last"]
    assert [reply["state"] for reply in facts] == ["running", "unknown", "unknown", "running"]
    from kkrunner.backends.support.messages import status_reply
    assert facts[1] == status_reply(RunState.UNKNOWN, error="Cannot query execution status: missing")
    assert facts[2] == status_reply(
        RunState.UNKNOWN, error=f"Cannot query execution status: {CalledProcessError(1, ['scheduler'])}",
    )
    with pytest.raises(ValueError, match="invalid identity"):
        backend.status(["invalid"])


def test_direct_batch_runs_in_isolated_python(tmp_path):
    import subprocess
    import sys
    from kkrunner.backends import DirectBackend
    from kkrunner.targets.contracts import Operation
    from kkrunner.targets.implementations.ssh.rpc import operation_command
    from kkrunner.targets.rpc import operation_payload, operation_result

    identities = ["opaque-first", "opaque-last"]
    command = operation_command(Operation.for_backend(DirectBackend, "status"),
                                python=(sys.executable, "-I", "-S"))
    result = subprocess.run(command, input=operation_payload((identities,), {}),
                            text=True, capture_output=True, check=True, cwd=tmp_path)
    assert operation_result(result.stdout) == DirectBackend.status(identities)


def test_portable_batch_isolates_failed_observation():
    import json
    import subprocess
    import sys

    from kkrunner.backends.support.messages import collect_statuses, status_reply
    from kkrunner.targets.implementations.ssh.source import portable_bundle

    name, sources = portable_bundle(collect_statuses)
    script = "\n".join(source for _, source in sources)
    script += """
import json
def observe(identity):
    if identity == "missing":
        raise OSError("missing")
    return {"state": "running"}
"""
    script += f'print(json.dumps({name}(observe, ["first", "missing", "last"])))'
    result = subprocess.run((sys.executable, "-I", "-S", "-c", script),
                            text=True, capture_output=True, check=True)
    assert json.loads(result.stdout) == [
        {"state": "running"},
        status_reply(RunState.UNKNOWN, error="Cannot query execution status: missing"),
        {"state": "running"},
    ]


@pytest.mark.parametrize("kind", ["direct", "psij", "kkrunner", "slurm"])
def test_status_requires_a_batch_even_for_one_identity(kind):
    from kkrunner.backends import backend_class

    backend = backend_class(kind)
    assert backend.status([]) == []
    for invalid in ("one", [None], [""]):
        with pytest.raises(ValueError, match="list of nonempty native identities"):
            backend.status(invalid)


@pytest.mark.parametrize("kind", ["direct", "psij", "kkrunner", "slurm"])
@pytest.mark.parametrize("failure", ["transport", "invalid", "cardinality", "missing_state", "bad_state"])
def test_status_query_contract_is_shared_by_client_and_refresh(monkeypatch, tmp_path, kind, failure):
    import asyncio
    from kkrunner.client import ExecutionClient
    from kkrunner.client.backend_execution import ExecutionBinding
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
    from kkrunner.targets import LocalTarget

    client = ExecutionClient(kind)
    if kind == "slurm":
        from tests.test_slurm import handle
        identity = handle("1")
    else:
        identity = "opaque"
    execution = ExecutionMetadata(client.target, WorkingDirectory(tmp_path),
                                  backend_id=identity, backend=client.backend)

    def status(identities):
        assert identities == [identity]
        if failure == "transport":
            raise OSError("disconnected")
        if failure == "invalid":
            raise ValueError("invalid native identity")
        if failure == "missing_state":
            return [{}]
        if failure == "bad_state":
            return [{"state": "not-a-state"}]
        return []

    monkeypatch.setattr(client.backend.implementation, "status", staticmethod(status))
    from kkrunner import ExecutionSpec

    binding = ExecutionBinding(client.backend, client.target)
    run = native_run(binding, client=client,
                     spec=ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path)), backend_id=identity,
                     initial_status=ExecutionStatus(RunState.RUNNING), detached=True)

    async def check():
        if failure == "transport":
            first, second = await asyncio.to_thread(client.status, execution, execution)
            assert first is second
            assert first.state == RunState.UNKNOWN
            assert first.message == "Cannot query execution status: disconnected"
            assert await asyncio.to_thread(run.refresh) == RunState.UNKNOWN
            assert run.record.observed_status() == first
            initial = await asyncio.to_thread(binding.status, identity)
            assert initial == first
        else:
            message = {
                "invalid": "invalid native identity", "cardinality": "cardinality",
                "missing_state": "Invalid backend status reply", "bad_state": "not-a-state",
            }[failure]
            with pytest.raises(ValueError, match=message):
                await asyncio.to_thread(binding.status, identity)
            with pytest.raises(ValueError, match=message):
                await asyncio.to_thread(client.status, execution)
            with pytest.raises(ValueError, match=message):
                await asyncio.to_thread(run.refresh)

    from kkrunner.support.client_loop import run_on_client_loop_sync
    run_on_client_loop_sync(check)


@pytest.mark.parametrize("code", [0, 7, -15])
@pytest.mark.parametrize("cancelled", [False, True])
def test_process_exit_reply_is_shared_and_portable(code, cancelled):
    from kkrunner.backends.support.messages import process_exit_reply
    from kkrunner.targets.implementations.ssh.source import portable_bundle

    state = "cancelled" if cancelled else "finished" if code == 0 else "failed"
    expected = {
        "state": state,
        "return_code": code,
        "failure_phase": "execution" if state == "failed" else None,
        "error": f"Process exited with status {code}" if state == "failed" else None,
    }
    assert process_exit_reply(code, cancelled=cancelled) == expected
    entry, definitions = portable_bundle(process_exit_reply)
    namespace = {}
    exec("".join(source for _, source in definitions), namespace)
    assert namespace[entry](code, cancelled=cancelled) == expected
