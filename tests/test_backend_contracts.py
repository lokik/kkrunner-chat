"""Backend contract invariants, independent of backend implementation."""

from tests._helpers import execution_configuration, configured_run
from kkrunner.client.backend_execution import status_executions

from tests._helpers import native_run

import pytest

from kkrunner.execution import ExecutionStatus, FailurePhase, RunState

from kkrunner.backends.contracts import (
    decode_job_status,
)


def test_status_validates_execution_facts_without_client_phases():
    assert ExecutionStatus(RunState.SUBMITTING).state is RunState.SUBMITTING
    status = ExecutionStatus("failed", return_code=7, failure_phase="execution", message="exit 7")
    assert status.state is RunState.FAILED
    assert status.failure_phase is FailurePhase.EXECUTION
    with pytest.raises(ValueError):
        ExecutionStatus("downloading")
    with pytest.raises(TypeError):
        ExecutionStatus(RunState.FINISHED, return_code=True)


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

    (name,), sources = portable_bundle(collect_statuses)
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


@pytest.mark.parametrize("kind,failure", [
    *((kind, failure) for kind in ("direct", "slurm")
      for failure in ("transport", "unsupported", "invalid", "cardinality", "missing_state", "bad_state")),
    ("psij", "invalid"), ("kkrunner", "invalid"),
])
def test_status_query_contract_is_shared_by_client_and_refresh(monkeypatch, tmp_path, kind, failure):

    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory

    client = execution_configuration(kind)
    if kind == "slurm":
        from tests.test_slurm import handle
        identity = handle("1")
    else:
        identity = "opaque"
    execution = ExecutionMetadata(client.target, WorkingDirectory(tmp_path),
                                  backend_id=identity, backend=client.backend)

    def status(target, operation, identities):
        assert operation.method == "status"
        assert identities == [identity]
        if failure == "transport":
            raise OSError("disconnected")
        if failure == "unsupported":
            from kkrunner.backends.contracts import UnsupportedCapability
            raise UnsupportedCapability("status unavailable")
        if failure == "invalid":
            raise ValueError("invalid native identity")
        if failure == "missing_state":
            return [{}]
        if failure == "bad_state":
            return [{"state": "not-a-state"}]
        return []

    if kind == "slurm":
        async def call_async(target, operation, identities):
            return status(target, operation, identities)
        monkeypatch.setattr(type(client.target), "call_async", call_async)
    else:
        monkeypatch.setattr(type(client.target), "call", status)
    from kkrunner import ExecutionSpec

    run = native_run(client=client,
                     spec=ExecutionSpec.from_declarations(("true",),directory=tmp_path), backend_id=identity,
                     initial_status=ExecutionStatus(RunState.RUNNING), detached=True)

    if failure in ("transport", "unsupported"):
        first, second = status_executions(execution, execution)
        assert first is second
        assert first.state == RunState.UNKNOWN
        assert first.message == ("Cannot query execution status: disconnected"
                                 if failure == "transport" else "status unavailable")
        assert run.refresh() == RunState.UNKNOWN
        assert run.record.state == first.state
        assert run.record.message == first.message
        assert run.record.return_code == first.return_code
        assert run.record.failure_phase == first.failure_phase
    else:
        message = {
            "invalid": "invalid native identity", "cardinality": "cardinality",
            "missing_state": "Invalid backend status reply", "bad_state": "not-a-state",
        }[failure]
        with pytest.raises(ValueError, match=message):
            status_executions(execution, execution)
        with pytest.raises(ValueError, match=message):
            run.refresh()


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
    (entry,), definitions = portable_bundle(process_exit_reply)
    namespace = {}
    exec("".join(source for _, source in definitions), namespace)
    assert namespace[entry](code, cancelled=cancelled) == expected


@pytest.mark.parametrize("reply", [
    {}, None, {"remote_id": "job"},
    *[{"state": state} for state in ("preprocessing", "collecting", "postprocessing", "submitting", "lost")],
    *[{"state": "failed", "failure_phase": phase} for phase in ("preprocessing", "files", "download", "postprocessing")],
])
def test_native_status_rejects_missing_state_and_client_only_phases(reply):
    with pytest.raises(ValueError):
        decode_job_status(reply)


@pytest.mark.parametrize("state, code, phase, message", [
    (RunState.UNKNOWN, None, None, "scheduler unavailable"),
    (RunState.FINISHED, None, None, None),
    (RunState.FAILED, 7, FailurePhase.EXECUTION, "native failure"),
    (RunState.CANCELLED, -15, None, None),
    (RunState.RUNNING, None, None, None),
    *[(RunState.FAILED, 7, phase, "exit 7")
      for phase in (FailurePhase.SUBMISSION, FailurePhase.LAUNCH, FailurePhase.OUTPUT)],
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
@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("failure", [None, "transport", "unsupported"])
def test_status_batches_native_identities_without_observer_or_file_io(monkeypatch, tmp_path, backend, remote, failure):
    from dataclasses import replace
    from threading import get_ident
    from kkrunner import Run
    from kkrunner.backends.config import BackendConfig
    from kkrunner.backends.contracts import UnsupportedCapability
    from kkrunner.backends.support.messages import status_reply
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
    from kkrunner.targets import SshTarget

    client = execution_configuration(backend, target=SshTarget("cluster") if remote else None)
    if backend == "slurm":
        from tests.test_slurm import handle
        identities = [handle("1"), handle("2")]
    else:
        identities = ["first", "second"]
    first, second = (ExecutionMetadata(client.target, WorkingDirectory(tmp_path), backend_id=identity,
                                      backend=client.backend) for identity in identities)
    if backend == "psij":
        second = replace(second, backend=BackendConfig("psij", {"executor_name": "pbs"}))
    calls, caller = [], get_ident()

    def status(target, operation, requested):
        assert target == client.target and operation.backend is client.backend.implementation
        assert operation.method == "status" and requested == identities
        if backend != "slurm":
            assert get_ident() == caller
        calls.append(requested)
        if failure == "transport":
            raise OSError("disconnected")
        if failure == "unsupported":
            raise UnsupportedCapability("status unavailable")
        return [status_reply(RunState.RUNNING),
                status_reply(RunState.FAILED, 7, failure_phase=FailurePhase.EXECUTION, error="native failure")]

    async def status_async(*args):
        return status(*args)

    def unexpected(*args, **kwargs):
        pytest.fail("Status observation needs no Run, mapping resolution or asynchronous non-Slurm call")

    monkeypatch.setattr(Run, "__init__", unexpected)
    monkeypatch.setattr(type(client.target), "resolve_path", unexpected)
    monkeypatch.setattr(type(client.target), "call", unexpected if backend == "slurm" else status)
    monkeypatch.setattr(type(client.target), "call_async", status_async if backend == "slurm" else unexpected)
    assert status_executions() == ()
    with pytest.raises(ValueError, match="different transport or backend"):
        status_executions(first, replace(second, backend=BackendConfig("psij" if backend == "direct" else "direct")))
    with pytest.raises(ValueError, match="lacks a backend identity"):
        status_executions(first, replace(second, backend_id=None))
    assert not calls
    facts = status_executions(first, second, first, second)
    assert calls == [identities]
    assert facts[0] is facts[2] and facts[1] is facts[3]
    if failure:
        assert all(fact.state == RunState.UNKNOWN and fact.return_code is None for fact in facts)
        assert all(fact.message == ("Cannot query execution status: disconnected" if failure == "transport"
                                    else "status unavailable") for fact in facts)
    else:
        assert facts == (ExecutionStatus(RunState.RUNNING),
                         ExecutionStatus(RunState.FAILED, 7, FailurePhase.EXECUTION, "native failure")) * 2
        assert not hasattr(facts[0], "backend_id")
    assert first.backend_id == identities[0]


def test_disappeared_local_process_is_unknown(monkeypatch, tmp_path):
    import sys
    from kkrunner.backends import SupervisedBackend
    from kkrunner.remote.handles import encode_handle
    from kkrunner.backends.implementations.supervised import backend as process_operations
    from kkrunner.runs import ExecutionMetadata, WorkingDirectory
    executor = execution_configuration(SupervisedBackend)
    identity = process_operations.ProcessIdentity(
        12345, 0, "linux-ticks", "00000000-0000-0000-0000-000000000001",
    ) if sys.platform.startswith("linux") else process_operations.ProcessIdentity(12345, 0, "epoch")
    handle = encode_handle("kkrunner", {
        "identity": identity.to_dict(),
        "receipt_id": "a" * 32,
        "socket_path": str(tmp_path / "socket"),
    })
    execution = ExecutionMetadata(
        executor.target, WorkingDirectory(str(tmp_path)), handle, backend=executor.backend,
    )
    monkeypatch.setattr(process_operations.mailbox, "read_receipt", lambda receipt_id: None)

    def absent(cls, pid):
        assert pid == identity.pid
        return None

    monkeypatch.setattr(process_operations.ProcessIdentity, "read", classmethod(absent))
    (status,) = status_executions(execution)
    assert status.state == RunState.UNKNOWN
    assert status.return_code is None
    assert status.file_error == "Supervisor exited without an available output receipt"


@pytest.mark.parametrize(
    "state, phase, stream_state",
    [
        (RunState.RUNNING, None, None),
        (RunState.UNKNOWN, None, None),
        (RunState.FINISHED, None, "available"),
        (RunState.CANCELLED, None, "available"),
        (RunState.FAILED, FailurePhase.EXECUTION, "available"),
        (RunState.FAILED, FailurePhase.LAUNCH, "skipped"),
        (RunState.FAILED, FailurePhase.OUTPUT, "failed"),
    ],
)
def test_local_status_preserves_native_facts_and_projects_stream_availability(
    monkeypatch, tmp_path, state, phase, stream_state,
):
    from kkrunner.backends import SupervisedBackend
    from kkrunner.backends.config import BackendConfig
    from kkrunner.backends.implementations.supervised import backend as process_operations
    from kkrunner.files import FileEntry, FileManifest, OutputFiles
    from kkrunner.targets import LocalTarget
    from kkrunner.runs import ExecutionMetadata, WorkingDirectory, RunRecord
    from kkrunner import RunFileState
    from kkrunner.runs.processing import finish_files
    from dataclasses import replace
    output = tmp_path / "run.out"
    output.write_bytes(b"partial output")
    files = FileManifest(outputs=OutputFiles(declarations=(FileEntry(local_path=str(output), availability_state="pending"),), stdout_index=0))
    facts = {
        "state": state.value,
        "return_code": 0 if state == RunState.FINISHED else 7,
        "error": "backend message",
        "failure_phase": None if phase is None else phase.value,
    }
    backend_id = "opaque-backend-reference"
    monkeypatch.setattr(
        process_operations,
        "_status_for_identity",
        lambda identity: facts if identity == backend_id else pytest.fail("Unexpected backend identity"),
    )
    endpoint = execution_configuration(SupervisedBackend)
    queried = status_executions(
        ExecutionMetadata(LocalTarget(), WorkingDirectory(str(tmp_path)), backend_id, backend=BackendConfig("kkrunner")),
    )[0]
    record = RunRecord.new(directory=tmp_path, target=endpoint.target, backend=endpoint.backend, files=files)
    record = replace(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                     execution=record.execution.submitted(backend_id))
    current = record.update_native(queried)
    if state.is_terminal:
        current, _ = finish_files(current)
    assert queried.state == state
    assert queried.return_code == facts["return_code"]
    assert queried.message == "backend message"
    assert queried.failure_phase == phase
    if stream_state is None:
        assert current.file_state == RunFileState.WAITING
        assert current.files.outputs.stdout.availability_state == "pending"
    else:
        assert current.files.outputs.stdout.availability_state == stream_state
        assert files.outputs.stdout.availability_state == "pending"
