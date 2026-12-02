"""Backend contract invariants, independent of backend implementation."""

from tests._helpers import execution_configuration
from kkrunner.client.backend_execution import status_executions

from tests._helpers import native_run

import pytest

from kkrunner.execution import ExecutionStatus, FailurePhase, RunState

from kkrunner.backends.contracts import (
    decode_job_status,
)


def test_pending_publication_requires_terminal_status():
    with pytest.raises(ValueError, match="confirmed native exit"):
        ExecutionStatus(RunState.RUNNING, output_pending=True)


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


def test_direct_batch_runs_in_isolated_python():
    from kkrunner.backends import DirectBackend
    from kkrunner.targets.contracts import Operation
    from tests.transfer_helpers import LoopbackSshTransport

    identities = ["opaque-first", "opaque-last"]
    target = LoopbackSshTransport(isolated=True)
    assert target.call(Operation.for_backend(DirectBackend, "status"), identities) == DirectBackend.status(identities)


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
    {"state": "running", "output_pending": True},
])
def test_native_status_rejects_missing_state_and_client_only_phases(reply):
    with pytest.raises(ValueError):
        decode_job_status(reply)


@pytest.mark.parametrize("name, value", [
    ("return_code", True), ("return_code", "7"), ("error", {}), ("file_error", 0), ("output_pending", 1),
])
def test_native_status_rejects_untyped_fields(name, value):
    with pytest.raises(TypeError, match=name):
        decode_job_status({"state": "finished", name: value})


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


@pytest.mark.parametrize("backend, remote, failure", [
    ("direct", False, None), ("kkrunner", True, None),
    ("psij", False, None), ("slurm", True, None),
    ("direct", True, "transport"), ("slurm", False, "transport"),
    ("psij", True, "unsupported"), ("slurm", False, "unsupported"),
    ("kkrunner", False, "invalid"), ("direct", True, "cardinality"),
    ("psij", False, "missing_state"), ("direct", False, "bad_state"),
])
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
        if failure == "invalid":
            raise ValueError("invalid native identity")
        if failure == "cardinality":
            return []
        if failure == "missing_state":
            return [status_reply(RunState.RUNNING), {}]
        if failure == "bad_state":
            return [status_reply(RunState.RUNNING), {"state": "not-a-state"}]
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
    invalid = {"invalid": "invalid native identity", "cardinality": "cardinality",
               "missing_state": "Invalid backend status reply", "bad_state": "not-a-state"}
    if failure in invalid:
        with pytest.raises(ValueError, match=invalid[failure]):
            status_executions(first, second, first, second)
        assert calls == [identities]
        return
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


@pytest.mark.parametrize("backend, failure", [("direct", "transport"), ("slurm", "invalid")])
def test_refresh_uses_native_status_contract(monkeypatch, tmp_path, backend, failure):
    from kkrunner import ExecutionSpec

    client = execution_configuration(backend)
    if backend == "slurm":
        from tests.test_slurm import handle
        identity = handle("1")
    else:
        identity = "opaque"
    run = native_run(client=client,
        spec=ExecutionSpec.from_declarations(("true",), directory=tmp_path),
        backend_id=identity, initial_status=ExecutionStatus(RunState.RUNNING), detached=True)
    calls = []

    def status(target, operation, identities):
        assert operation.method == "status" and identities == [identity]
        calls.append(identity)
        if failure == "transport":
            raise OSError("disconnected")
        raise ValueError("invalid native identity")

    async def status_async(*args):
        return status(*args)

    monkeypatch.setattr(type(client.target), "call_async" if backend == "slurm" else "call",
                        status_async if backend == "slurm" else status)
    if failure == "transport":
        assert run.refresh() == RunState.UNKNOWN
        assert run.record.message == "Cannot query execution status: disconnected"
        assert run.record.return_code is None and run.record.failure_phase is None
    else:
        with pytest.raises(ValueError, match="invalid native identity"):
            run.refresh()
    assert calls == [identity]


