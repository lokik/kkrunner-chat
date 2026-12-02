"""Backend capabilities belong to immutable configurations, not transport endpoints."""

from tests._helpers import execution_configuration, cancel_execution
from kkrunner.client.backend_execution import recover_submission, status_executions

from kkrunner.targets import Target as TransportTarget

import pytest

from kkrunner.backends import (
    DirectBackend, PsijBackend, SupervisedBackend, SlurmBackend, available_backend_names, backend_class, configured_backend,
)
from kkrunner.backends.contracts import UnsupportedCapability
from kkrunner.targets import LocalTarget, SshTarget
from kkrunner.backends.config import BackendConfig
from kkrunner.targets.contracts import Operation
from kkrunner.targets.implementations.ssh.rpc import operation_command


@pytest.mark.parametrize("kind", ["nonexistent", "process"])
def test_unknown_backend_name_is_rejected(kind):
    with pytest.raises(ValueError, match="Unsupported"):
        backend_class(kind)
    saved = BackendConfig(kind)
    assert not saved.available
    with pytest.raises(ValueError, match="Unsupported"):
        saved.implementation


def test_create_backend_from_name_class_or_config():
    assert available_backend_names() == {"direct", "kkrunner", "psij", "slurm"}
    for name in available_backend_names():
        implementation = backend_class(name)
        assert implementation.name == name
        assert configured_backend(name).implementation is implementation
        assert configured_backend(implementation).implementation is implementation
    assert configured_backend(SupervisedBackend).implementation is SupervisedBackend
    from kkrunner.backends.contracts import Backend
    with pytest.raises(ValueError, match="Unsupported"):
        configured_backend(Backend)
    with pytest.raises(ValueError, match="Unsupported"):
        configured_backend(BackendConfig("unavailable"))
    backend = BackendConfig("psij", {"executor_name": "pbs"})
    assert configured_backend(backend) == backend
    assert dict(backend.options) == {"executor_name": "pbs", "url": None}
    with pytest.raises(TypeError):
        backend.options[0] = ("executor_name", "slurm")
    with pytest.raises(ValueError, match="existing backend configuration"):
        configured_backend(backend, options={"executor_name": "slurm"})
    assert execution_configuration("kkrunner").backend.implementation is SupervisedBackend
    assert execution_configuration("psij", target=SshTarget("example")).backend.implementation is PsijBackend
    with pytest.raises(ValueError, match="Unknown"):
        configured_backend(PsijBackend, options={"executor": "pbs"})


@pytest.mark.parametrize("kind", sorted(available_backend_names()))
def test_backend_operation_commands_compile(kind):
    backend = backend_class(kind)
    methods = ["status"]
    if kind != "slurm":
        methods.append("stream" if kind == "direct" else "follow")
    for method in methods:
        operation = Operation.for_backend(backend, method)
        options = {} if method == "status" else {"live": True}
        command = operation_command(operation, **options)
        assert command[:-1] == (("python3", "-c") if method == "status" else ("python3", "-u", "-c"))
        compile(command[-1], "<SSH backend operation>", "exec")


@pytest.mark.parametrize("backend", (DirectBackend, SupervisedBackend, PsijBackend, SlurmBackend))
def test_backend_rejects_unknown_options(backend):
    with pytest.raises(ValueError, match="Unknown .* backend options"):
        BackendConfig(backend.name, {"unexpected": True})


@pytest.mark.parametrize("kind,key", [
    ("psij", "executor_name"), ("psij", "url"), ("slurm", "cluster"),
])
@pytest.mark.parametrize("value", [[], {}, float("nan"), 42])
def test_backend_options_reject_non_string_values(kind, key, value):
    with pytest.raises(ValueError):
        BackendConfig(kind, {key: value})


@pytest.mark.parametrize("backend", (DirectBackend, PsijBackend, SlurmBackend))
def test_backends_without_receipts_do_not_invoke_acknowledgements(backend, monkeypatch, tmp_path):
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
    from kkrunner.runs.files import acknowledge_receipts
    from types import SimpleNamespace

    client = execution_configuration(backend, target=SshTarget("invalid.invalid"))
    execution = ExecutionMetadata(client.target, WorkingDirectory(tmp_path), backend=client.backend,
                                  backend_id="accepted", submission_key="submission")

    def unexpected(*args, **kwargs):
        pytest.fail("no receipt to acknowledge")

    monkeypatch.setattr(type(client.target), "call", unexpected)
    monkeypatch.setattr(type(client.target), "call_async", unexpected)
    from kkrunner import RunState, RunFileState
    record = SimpleNamespace(execution=execution, state=RunState.FINISHED,
                             file_state=RunFileState.DONE, file_failure_phase=None)
    assert acknowledge_receipts(record, submission=True, result=True) is False


@pytest.mark.parametrize("options", ({"executor_name": ""}, {"url": ""}))
def test_saved_psij_options_are_validated(options):
    with pytest.raises(ValueError, match="nonempty"):
        BackendConfig("psij", options)


@pytest.mark.parametrize("identity,exception,message", [
    ("direct:session:opaque-session", NotImplementedError, "persistent PID"),
    ("direct:ps:42:time:42", NotImplementedError, "persistent PID"),
    ("direct:linux:0:42:00000000-0000-0000-0000-000000000000", ValueError, "Invalid direct process reference"),
    ("direct:linux:42:bad:00000000-0000-0000-0000-000000000000", ValueError, "Invalid direct process reference"),
    ("direct:linux:42:137:bad", ValueError, "Invalid direct process reference"),
])
def test_direct_cancel_reference_check_agrees_with_native_validation(identity, exception, message):
    config = BackendConfig("direct")
    assert config.cancel_unavailable_reason(identity)
    with pytest.raises(exception, match=message):
        DirectBackend.cancel(identity)


def test_reference_eligibility_requires_no_backend_instance_or_target_io(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Reference eligibility must not instantiate a backend")

    from kkrunner.backends.contracts import Backend
    monkeypatch.setattr(Backend, "__new__", forbidden)
    direct = BackendConfig("direct")
    native = "direct:linux:42:137:00000000-0000-0000-0000-000000000000"
    assert direct.cancel_unavailable_reason(native) is None
    assert direct.reattach_unavailable_reason(native)
    assert not hasattr(DirectBackend, "recover")
    assert direct.reattach_unavailable_reason(
        "opaque-session", stream_paths=(None, "/work/stderr"),
    ) is None
    managed = BackendConfig("psij", {"executor_name": "slurm"})
    assert managed.reattach_unavailable_reason("opaque-id") is None
    assert managed.cancel_unavailable_reason(None)
    assert BackendConfig("unavailable").cancel_unavailable_reason("id")


@pytest.mark.parametrize("backend_type", [DirectBackend, SupervisedBackend, PsijBackend, SlurmBackend])
@pytest.mark.parametrize("unsupported", [False, True])
def test_native_cancellation_uses_caller_without_observer(monkeypatch, tmp_path, backend_type, unsupported):
    from threading import get_ident
    from kkrunner import Run
    from kkrunner.execution import RunState
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory

    client = execution_configuration(backend_type)
    execution = ExecutionMetadata(client.target, WorkingDirectory(tmp_path), backend=client.backend, backend_id="native-id")
    caller, calls = get_ident(), []

    def cancel(identity):
        assert get_ident() == caller and identity == "native-id"
        calls.append(identity)
        if unsupported:
            raise NotImplementedError("native cancellation unavailable")
        return {"state": "cancelled"}

    def unexpected(*args, **kwargs):
        pytest.fail("Synchronous cancellation needs neither Run nor a client loop")

    monkeypatch.setattr(Run, "__init__", unexpected)
    monkeypatch.setattr("kkrunner.client.backend_execution.run_on_client_loop_sync", unexpected)
    monkeypatch.setattr(backend_type, "cancel", staticmethod(cancel))
    if unsupported:
        with pytest.raises(UnsupportedCapability, match="native cancellation unavailable"):
            cancel_execution(execution)
    else:
        assert cancel_execution(execution).state is RunState.CANCELLED
    assert calls == ["native-id"]


@pytest.mark.parametrize("kind, supported, remote", [
    ("direct", False, False), ("psij", False, False), ("psij", False, True),
    ("kkrunner", True, False), ("kkrunner", True, True), ("slurm", True, False),
])
def test_submission_recovery_dispatch_uses_native_operation(kind, supported, remote, monkeypatch):
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory

    client = execution_configuration(kind, target=SshTarget("invalid.invalid") if remote else None)
    metadata = ExecutionMetadata(client.target, WorkingDirectory("."), backend=client.backend,
                                 submission_key="key")
    calls = []

    from threading import get_ident
    caller = get_ident()

    def invoke(target, operation, key, options, *, submitted_at):
        assert get_ident() == caller
        assert target == client.target and operation.backend is client.backend.implementation
        calls.append((operation.method, key, options, submitted_at))
        return {"remote_id": "recovered"}

    monkeypatch.setattr(type(client.target), "call", invoke)
    monkeypatch.setattr(type(client.target), "resolve_path",
                        lambda *a, **k: pytest.fail("Recovery uses committed execution metadata"))
    if supported:
        assert recover_submission(metadata, submitted_at="now") == {
            "remote_id": "recovered",
        }
        assert calls == [("recover", "key", dict(client.backend.options), "now")]
    else:
        with pytest.raises(UnsupportedCapability, match="no submission recovery"):
            recover_submission(metadata)
        assert not calls
