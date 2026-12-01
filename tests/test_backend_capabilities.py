"""Backend capabilities belong to immutable configurations, not transport endpoints."""

from tests._helpers import restored_configuration, execution_configuration, cancel_execution
from kkrunner.client.backend_execution import recover_submission, acknowledge_native

from kkrunner.targets import Target as TransportTarget

import pytest

from kkrunner.backends import (
    DirectBackend, PsijBackend, SupervisedBackend, SlurmBackend, backend_class, configured_backend,
)
from kkrunner.backends.contracts import UnsupportedCapability
from kkrunner.targets import LocalTarget, SshTarget
from kkrunner.backends.config import BackendConfig
from kkrunner.targets.contracts import Operation
from kkrunner.targets.implementations.ssh.rpc import operation_command


@pytest.mark.parametrize("kind, independent, flexible", [
    ("direct", False, True),
    ("kkrunner", True, True),
    ("psij", True, False),
    ("slurm", True, False),
])
def test_backend_execution_guarantees(kind, independent, flexible):
    backend = BackendConfig(kind).implementation
    assert backend.independent_outcome is independent
    assert backend.flexible_detachment is flexible
    assert not hasattr(backend, "supports")


def test_backend_owns_its_options_without_a_second_endpoint_copy():
    backend = BackendConfig("psij", {"executor_name": "pbs"})
    for endpoint in (
        execution_configuration(backend),
        execution_configuration(backend, target=SshTarget("example.org")),
    ):
        assert endpoint.backend is backend
        assert not hasattr(endpoint, "backend_options")
        assert not hasattr(endpoint, "supports_reattachment")
        assert not hasattr(endpoint, "requires_backend_identity")
        assert endpoint.backend.implementation is PsijBackend
        assert dict(endpoint.backend.options) == {"executor_name": "pbs", "url": None}
    with pytest.raises(TypeError):
        backend.options[0] = ("executor_name", "slurm")
    with pytest.raises(ValueError, match="existing backend configuration"):
        configured_backend(backend, options={"executor_name": "slurm"})


def test_create_backend_from_name_class_or_config():
    assert configured_backend("direct").implementation is DirectBackend
    assert configured_backend(SupervisedBackend).implementation is SupervisedBackend
    from kkrunner.backends.contracts import Backend
    with pytest.raises(ValueError, match="Unsupported"):
        configured_backend(Backend)
    with pytest.raises(ValueError, match="Unsupported"):
        configured_backend(BackendConfig("unavailable"))
    backend = BackendConfig("psij", {"executor_name": "pbs"})
    assert configured_backend(backend) is backend
    assert execution_configuration("kkrunner").backend.implementation is SupervisedBackend
    assert execution_configuration("psij", target=SshTarget("example")).backend.implementation is PsijBackend
    with pytest.raises(ValueError, match="Unknown"):
        configured_backend(PsijBackend, options={"executor": "pbs"})


@pytest.mark.parametrize("location", ("local", "ssh"))
@pytest.mark.parametrize("executor_name,url,recover", (
    ("slurm", None, False), ("SLURM", None, False), ("pbs", None, False),
    ("slurm", "remote://pbs", False),
))
def test_configuration_roundtrip_preserves_capabilities(location, executor_name, url, recover):
    backend = BackendConfig("psij", {"executor_name": executor_name, "url": url})
    endpoint = (
        execution_configuration(backend) if location == "local"
        else execution_configuration(backend, target=SshTarget("example.org"))
    )
    transport_config = endpoint.target.to_dict()
    backend_config = endpoint.backend
    restored = restored_configuration(transport_config, backend_config)
    assert restored.backend.implementation is PsijBackend
    assert restored.backend is backend
    assert dict(restored.backend.options) == dict(backend.options)
    assert restored.target.to_dict() == transport_config
    assert restored.backend == backend_config
    assert hasattr(restored.backend.implementation, "recover") is recover
    assert backend_config == BackendConfig(backend_config.name, backend_config.options)


@pytest.mark.parametrize("location", ("local", "ssh"))
def test_unsupported_recovery_is_rejected_before_transport_use(location):
    backend = BackendConfig("psij", {"executor_name": "pbs"})
    endpoint = (
        execution_configuration(backend) if location == "local"
        else execution_configuration(backend, target=SshTarget("invalid.invalid"))
    )
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
    metadata = ExecutionMetadata(endpoint.target, WorkingDirectory("."), backend=endpoint.backend,
                                 submission_key="key")
    with pytest.raises(UnsupportedCapability):
        recover_submission(metadata)


def test_backend_operation_commands_compile():
    for kind in ("direct", "kkrunner", "psij", "slurm"):
        backend_type = backend_class(kind)
        method = {"direct": "stream", "slurm": "status"}.get(kind, "follow")
        operation = Operation.for_backend(backend_type, method)
        command = operation_command(operation, submitting=None if kind == "slurm" else kind == "direct")
        assert "-c" in command
        compile(command[-1], "<SSH backend operation>", "exec")


def test_ssh_dispatch_uses_class_and_request_uses_backend_config_options():
    backend = BackendConfig("psij", {"executor_name": "pbs"})
    local = execution_configuration(backend)
    ssh = execution_configuration(backend, target=SshTarget("example.org"))
    assert Operation.for_backend(local.backend.implementation, "status").backend is PsijBackend
    assert Operation.for_backend(ssh.backend.implementation, "status").backend is PsijBackend
    from tests._helpers import native_call_run

    class Target(TransportTarget):
        def call(self, operation, request):
            assert operation.method == "submit"
            assert operation.backend is PsijBackend
            assert request["backend_options"] == {"executor_name": "pbs", "url": None}
            assert request["submission_key"] == "id"
            return {"remote_id": "accepted", "state": "running"}

    binding = native_call_run(ssh.backend, Target(), submission_key="id")
    identity, status, interrupted = binding._submit_native(
        {"submission_key": "stale"}, lambda *_: None, detached=True,
        follow_options={}, submit_only=True,
    )
    assert identity == "accepted"
    assert status.state.value == "running"
    assert interrupted is None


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


def test_psij_configuration_validates_options():
    with pytest.raises(ValueError, match="nonempty"):
        BackendConfig("psij", {"executor_name": ""})
    with pytest.raises(ValueError, match="nonempty"):
        BackendConfig("psij", {"url": ""})


@pytest.mark.parametrize("backend", (DirectBackend, SupervisedBackend, PsijBackend, SlurmBackend))
def test_backend_configuration_does_not_construct_backend(backend, monkeypatch):
    with pytest.raises(TypeError, match="static"):
        backend()
    def unexpected(*args, **kwargs):
        pytest.fail("configuration must not construct a backend")

    monkeypatch.setattr(backend, "__new__", unexpected)
    config = BackendConfig(backend.name)
    assert dict(config.options) == backend.validate_options()
    assert config.implementation is backend
    assert execution_configuration(config).backend is config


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
    assert acknowledge_native(execution, "acknowledge") is False
    assert acknowledge_native(execution, "acknowledge_submission") is False
    from kkrunner import RunState, RunFileState
    record = SimpleNamespace(execution=execution, state=RunState.FINISHED,
                             file_state=RunFileState.DONE, file_failure_phase=None)
    assert acknowledge_receipts(record, submission=True, result=True) is False


@pytest.mark.parametrize("options", ({"executor_name": ""}, {"url": ""}))
def test_saved_psij_options_are_validated(options):
    with pytest.raises(ValueError, match="nonempty"):
        BackendConfig("psij", options)


@pytest.mark.parametrize("identity,exception,message", [
    ("opaque-session", NotImplementedError, "persistent PID"),
    ("ps:42:time:42", NotImplementedError, "persistent PID"),
    ("direct:0:42:00000000-0000-0000-0000-000000000000", ValueError, "Invalid direct process reference"),
    ("direct:42:bad:00000000-0000-0000-0000-000000000000", ValueError, "Invalid direct process reference"),
    ("direct:42:137:bad", ValueError, "Invalid direct process reference"),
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
    native = "direct:42:137:00000000-0000-0000-0000-000000000000"
    assert direct.cancel_unavailable_reason(native) is None
    assert direct.reattach_unavailable_reason(native)
    assert direct.reattach_unavailable_reason(
        "opaque-session", stream_paths=(None, "/work/stderr"),
    ) is None
    managed = BackendConfig("psij", {"executor_name": "slurm"})
    assert managed.reattach_unavailable_reason("opaque-id") is None
    assert managed.cancel_unavailable_reason(None)
    assert BackendConfig("unavailable").cancel_unavailable_reason("id")


@pytest.mark.parametrize("backend_type", [DirectBackend, SupervisedBackend, PsijBackend, SlurmBackend])
@pytest.mark.parametrize("unsupported", [False, True])
def test_native_cancellation_needs_no_observation_binding(monkeypatch, tmp_path, backend_type, unsupported):
    from kkrunner.backends.contracts import UnsupportedCapability
    from kkrunner.execution import RunState
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
    from kkrunner.backends.support.messages import status_reply

    client = execution_configuration(backend_type)
    execution = ExecutionMetadata(
        target=client.target, backend=client.backend,
        directory=WorkingDirectory(tmp_path), backend_id="native-id",
    )
    calls = []

    def cancel(identity):
        calls.append(identity)
        if unsupported:
            raise NotImplementedError("native cancellation unavailable")
        return status_reply(RunState.RUNNING)

    monkeypatch.setattr(backend_type, "cancel", staticmethod(cancel))
    from kkrunner import Run
    monkeypatch.setattr(Run, "__init__", lambda *args, **kwargs: pytest.fail("No observer is needed"))
    if unsupported:
        with pytest.raises(UnsupportedCapability, match="native cancellation unavailable"):
            cancel_execution(execution)
    else:
        assert cancel_execution(execution).state is RunState.RUNNING
    assert calls == ["native-id"]


@pytest.mark.parametrize("kind, supported", [
    ("direct", False), ("psij", False), ("kkrunner", True), ("slurm", True),
])
def test_submission_recovery_dispatch_uses_native_operation(kind, supported, monkeypatch):
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory

    client = execution_configuration(kind)
    metadata = ExecutionMetadata(client.target, WorkingDirectory("."), backend=client.backend,
                                 submission_key="key")
    calls = []

    from threading import get_ident
    caller = get_ident()

    def invoke(target, operation, key, options, *, submitted_at):
        assert get_ident() == caller
        calls.append((operation.method, key, options, submitted_at))
        return {"remote_id": "recovered"}

    monkeypatch.setattr(type(client.target), "call", invoke)
    if supported:
        assert recover_submission(metadata, submitted_at="now") == {
            "remote_id": "recovered",
        }
        assert calls == [("recover", "key", dict(client.backend.options), "now")]
    else:
        with pytest.raises(UnsupportedCapability, match="no submission recovery"):
            recover_submission(metadata)
        assert not calls
