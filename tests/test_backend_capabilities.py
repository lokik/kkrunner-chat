"""Backend capabilities belong to immutable configurations, not transport endpoints."""

import asyncio

import pytest

from kkrunner.backends import (
    DirectBackend, PsijBackend, SupervisedBackend, SlurmBackend, backend_class, configured_backend,
)
from kkrunner.backends.contracts import BackendCapability, UnsupportedCapability
from kkrunner.client import ExecutionClient, LocalTarget, SshTarget
from kkrunner.backends.config import BackendConfig
from kkrunner.targets.contracts import Operation
from kkrunner.targets.implementations.ssh.rpc import operation_command


MANAGED = frozenset({BackendCapability.REATTACH,
                     BackendCapability.CANCEL, BackendCapability.INDEPENDENT_OUTCOME})


def test_capabilities_are_immutable_and_backend_specific():
    assert BackendConfig("direct").supports == frozenset({BackendCapability.CANCEL, BackendCapability.REATTACH, BackendCapability.FLEXIBLE_DETACHMENT})
    assert BackendConfig("kkrunner").supports == MANAGED | {BackendCapability.FLEXIBLE_DETACHMENT}
    assert BackendConfig("slurm").supports == MANAGED
    assert BackendConfig("psij").supports == MANAGED
    assert BackendConfig("psij", {"executor_name": "SLURM"}).supports == MANAGED
    for name in ("pbs", "local", "flux"):
        assert BackendConfig("psij", {"executor_name": name}).supports == MANAGED
    assert BackendConfig("psij", {"executor_name": "slurm", "url": "ssh://scheduler"}).supports is PsijBackend.supports
    assert BackendConfig("psij", {"executor_name": "pbs"}).supports is PsijBackend.supports
    assert not BackendConfig("unavailable").supports


def test_backend_owns_its_options_without_a_second_endpoint_copy():
    backend = BackendConfig("psij", {"executor_name": "pbs"})
    for endpoint in (
        ExecutionClient(backend),
        ExecutionClient(backend, target=SshTarget("example.org")),
    ):
        assert endpoint.backend is backend
        assert not hasattr(endpoint, "backend_options")
        assert not hasattr(endpoint, "supports_reattachment")
        assert not hasattr(endpoint, "requires_backend_identity")
        assert endpoint.backend.supports == MANAGED
        assert dict(endpoint.backend.options) == {"executor_name": "pbs", "url": None}
    assert not hasattr(ExecutionClient, "supports_reattachment")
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
    assert ExecutionClient("kkrunner").backend.implementation is SupervisedBackend
    assert ExecutionClient("psij", target=SshTarget("example")).backend.implementation is PsijBackend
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
        ExecutionClient(backend) if location == "local"
        else ExecutionClient(backend, target=SshTarget("example.org"))
    )
    transport_config = endpoint.target.to_dict()
    backend_config = endpoint.backend
    restored = ExecutionClient.from_config(transport_config, backend_config)
    assert restored.backend.implementation is PsijBackend
    assert restored.backend is backend
    assert dict(restored.backend.options) == dict(backend.options)
    assert restored.target.to_dict() == transport_config
    assert restored.backend == backend_config
    assert hasattr(restored.backend.implementation, "recover") is recover
    assert backend_config == BackendConfig(backend_config.name, backend_config.options)
    assert backend_config.supports == backend.supports


@pytest.mark.parametrize("location", ("local", "ssh"))
def test_unsupported_recovery_is_rejected_before_transport_use(location):
    backend = BackendConfig("psij", {"executor_name": "pbs"})
    endpoint = (
        ExecutionClient(backend) if location == "local"
        else ExecutionClient(backend, target=SshTarget("invalid.invalid"))
    )
    with pytest.raises(UnsupportedCapability):
        asyncio.run(endpoint.recover_submission_async(object()))


def test_package_layout_and_ssh_operation_are_class_based():
    for kind in ("direct", "kkrunner", "psij", "slurm"):
        backend_type = backend_class(kind)
        assert backend_type.__module__.endswith(".backend")
        assert any(isinstance(value, staticmethod) for value in vars(backend_type).values())
        method = {"direct": "stream", "slurm": "status"}.get(kind, "follow")
        operation = Operation.for_backend(backend_type, method)
        command = operation_command(operation, framed={"direct": "execute", "slurm": None}.get(kind, "follow"))
        assert "-c" in command
        compile(command[-1], "<SSH backend operation>", "exec")


def test_ssh_dispatch_uses_class_and_request_uses_backend_config_options():
    backend = BackendConfig("psij", {"executor_name": "pbs"})
    local = ExecutionClient(backend)
    ssh = ExecutionClient(backend, target=SshTarget("example.org"))
    assert Operation.for_backend(local.backend.implementation, "status").backend is PsijBackend
    assert Operation.for_backend(ssh.backend.implementation, "status").backend is PsijBackend
    from kkrunner.client.backend_execution import ExecutionBinding

    class Target:
        async def call(self, operation, request):
            assert operation.method == "submit"
            assert operation.backend is PsijBackend
            assert request["backend_options"] == {"executor_name": "pbs", "url": None}
            assert request["submission_key"] == "id"
            return {"remote_id": "accepted", "state": "running"}

    binding = ExecutionBinding(ssh.backend, Target())
    identity, _ = asyncio.run(binding.submit(
        {"submission_key": "id"}, lambda *_: None, detached=True,
        follow_options={}, submit_only=True,
    ))
    assert identity == "accepted"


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

    expected = backend.supports
    monkeypatch.setattr(backend, "__new__", unexpected)
    config = BackendConfig(backend.name)
    assert dict(config.options) == backend.validate_options()
    assert config.supports is expected
    assert ExecutionClient(config).backend is config


@pytest.mark.parametrize("backend", (DirectBackend, PsijBackend, SlurmBackend))
def test_backends_without_receipts_do_not_invoke_acknowledgements(backend, monkeypatch, tmp_path):
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
    from kkrunner.runs.files import acknowledge_receipts
    from types import SimpleNamespace

    client = ExecutionClient(backend, target=SshTarget("invalid.invalid"))
    execution = ExecutionMetadata(client.target, WorkingDirectory(tmp_path), backend=client.backend,
                                  backend_id="accepted", submission_key="submission")

    def unexpected(*args, **kwargs):
        pytest.fail("no receipt to acknowledge")

    monkeypatch.setattr(client, "_invoke", unexpected)
    assert asyncio.run(client.acknowledge_async(execution)) is False
    assert asyncio.run(client.acknowledge_submission_async(execution)) is False
    assert asyncio.run(acknowledge_receipts(
        SimpleNamespace(execution=execution), submission=True, result=True, client_for=unexpected,
    )) is False


@pytest.mark.parametrize("options", ({"executor_name": ""}, {"url": ""}))
def test_saved_psij_options_are_validated(options):
    with pytest.raises(ValueError, match="nonempty"):
        BackendConfig("psij", options)


@pytest.mark.parametrize("identity,exception", [
    ("opaque-session", NotImplementedError),
    ("ps:42:time:42", NotImplementedError),
    ("direct:0:42:00000000-0000-0000-0000-000000000000", ValueError),
    ("direct:42:bad:00000000-0000-0000-0000-000000000000", ValueError),
    ("direct:42:137:bad", ValueError),
])
def test_direct_cancel_reference_check_agrees_with_native_validation(identity, exception):
    config = BackendConfig("direct")
    assert config.reference_unavailable_reason(BackendCapability.CANCEL, identity)
    with pytest.raises(exception):
        DirectBackend.cancel(identity)


def test_reference_eligibility_requires_no_backend_instance_or_target_io(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Reference eligibility must not instantiate a backend")

    from kkrunner.backends.contracts import Backend
    monkeypatch.setattr(Backend, "__new__", forbidden)
    direct = BackendConfig("direct")
    native = "direct:42:137:00000000-0000-0000-0000-000000000000"
    assert direct.reference_unavailable_reason(BackendCapability.CANCEL, native) is None
    assert direct.reference_unavailable_reason(BackendCapability.REATTACH, native)
    assert direct.reference_unavailable_reason(
        BackendCapability.REATTACH, "opaque-session", stream_paths=(None, "/work/stderr"),
    ) is None
    managed = BackendConfig("psij", {"executor_name": "slurm"})
    assert managed.reference_unavailable_reason(BackendCapability.REATTACH, "opaque-id") is None
    assert managed.reference_unavailable_reason(BackendCapability.CANCEL, None)
    assert BackendConfig("unavailable").reference_unavailable_reason(BackendCapability.CANCEL, "id")


@pytest.mark.parametrize("backend_type", [DirectBackend, SupervisedBackend, PsijBackend, SlurmBackend])
@pytest.mark.parametrize("unsupported", [False, True])
def test_native_cancellation_needs_no_observation_binding(monkeypatch, tmp_path, backend_type, unsupported):
    from kkrunner.backends.contracts import UnsupportedCapability
    from kkrunner.execution import RunState
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
    from kkrunner.backends.support.messages import status_reply

    client = ExecutionClient(backend_type)
    execution = ExecutionMetadata(
        target=client.target, backend=client.backend,
        directory=WorkingDirectory(tmp_path), backend_id="native-id",
    )
    calls = []

    async def cancel(target, operation, identity):
        assert operation == Operation.for_backend(backend_type, "cancel")
        calls.append(identity)
        if unsupported:
            raise NotImplementedError("native cancellation unavailable")
        return status_reply(RunState.RUNNING)

    monkeypatch.setattr(LocalTarget, "call", cancel)
    from kkrunner.client.backend_execution import ExecutionBinding
    monkeypatch.setattr(ExecutionBinding, "__init__",
                        lambda *args, **kwargs: pytest.fail("No observer is needed"))
    if unsupported:
        with pytest.raises(UnsupportedCapability, match="native cancellation unavailable"):
            client.cancel(execution)
    else:
        assert client.cancel(execution).state is RunState.RUNNING
    assert calls == ["native-id"]


@pytest.mark.parametrize("kind, supported", [
    ("direct", False), ("psij", False), ("kkrunner", True), ("slurm", True),
])
def test_submission_recovery_dispatch_uses_native_operation(kind, supported):
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory

    client = ExecutionClient(kind)
    metadata = ExecutionMetadata(client.target, WorkingDirectory("."), backend=client.backend,
                                 submission_key="key")
    calls = []

    async def invoke(name, key, options, *, submitted_at):
        calls.append((name, key, options, submitted_at))
        return {"remote_id": "recovered"}

    client._invoke = invoke
    if supported:
        assert asyncio.run(client.recover_submission_async(metadata, submitted_at="now")) == {
            "remote_id": "recovered",
        }
        assert calls == [("recover", "key", dict(client.backend.options), "now")]
    else:
        with pytest.raises(UnsupportedCapability, match="no submission recovery"):
            asyncio.run(client.recover_submission_async(metadata))
        assert not calls
