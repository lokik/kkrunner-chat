"""Native synchronous operations do not start an asyncio service."""

from threading import get_ident
from types import SimpleNamespace

import pytest

from kkrunner.backends import DirectBackend, PsijBackend, SupervisedBackend, SlurmBackend
from kkrunner.client import ExecutionClient
from kkrunner.execution import RunState


@pytest.mark.parametrize("backend", [DirectBackend, PsijBackend, SupervisedBackend])
def test_local_status_uses_caller_thread(monkeypatch, backend):
    client = ExecutionClient(backend)
    execution = SimpleNamespace(target=client.target, backend=client.backend, backend_id="job")
    caller = get_ident()

    def status(identities):
        assert get_ident() == caller
        assert identities == ["job"]
        return [{"state": "running"}]

    def unexpected_loop(*args, **kwargs):
        pytest.fail("A local native status query must not start a client loop")

    monkeypatch.setattr(backend, "status", staticmethod(status))
    monkeypatch.setattr("kkrunner.client.backend_execution.run_on_client_loop_sync", unexpected_loop)
    assert client.status() == ()
    first, second = client.status(execution, execution)
    assert first is second and first.state is RunState.RUNNING


@pytest.mark.parametrize("backend", [DirectBackend, PsijBackend, SupervisedBackend, SlurmBackend])
def test_local_cancel_uses_caller_thread(monkeypatch, backend):
    client = ExecutionClient(backend)
    execution = SimpleNamespace(target=client.target, backend=client.backend, backend_id="job")
    caller = get_ident()

    def cancel(identity):
        assert get_ident() == caller and identity == "job"
        return {"state": "cancelled"}

    def unexpected_loop(*args, **kwargs):
        pytest.fail("A local native cancellation must not start a client loop")

    monkeypatch.setattr(backend, "cancel", staticmethod(cancel))
    monkeypatch.setattr("kkrunner.client.backend_execution.run_on_client_loop_sync", unexpected_loop)
    assert client.cancel(execution).state is RunState.CANCELLED
