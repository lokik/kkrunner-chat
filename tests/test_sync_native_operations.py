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


def test_empty_binding_close_does_not_enter_client_loop(monkeypatch):
    from kkrunner.client.backend_execution import ExecutionBinding

    client = ExecutionClient(DirectBackend)
    binding = ExecutionBinding(client.backend, client.target)

    def unexpected_loop(*args, **kwargs):
        pytest.fail("No invocation needs to be closed")

    monkeypatch.setattr("kkrunner.client.backend_execution.wait_on_client_loop", unexpected_loop)
    assert binding.close() == (None, None)
    assert binding.close() == (None, None)


def test_live_binding_close_preserves_native_error_and_deferred_interrupt(monkeypatch):
    from kkrunner.client import backend_execution

    client = ExecutionClient(DirectBackend)
    binding = backend_execution.ExecutionBinding(client.backend, client.target)
    caller = get_ident()
    calls = []
    error = OSError("native close failed")
    interrupt = KeyboardInterrupt("requester interrupted")
    original_wait = backend_execution.wait_on_client_loop

    class Call:
        async def close(self):
            assert get_ident() != caller
            calls.append("close")
            raise error

    binding._call = Call()

    def wait(*args, **kwargs):
        assert kwargs["cancel_on_interrupt"] is False
        value, native_error, interrupted = original_wait(*args, **kwargs)
        assert value is None and native_error is error and interrupted is None
        return value, native_error, interrupt

    monkeypatch.setattr(backend_execution, "wait_on_client_loop", wait)
    assert binding.close() == (error, interrupt)
    assert binding.close() == (None, None)
    assert calls == ["close"]
