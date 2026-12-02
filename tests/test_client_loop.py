"""Shared internal asyncio loop across callers and cancellation boundaries."""

from tests._helpers import execution_configuration
from kkrunner.client.backend_execution import status_executions

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from threading import Barrier, Event

import pytest

from kkrunner.support.client_loop import run_on_client_loop_sync


def test_client_loop_is_reused_across_caller_threads():
    barrier = Barrier(2)
    value = ContextVar("value")

    async def inspect():
        return asyncio.get_running_loop(), value.get()

    def call(number):
        value.set(number)
        barrier.wait(timeout=5)
        return run_on_client_loop_sync(inspect)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = [pool.submit(call, n) for n in (1, 2)]
        a, b = first.result(timeout=5), second.result(timeout=5)
    assert a[0] is b[0]
    assert (a[1], b[1]) == (1, 2)


@pytest.mark.parametrize("stage", ["cancel", "drain", "reply", "error"])
def test_caller_interruption_preserves_actual_native_completion(monkeypatch, stage):
    from concurrent.futures import Future
    from kkrunner.support import client_loop

    entered, release, cleaned = Event(), Event(), Event()
    failure = OSError("native rejection")
    interrupt = KeyboardInterrupt("caller interrupted")

    class InterruptedFuture(Future):
        interrupted = False

        def result(self, timeout=None):
            if self.interrupted:
                return super().result(timeout)
            self.interrupted = True
            if stage in ("reply", "error"):
                super().result(timeout)
            else:
                assert entered.wait(5)
                if stage == "drain":
                    release.set()
            raise interrupt

    async def work():
        entered.set()
        try:
            if stage == "cancel":
                await asyncio.Event().wait()
            if stage == "drain":
                assert await asyncio.to_thread(release.wait, 5)
            if stage == "error":
                raise failure
            return "confirmed"
        finally:
            await asyncio.sleep(0)
            cleaned.set()

    monkeypatch.setattr(client_loop, "Future", InterruptedFuture)
    if stage == "drain":
        submit = client_loop._submit

        def uncancellable(*args):
            future, _ = submit(*args)
            return future, lambda: pytest.fail("Cleanup must not be cancelled by its waiter")

        monkeypatch.setattr(client_loop, "_submit", uncancellable)
    value, error, interrupted = client_loop.wait_on_client_loop(work, cancel_on_interrupt=stage != "drain")
    assert interrupted is interrupt
    assert cleaned.is_set()
    if stage == "cancel":
        assert isinstance(error, asyncio.CancelledError)
        assert value is None
    elif stage == "error":
        assert error is failure and value is None
    else:
        assert value == "confirmed" and error is None


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit, asyncio.CancelledError])
def test_native_base_exception_is_not_a_caller_interrupt(error_type):
    from kkrunner.support.client_loop import wait_on_client_loop

    failure = error_type("native error")

    async def inspect():
        return asyncio.get_running_loop()

    loop = run_on_client_loop_sync(inspect)

    async def work():
        raise failure

    value, error, interrupted = wait_on_client_loop(work)
    assert value is None
    assert error is failure
    assert interrupted is None
    assert run_on_client_loop_sync(inspect) is loop


def test_nested_synchronous_client_loop_call_is_rejected():
    from kkrunner.support.client_loop import run_on_client_loop_sync

    async def inner():
        return None

    async def work():
        with pytest.raises(RuntimeError, match="Blocking KKRunner operations cannot run on the client loop"):
            run_on_client_loop_sync(inner)

    run_on_client_loop_sync(work)


def test_remote_cleanup_uses_caller_thread(monkeypatch, tmp_path):

    from kkrunner.client.file_access import inspect_remote_files, delete_remote_files
    from kkrunner.files.manifest import FileEntry, FileManifest, OutputFiles
    from kkrunner.files.queries import remote_file_cleanup
    from threading import get_ident
    from types import SimpleNamespace
    client = execution_configuration(target="example")
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
    execution = ExecutionMetadata(client.target, WorkingDirectory(tmp_path), backend=client.backend, backend_id="job")
    path = tmp_path / "output"
    path.write_text("result")
    remote = str(path)
    record = SimpleNamespace(execution=execution, files=FileManifest(
        outputs=OutputFiles(declarations=(FileEntry(remote_path=remote),))))
    caller = get_ident()
    timeouts = []

    def call(target, operation, argument, **kwargs):
        assert get_ident() == caller
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        assert operation.resolve() is remote_file_cleanup
        assert argument == (remote,)
        assert kwargs["kinds"] == {remote: "file"}
        timeouts.append(kwargs.pop("rpc_timeout"))
        return operation.resolve()(argument, **kwargs)

    monkeypatch.setattr(type(client.target), "call", call)
    monkeypatch.setattr(type(client.target), "call_async",
                        lambda *a, **k: pytest.fail("Standalone RPC must not enter the loop"))
    preview, = inspect_remote_files(record, [remote])
    assert preview["status"] == "ok"
    expected = {remote: {key: preview[key] for key in (
        "kind", "mtime_ns", "size", "device", "inode", "contents",
    )}}
    deleted, = delete_remote_files(record, expected)
    assert deleted["status"] == "deleted"
    assert not path.exists()
    assert timeouts == [15, 45]


def test_only_process_owning_cancellation_uses_shared_loop(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import get_ident
    from kkrunner.backends import DirectBackend

    from tests._helpers import native_call_run
    from kkrunner.execution import RunState

    client = execution_configuration(DirectBackend)
    live = native_call_run(client.backend, client.target, backend_id="live")
    independent = native_call_run(client.backend, client.target, backend_id="job", detached=True)
    execution = independent.record.execution
    loops, calls = [], []
    entered, release = Event(), Event()
    caller = get_ident()

    class Call:
        async def cancel(self):
            loops.append(asyncio.get_running_loop())
            entered.set()
            assert await asyncio.to_thread(release.wait, 5)

    live._call = Call()

    def call(target, operation, value):
        assert get_ident() == caller
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        calls.append((operation.method, value))
        if operation.method == "status":
            return [{"state": "finished"}]
        assert operation.method == "cancel"
        return {"state": "cancelled"}

    monkeypatch.setattr(type(client.target), "call", call)
    monkeypatch.setattr(type(client.target), "call_async",
                        lambda *a, **k: pytest.fail("Independent RPC must not enter the loop"))

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(live._cancel_native, live.record)
        try:
            assert entered.wait(5)
            assert status_executions(execution)[0].state is RunState.FINISHED
            status, error, interrupted = independent._cancel_native(independent.record)
            assert status.state is RunState.CANCELLED
            assert error is interrupted is None
            assert not pending.done()
        finally:
            release.set()
        assert pending.result(timeout=5) == (None, None, None)

    async def loop():
        return asyncio.get_running_loop()

    assert loops == [run_on_client_loop_sync(loop)]
    assert calls == [("status", ["job"]), ("cancel", "job")]


def test_standalone_submission_and_idle_subscription_do_not_start_loop(monkeypatch, tmp_path):
    from kkrunner.backends import configured_backend
    from kkrunner.support import client_loop
    from kkrunner.execution import RunState
    from tests._helpers import native_run, drive_native, prepare_native_submission


    from kkrunner.targets import LocalTarget

    class Target(LocalTarget):
        def call(self, operation, request):
            assert operation.method == "submit"
            return {"remote_id": "job", "state": "queued"}

    run = native_run(client=execution_configuration("psij", target=Target()), detached=True)
    request = prepare_native_submission(run, {"directory": str(tmp_path)})

    def unexpected():
        pytest.fail("No live operation requires the client loop")

    monkeypatch.setattr(client_loop, "_client_loop", unexpected)

    def listener(*args):
        pass

    run.add_output_listener(listener)
    run.remove_output_listener(listener)
    run.stop_observation()
    drive_native(run, request=request, submit_only=True)
    assert run.backend_id == "job"
    assert run.state is RunState.QUEUED
