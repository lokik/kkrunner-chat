"""Shared internal asyncio loop across callers and cancellation boundaries."""

from tests._helpers import execution_configuration, configured_run, cancel_execution
from kkrunner.client.backend_execution import status_executions

from kkrunner import FilePlan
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


def test_client_loop_does_not_return_interrupted_caller_before_cleanup(monkeypatch):
    from concurrent.futures import Future
    from kkrunner.support import client_loop

    entered, cleaned = Event(), Event()

    class InterruptedFuture(Future):
        interrupted = False

        def result(self, timeout=None):
            if not self.interrupted:
                self.interrupted = True
                assert entered.wait(5)
                raise KeyboardInterrupt
            return super().result(timeout)

    async def work():
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            cleaned.set()

    monkeypatch.setattr(client_loop, "Future", InterruptedFuture)
    with pytest.raises(KeyboardInterrupt):
        run_on_client_loop_sync(work)
    assert cleaned.is_set()


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit, asyncio.CancelledError])
def test_native_base_exception_is_not_a_caller_interrupt(error_type):
    from kkrunner.support.client_loop import wait_on_client_loop

    failure = error_type("native error")

    async def work():
        raise failure

    value, error, interrupted = wait_on_client_loop(work)
    assert value is None
    assert error is failure
    assert interrupted is None


def test_client_loop_survives_base_exception():
    async def fail():
        raise SystemExit(42)

    async def inspect():
        return asyncio.get_running_loop()

    with pytest.raises(SystemExit) as caught:
        run_on_client_loop_sync(fail)
    assert caught.value.code == 42
    assert run_on_client_loop_sync(inspect) is run_on_client_loop_sync(inspect)


def test_public_runs_reuse_one_internal_loop_for_concurrent_callers(tmp_path, monkeypatch):
    import sys
    from kkrunner import ExecutionSpec
    from kkrunner.backends import DirectBackend

    client = execution_configuration(DirectBackend)
    runs = [configured_run(client, ExecutionSpec(
        (sys.executable, "-c", "print('done')"),
        file_plan=FilePlan(directory=tmp_path, output_file=f"{n}.out"),
    )) for n in range(3)]
    loops = []

    target_type = type(client.target)
    original = target_type.open_call

    async def open_call(self, *args, **kwargs):
        loops.append(asyncio.get_running_loop())
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(target_type, "open_call", open_call)

    async def scenario():
        caller = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            sync_result = pool.submit(runs[0].run)
            results = await asyncio.gather(asyncio.to_thread(runs[1].run), asyncio.to_thread(runs[2].run))
            assert sync_result.result(timeout=5).return_code == 0
        assert all(result.return_code == 0 for result in results)
        assert len(loops) == 3 and all(loop is loops[0] for loop in loops)
        assert loops[0] is not caller

    asyncio.run(scenario())


def test_nested_synchronous_client_loop_call_is_rejected():
    from kkrunner.support.client_loop import run_on_client_loop_sync

    async def inner():
        return None

    async def work():
        with pytest.raises(RuntimeError, match="Blocking KKRunner operations cannot run on the client loop"):
            run_on_client_loop_sync(inner)

    run_on_client_loop_sync(work)


def test_sync_native_client_and_remote_cleanup_use_caller_thread(monkeypatch, tmp_path):

    from kkrunner.client.file_access import inspect_remote_files, delete_remote_files
    from kkrunner.files.manifest import FileEntry, FileManifest, OutputDeclarations
    from kkrunner.files.queries import remote_file_cleanup
    from threading import get_ident
    from types import SimpleNamespace
    from kkrunner.execution import RunState

    client = execution_configuration(target="example")
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
    execution = ExecutionMetadata(client.target, WorkingDirectory(tmp_path), backend=client.backend, backend_id="job")
    path = tmp_path / "output"
    path.write_text("result")
    remote = str(path)
    record = SimpleNamespace(execution=execution, files=FileManifest(
        outputs=OutputDeclarations((FileEntry(remote_path=remote),)),
    ))
    caller = get_ident()
    timeouts = []

    def call(target, operation, argument, **kwargs):
        assert get_ident() == caller
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        if operation.method == "status":
            return [{"state": "running"} for _ in argument]
        if operation.method == "cancel":
            return {"state": "cancelled"}
        assert operation.resolve() is remote_file_cleanup
        assert argument == (remote,)
        assert kwargs["kinds"] == {remote: "file"}
        timeouts.append(kwargs.pop("rpc_timeout"))
        return operation.resolve()(argument, **kwargs)

    monkeypatch.setattr(type(client.target), "call", call)
    monkeypatch.setattr(type(client.target), "call_async",
                        lambda *a, **k: pytest.fail("Standalone RPC must not enter the loop"))
    assert status_executions(execution)[0].state is RunState.RUNNING
    assert cancel_execution(execution).state is RunState.CANCELLED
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
    execution = independent.execution
    loops, calls = [], []
    entered, release = Event(), Event()
    caller = get_ident()

    class Call:
        observe_only = False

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


def test_interrupted_wait_can_retain_confirmed_native_reply(monkeypatch):
    from concurrent.futures import Future
    from kkrunner.support import client_loop

    class InterruptedFuture(Future):
        interrupted = False

        def result(self, timeout=None):
            value = super().result(timeout)
            if not self.interrupted:
                self.interrupted = True
                raise KeyboardInterrupt
            return value

    async def work():
        return "confirmed"

    monkeypatch.setattr(client_loop, "Future", InterruptedFuture)
    reply, error, interruption = client_loop.wait_on_client_loop(work)
    assert reply == "confirmed"
    assert error is None
    assert isinstance(interruption, KeyboardInterrupt)


def test_native_cleanup_is_drained_without_forwarding_interrupt(monkeypatch):
    from concurrent.futures import Future
    from kkrunner.support import client_loop

    entered, release, cleaned = Event(), Event(), Event()

    class InterruptedFuture(Future):
        interrupted = False

        def result(self, timeout=None):
            if not self.interrupted:
                self.interrupted = True
                assert entered.wait(5)
                release.set()
                raise KeyboardInterrupt
            return super().result(timeout)

    async def work():
        entered.set()
        assert await asyncio.to_thread(release.wait, 5)
        cleaned.set()
        return "closed"

    monkeypatch.setattr(client_loop, "Future", InterruptedFuture)
    original_submit = client_loop._submit

    def submit(*args):
        future, _ = original_submit(*args)
        return future, lambda: pytest.fail("Cleanup must not be cancelled by its waiter")

    monkeypatch.setattr(client_loop, "_submit", submit)
    reply, error, interruption = client_loop.wait_on_client_loop(work, cancel_on_interrupt=False)
    assert reply == "closed"
    assert error is None
    assert isinstance(interruption, KeyboardInterrupt)
    assert cleaned.is_set()



def test_interrupted_wait_retains_native_rejection(monkeypatch):
    from concurrent.futures import Future
    from kkrunner.support import client_loop

    class InterruptedFuture(Future):
        interrupted = False

        def result(self, timeout=None):
            value = super().result(timeout)
            if not self.interrupted:
                self.interrupted = True
                raise KeyboardInterrupt
            return value

    error = OSError("native rejection")

    async def work():
        raise error

    monkeypatch.setattr(client_loop, "Future", InterruptedFuture)
    value, native_error, interrupted = client_loop.wait_on_client_loop(work)
    assert isinstance(interrupted, KeyboardInterrupt)
    assert value is None
    assert native_error is error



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
    assert run._observer is None
    assert run._output_subscription._waiting is None
