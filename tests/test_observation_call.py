"""Shared subscribed observation owns invocation cleanup."""

from kkrunner.backends.contracts import decode_reply
import asyncio
from unittest.mock import AsyncMock

import pytest

from kkrunner.targets.calls import Call


@pytest.mark.parametrize("observation, retirement", [
    ("terminal", "absent"), ("terminal", "error"), ("terminal", "cancel"),
    ("unknown", "error"), ("error", "absent"), ("cancel", "absent"),
    ("error", "error"), ("cancel", "error"),
])
def test_target_follow_settles_real_call_and_preserves_confirmed_facts(observation, retirement):
    from kkrunner.targets import Target
    from kkrunner.client.output import OutputObservers

    async def exercise():
        completion = asyncio.get_running_loop().create_future()
        release = asyncio.Event()
        facts = {"state": "finished", "return_code": 7}
        failure = OSError("observation failed") if observation == "error" else asyncio.CancelledError()
        cleanup = OSError("cleanup failed") if retirement == "error" else asyncio.CancelledError()
        controls, closed = [], []
        subscription = OutputObservers()

        async def invoke(emit):
            await release.wait()
            if observation in ("error", "cancel"):
                raise failure
            await emit("terminal", facts if observation == "terminal" else {"state": "unknown"})

        async def send(command):
            controls.append(command)
            if command == b"follow":
                completion.set_result(None)
            elif command == b"complete":
                release.set()

        async def retire(task):
            await asyncio.wait((task,))
            closed.append(True)
            if retirement in ("error", "cancel"):
                raise cleanup

        class TestTarget(Target):
            async def open_call(self, operation, identity, on_output, **options):
                assert identity == "saved"
                assert options == dict(submitting=False, output=False)
                call = Call(invoke, send, retire=retire, **options)
                subscription.add(lambda *_: None)
                return call

        following = TestTarget().follow(None, "saved", lambda *_: None,
                                        subscription=subscription, completion=completion)
        if observation == "terminal":
            from kkrunner.execution import ExecutionStatus, RunState
            assert await asyncio.wait_for(following, 2) == (ExecutionStatus(RunState.FINISHED, 7), {})
        else:
            expected = cleanup if observation == "unknown" else failure
            with pytest.raises(type(expected)) as caught:
                await asyncio.wait_for(following, 2)
            if isinstance(expected, OSError):
                assert caught.value is expected
        assert controls == [b"follow", b"complete"]
        assert closed == [True]

    asyncio.run(exercise())


async def emit_terminal(emit, terminal):
    await emit("terminal", await terminal)


@pytest.mark.parametrize("write_fails", [False, True])
def test_cancel_control_write_does_not_retire_invocation(write_fails):
    async def exercise():
        release = asyncio.Event()
        facts = {"state": "finished"}

        async def invoke(emit):
            await release.wait()
            await emit("terminal", facts)

        send = AsyncMock(side_effect=OSError("closed") if write_fails else None)
        call = Call(invoke, send)
        try:
            if write_fails:
                with pytest.raises(OSError, match="closed"):
                    await call.cancel()
                send.assert_awaited_once_with(b"cancel")
            else:
                await call.cancel()
                send.assert_awaited_once_with(b"cancel")
            # A failed control write must not retire the invocation.
            release.set()
            assert await call.wait() == decode_reply(facts)
        finally:
            await call.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("write_fails", [False, True])
def test_completion_forwarding_survives_subscription_control_write(write_fails):
    from kkrunner.client.output import OutputObservers

    async def exercise():
        loop = asyncio.get_running_loop()
        terminal, completion = loop.create_future(), loop.create_future()
        changing, released = asyncio.Event(), asyncio.Event()
        subscription = OutputObservers(lambda *_: None)
        commands = []

        async def send(command):
            commands.append(command)
            if command == b"follow":
                changing.set()
                if write_fails:
                    raise OSError("closed")
                try:
                    await asyncio.Future()
                finally:
                    released.set()
            else:
                terminal.set_result({"state": "finished"})

        call = Call(lambda emit: emit_terminal(emit, terminal), send, output=False)
        try:
            waiting = asyncio.create_task(call.wait(subscription, completion=completion))
            await asyncio.wait_for(changing.wait(), 1)
            completion.set_result({"state": "finished"})
            assert await asyncio.wait_for(waiting, 1) == decode_reply({"state": "finished"})
            assert commands == [b"follow", b"complete"]
            assert write_fails or released.is_set()
        finally:
            await call.close()

    asyncio.run(exercise())


def test_completion_control_failure_does_not_cancel_invocation():
    from kkrunner.client.output import OutputObservers

    async def exercise():
        loop = asyncio.get_running_loop()
        terminal = loop.create_future()
        facts = {"state": "finished"}
        send = AsyncMock(side_effect=OSError("cannot send completion"))
        call = Call(lambda emit: emit_terminal(emit, terminal), send)
        try:
            completion = loop.create_future()
            completion.set_result(None)
            with pytest.raises(OSError, match="cannot send completion"):
                await asyncio.wait_for(call.wait(
                    OutputObservers(lambda *_: None), completion=completion,
                ), 1)
            terminal.set_result(facts)
            assert await call.wait() == decode_reply(facts)
        finally:
            await call.close()

    asyncio.run(exercise())


def test_terminal_reply_retires_pending_completion_and_subscription():
    from kkrunner.client.output import OutputObservers

    async def exercise():
        loop = asyncio.get_running_loop()
        terminal, completion = loop.create_future(), loop.create_future()
        send = AsyncMock()
        call = Call(lambda emit: emit_terminal(emit, terminal), send)
        subscription = OutputObservers(lambda *_: None)
        try:
            waiting = asyncio.create_task(call.wait(subscription, completion=completion))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            facts = {"state": "finished"}
            terminal.set_result(facts)
            reply = await asyncio.wait_for(waiting, 1)
            assert reply == decode_reply(facts)
            assert not completion.done()
            completion.cancel()
            send.assert_not_awaited()
            # A subsequent subscription can wait without the retired waiter.
            assert await call.wait(subscription) is reply
        finally:
            await call.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("state, outcome_state, failure_at", [
    (None, "failed", None), (None, "failed", "before"),
    ("running", "failed", None), ("running", "failed", "before"),
    ("not-a-native-state", "failed", None), ("not-a-native-state", "failed", "before"),
    (None, "failed", "after"), (None, "unknown", "after"), (None, "unknown", None),
])
def test_submission_prefers_real_acceptance_over_invocation_result(state, outcome_state, failure_at, monkeypatch):
    from kkrunner.backends.contracts import ObservationUnavailable, confirm_submission

    async def exercise():
        acceptance = {"state": state, "remote_id": "job"}
        outcome = {"state": outcome_state}
        failure = RuntimeError("invocation failed")
        ended = asyncio.Event()
        authoritative = failure_at != "before" and (outcome_state == "failed" or failure_at is None)

        async def invoke(emit):
            try:
                if state is not None:
                    await emit("started", acceptance)
                if failure_at == "before":
                    raise failure
                await emit("terminal", outcome)
                if failure_at == "after":
                    raise failure
            finally:
                ended.set()

        call = Call(invoke, AsyncMock())
        try:
            await ended.wait()

            def unexpected(*args, **kwargs):
                pytest.fail("Already available submission facts need no wait")

            with monkeypatch.context() as patch:
                patch.setattr(asyncio, "wait", unexpected)
                if state == "not-a-native-state":
                    with pytest.raises(ObservationUnavailable) as error:
                        confirm_submission(*(await call.wait(acceptance=True)))
                    assert error.value.backend_id == "job"
                elif state is not None:
                    assert await call.wait(acceptance=True) == (acceptance, None)
                elif not authoritative:
                    with pytest.raises(RuntimeError) as error:
                        await call.wait(acceptance=True)
                    assert error.value is failure
                else:
                    receipt = await call.wait(acceptance=True)
                    assert receipt == ({}, decode_reply(outcome)[0])
                    assert receipt[1] is (await call.wait())[0]
                if not authoritative:
                    with pytest.raises(RuntimeError) as error:
                        await call.wait()
                    assert error.value is failure
                else:
                    assert await call.wait() == decode_reply(outcome)
        finally:
            await call.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("acceptance_wait", [False, True])
def test_cancelled_wait_does_not_retire_invocation(acceptance_wait):
    from kkrunner.client.output import OutputObservers

    async def exercise():
        release = asyncio.Event()
        acceptance = {"state": "running", "remote_id": "job"}
        outcome = {"state": "finished"}

        async def invoke(emit):
            await release.wait()
            await emit("started", acceptance)
            await emit("terminal", outcome)

        call = Call(invoke, AsyncMock())
        subscription = None if acceptance_wait else OutputObservers(lambda *_: None)
        try:
            waiting = asyncio.create_task(call.wait(subscription, acceptance=acceptance_wait))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            second = asyncio.create_task(call.wait(subscription, acceptance=acceptance_wait))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            release.set()
            assert await second == ((acceptance, None) if acceptance_wait else decode_reply(outcome))
            assert await call.wait(acceptance=True) == (acceptance, None)
            assert await call.wait() == decode_reply(outcome)
        finally:
            await call.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("outcome", ["pending", "finished", "failed"])
def test_local_close_retires_owned_task_without_control_write(outcome):
    from kkrunner.targets import LocalTarget
    from kkrunner.targets.contracts import Operation

    async def exercise():
        entered, released = asyncio.Event(), asyncio.Event()

        async def invoke(request, *, emit, **options):
            entered.set()
            try:
                if outcome == "pending":
                    await asyncio.Future()
                if outcome == "failed":
                    raise RuntimeError("native failure")
                await emit("terminal", {"state": "finished"})
            finally:
                released.set()

        call = await LocalTarget().open_call(Operation.standalone(invoke), {}, lambda *_: None)
        await entered.wait()
        await call.close()
        assert released.is_set()
        assert call._task.done()
        if outcome == "pending":
            assert call._task.cancelled()
        elif outcome == "failed":
            with pytest.raises(RuntimeError, match="native failure"):
                await call.wait()
        else:
            assert await call.wait() == decode_reply({"state": "finished"})
        await call.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("graceful", [False, True])
def test_ssh_close_gives_control_eof_before_retiring_task(monkeypatch, graceful):
    from types import SimpleNamespace
    from kkrunner.targets.implementations.ssh import follow

    async def exercise():
        eof, entered, released = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def invoke(process, emit):
            entered.set()
            try:
                await eof.wait()
                if not graceful:
                    await asyncio.Future()
                await emit("terminal", {"state": "finished"})
            finally:
                released.set()

        process = SimpleNamespace(stdin=SimpleNamespace(is_closing=eof.is_set, close=eof.set))
        monkeypatch.setattr(follow, "follow_framed_command", invoke)
        call = follow.open_framed_call(process, lambda *_: None)
        await entered.wait()
        if not graceful:
            original = asyncio.wait

            async def short_grace(tasks, *, timeout):
                assert eof.is_set()
                assert tuple(tasks) == (call._task,)
                return await original(tasks, timeout=0)

            monkeypatch.setattr(asyncio, "wait", short_grace)
        await call.close()
        assert eof.is_set()
        assert released.is_set()
        assert call._task.done()
        if graceful:
            assert await call.wait() == decode_reply({"state": "finished"})
        else:
            assert call._task.cancelled()

    asyncio.run(exercise())


@pytest.mark.parametrize("forward", [False, True])
def test_wait_without_subscription_only_forwards_requested_completion(monkeypatch, forward):
    async def exercise():
        loop = asyncio.get_running_loop()
        terminal = loop.create_future()
        facts = {"state": "finished"}

        async def send(command):
            assert forward and command == b"complete"
            terminal.set_result(facts)

        control = AsyncMock(side_effect=send)
        call = Call(lambda emit: emit_terminal(emit, terminal), control)
        try:
            if forward:
                completion = loop.create_future()
                completion.set_result(None)
                assert await asyncio.wait_for(call.wait(completion=completion), 1) == decode_reply(facts)
                control.assert_awaited_once_with(b"complete")
            else:
                loop.call_soon(terminal.set_result, facts)

                def unexpected(*args, **kwargs):
                    pytest.fail("Unsubscribed wait must not create control tasks")

                with monkeypatch.context() as patch:
                    patch.setattr(asyncio, "create_task", unexpected)
                    assert await call.wait() == decode_reply(facts)
                control.assert_not_awaited()
        finally:
            await call.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("transport", ["local", "ssh"])
@pytest.mark.parametrize("outcome", ["finished", "failed", "cancelled"])
def test_completed_invocation_needs_no_control_tasks_or_cleanup_wait(transport, outcome, monkeypatch):
    from kkrunner.client.output import OutputObservers

    async def exercise():
        closed = []

        async def retire(task):
            assert task.done()
            if not closed:
                closed.append(True)

        terminal = asyncio.get_running_loop().create_future()
        call = Call(lambda emit: emit_terminal(emit, terminal), AsyncMock(), retire=retire if transport == "ssh" else None)
        if outcome == "finished":
            terminal.set_result({"state": "finished"})
        elif outcome == "failed":
            terminal.set_exception(RuntimeError("native failure"))
        else:
            terminal.cancel()
        await asyncio.sleep(0)

        def unexpected(*args, **kwargs):
            pytest.fail("A completed invocation requires no asynchronous cleanup wait")

        with monkeypatch.context() as patch:
            for name in ("wait", "wait_for", "gather", "shield", "create_task"):
                patch.setattr(asyncio, name, unexpected)
            completion = AsyncMock()
            subscription = OutputObservers(lambda *_: None)
            if outcome == "failed":
                with pytest.raises(RuntimeError, match="native failure"):
                    await call.wait(subscription, completion=completion)
            elif outcome == "cancelled":
                with pytest.raises(asyncio.CancelledError):
                    await call.wait(subscription, completion=completion)
            else:
                assert await call.wait(subscription, completion=completion) == decode_reply({"state": "finished"})
            completion.assert_not_awaited()
            await call.close()
            await call.close()
        assert len(closed) == int(transport == "ssh")
        if outcome == "failed":
            with pytest.raises(RuntimeError, match="native failure"):
                await call.wait()
        elif outcome == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await call.wait()
        else:
            assert await call.wait() == decode_reply({"state": "finished"})

    asyncio.run(exercise())


@pytest.mark.parametrize("outcome", ["absent", "unknown", "invalid", "terminal"])
def test_failed_control_close_still_retires_invocation(outcome, caplog):
    async def exercise():
        entered, released = asyncio.Event(), asyncio.Event()
        facts = {"state": "failed", "return_code": 7}

        async def invoke(emit):
            entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                if outcome != "absent":
                    await emit("terminal", {"unknown": {"state": "unknown"}, "invalid": {"state": "not-a-state"},
                                            "terminal": facts}[outcome])
                else:
                    raise
            finally:
                released.set()

        async def retire(task):
            raise OSError("control close failed")

        call = Call(invoke, AsyncMock(), retire=retire)
        await entered.wait()
        if outcome == "terminal":
            assert await call.close() == decode_reply(facts)
            assert "control close failed" in caplog.text
        else:
            with pytest.raises(OSError, match="control close failed"):
                await call.close()
        assert released.is_set()
        assert call._task.cancelled() is (outcome == "absent")

    asyncio.run(exercise())


@pytest.mark.parametrize("terminal", [False, True])
@pytest.mark.parametrize("interruption", ["cancel", "control"])
def test_interrupted_follow_keeps_only_confirmed_exit(terminal, interruption):
    from kkrunner.targets import LocalTarget
    from kkrunner.targets.contracts import Operation

    async def exercise():
        entered = asyncio.Event()
        facts = {"state": "failed", "return_code": 7} if terminal else {"state": "unknown"}

        async def invoke(identity, *, emit, **options):
            entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                await emit("terminal", facts)

        from kkrunner.client.output import OutputObservers

        class Target(LocalTarget):
            async def open_call(self, *args, **kwargs):
                call = await super().open_call(*args, **kwargs)

                async def fail(command):
                    raise RuntimeError("control failed")

                if interruption == "control":
                    call._write_control = fail
                return call

        subscription = OutputObservers()
        task = asyncio.create_task(Target().follow(
            Operation.standalone(invoke), "saved", lambda *_: None,
            subscription=subscription,
        ))
        await asyncio.wait_for(entered.wait(), 2)
        if interruption == "cancel":
            task.cancel()
        else:
            subscription.add(lambda *_: None)
        if terminal:
            assert await asyncio.wait_for(task, 2) == decode_reply(facts)
        else:
            expected = asyncio.CancelledError if interruption == "cancel" else RuntimeError
            with pytest.raises(expected):
                await asyncio.wait_for(task, 2)

    asyncio.run(exercise())


@pytest.mark.parametrize("outcome", ["finished", "failed", "pending"])
@pytest.mark.parametrize("forward", [False, True])
def test_interrupted_wait_preserves_only_received_outcomes(outcome, forward):
    async def exercise():
        release = asyncio.Event()
        facts = {"state": "finished", "return_code": 0}
        failure = OSError("native failure")

        async def invoke(emit):
            await release.wait()
            waiter.cancel()
            if outcome == "pending":
                await asyncio.Future()
            if outcome == "failed":
                raise failure
            await emit("terminal", facts)

        completion = asyncio.get_running_loop().create_future()
        call = Call(invoke, None, submitting=False)
        waiter = asyncio.create_task(call.wait(completion=completion if forward else None))
        try:
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            release.set()
            if outcome == "pending":
                with pytest.raises(asyncio.CancelledError):
                    await waiter
            elif outcome == "failed":
                with pytest.raises(OSError) as caught:
                    await waiter
                assert caught.value is failure
            else:
                assert await waiter == decode_reply(facts)
            assert not completion.done()
        finally:
            completion.cancel()
            await call.close()

    asyncio.run(exercise())


def test_live_call_close_preserves_native_error_and_deferred_interrupt(monkeypatch):
    from threading import get_ident
    from kkrunner.backends import DirectBackend
    from tests._helpers import execution_configuration, native_call_run
    from kkrunner.runs import run as run_module

    client = execution_configuration(DirectBackend)
    binding = native_call_run(client.backend, client.target)
    caller = get_ident()
    calls = []
    error = OSError("native close failed")
    interrupt = KeyboardInterrupt("requester interrupted")
    original_wait = run_module.wait_on_client_loop

    class Call:
        async def close(self):
            assert get_ident() != caller
            calls.append("close")
            raise error

    def unexpected_loop(*args, **kwargs):
        pytest.fail("No invocation needs to be closed")

    with monkeypatch.context() as patch:
        patch.setattr(run_module, "wait_on_client_loop", unexpected_loop)
        assert binding._close_call() == (None, None)

    binding._call = Call()

    def wait(*args, **kwargs):
        assert kwargs["cancel_on_interrupt"] is False
        value, native_error, interrupted = original_wait(*args, **kwargs)
        assert value is None and native_error is error and interrupted is None
        return value, native_error, interrupt

    monkeypatch.setattr("kkrunner.runs.run.wait_on_client_loop", wait)
    assert binding._close_call() == (error, interrupt)
    monkeypatch.setattr(run_module, "wait_on_client_loop", unexpected_loop)
    assert binding._close_call() == (None, None)
    assert binding._close_call() == (None, None)
    assert calls == ["close"]
