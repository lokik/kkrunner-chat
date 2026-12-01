"""Shared process-group SIGTERM/SIGKILL escalation."""

import asyncio
import os
import select
import signal
import subprocess
import sys

import pytest

from kkrunner.backends.support.process import collect_piped_process, start_piped_process, stop_process_group


@pytest.mark.skipif(os.name != "posix", reason="Process-group signals require POSIX")
def test_stop_ignoring_sigterm_escalates_without_cancelling_wait():

    async def exercise():
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-u",
            "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(30)",
            stdout=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        waiting = asyncio.create_task(process.wait())
        try:
            assert await asyncio.wait_for(process.stdout.readline(), 5) == b"ready\n"
            await asyncio.wait_for(
                stop_process_group(process.pid, waiting, timeout=0.05), 5
            )
            assert process.returncode == -signal.SIGKILL
            assert waiting.done()
            assert not waiting.cancelled()
            assert waiting.result() == -signal.SIGKILL
        finally:
            if process.returncode is None:
                process.kill()
            await process.wait()

    asyncio.run(exercise())


@pytest.mark.skipif(os.name != "posix", reason="Process-group signals require POSIX")
@pytest.mark.parametrize("observe_exit", [False, True])
def test_stop_process_group_signals_surviving_descendants(observe_exit):
    descendant = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(30)"
    )
    leader_code = f"import subprocess, sys; subprocess.Popen([sys.executable, '-u', '-c', {descendant!r}])"
    leader = subprocess.Popen(
        [sys.executable, "-u", "-c", leader_code], stdout=subprocess.PIPE, start_new_session=True, bufsize=0
    )
    try:
        assert select.select([leader.stdout], [], [], 5)[0], "descendant did not start"
        assert leader.stdout.readline() == b"ready\n"
        assert leader.wait(timeout=5) == 0

        async def stop():
            exited = None
            if observe_exit:
                exited = asyncio.get_running_loop().create_future()
                exited.set_result(None)
            await stop_process_group(leader.pid, exited, timeout=0.05)

        asyncio.run(stop())
        assert select.select([leader.stdout], [], [], 5)[0], "descendant survived SIGTERM"
        assert leader.stdout.read(1) == b""
    finally:
        try:
            os.killpg(leader.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        leader.stdout.close()
        leader.wait(timeout=5)


@pytest.mark.parametrize("missing", [False, True])
def test_stop_without_exit_observer_uses_one_escalation(monkeypatch, missing):
    signals = []

    def killpg(pid, sig):
        assert pid == 123
        signals.append(sig)
        if missing:
            raise ProcessLookupError

    monkeypatch.setattr(os, "killpg", killpg)
    asyncio.run(stop_process_group(123, timeout=0))
    assert signals == ([signal.SIGTERM] if missing else [signal.SIGTERM, signal.SIGKILL])


@pytest.mark.skipif(os.name != "posix", reason="Process groups require POSIX")
def test_piped_process_reports_native_exit_before_descendant_closes_pipe(tmp_path):
    release = tmp_path / "release"
    descendant = (
        "import pathlib,time; print('ready', flush=True); "
        "p=pathlib.Path(" + repr(str(release)) + ")\n"
        "while not p.exists(): time.sleep(0.01)\n"
    )
    leader = f"import subprocess,sys; subprocess.Popen([sys.executable, '-c', {descendant!r}]); sys.exit(7)"

    async def exercise():
        exited = asyncio.get_running_loop().create_future()
        process = await start_piped_process(
            [sys.executable, "-c", leader], cwd=tmp_path, stdin=subprocess.DEVNULL,
            exited=exited, merge_stderr=True,
        )
        try:
            assert await asyncio.wait_for(process.stdout.readline(), 5) == b"ready\n"
            await asyncio.wait_for(asyncio.shield(exited), 5)
            assert process.returncode == 7
            assert process.stderr is None
            assert not process.stdout.at_eof()
        finally:
            release.touch()
            try:
                await asyncio.wait_for(process.stdout.read(), 5)
            finally:
                await stop_process_group(process.pid, exited, timeout=0.05)
                await process.wait()

    asyncio.run(exercise())


@pytest.mark.parametrize("record_error", [False, True])
def test_owned_pipe_failure_stops_process_once(tmp_path, monkeypatch, record_error):
    async def exercise():
        loop = asyncio.get_running_loop()
        exited, stop = loop.create_future(), loop.create_future()
        process = await start_piped_process(
            [sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(30)"],
            cwd=tmp_path, stdin=subprocess.DEVNULL, exited=exited,
        )
        errors, signals, facts = [], [], []
        killpg = os.killpg

        def signal_group(pid, sig):
            signals.append(sig)
            return killpg(pid, sig)

        monkeypatch.setattr(os, "killpg", signal_group)

        async def emit(kind, data):
            raise OSError("broken output")

        def output_error(error):
            errors.append(error)
            if not stop.done():
                stop.set_result(None)

        def native_exit(code, stopped):
            facts.append((code, stopped))
            return code

        try:
            collecting = collect_piped_process(
                process, exited, stop, emit,
                on_exit=native_exit,
                on_output_error=output_error if record_error else None,
            )
            if record_error:
                assert await asyncio.wait_for(collecting, 5) != 0
                assert len(errors) == 1
                assert facts == [(process.returncode, True)]
            else:
                with pytest.raises(OSError, match="broken output"):
                    await asyncio.wait_for(collecting, 5)
            assert exited.done()
            assert process.returncode is not None
            assert signals.count(signal.SIGTERM) == 1
        finally:
            if process.returncode is None:
                await stop_process_group(process.pid, exited)
            await process.wait()

    asyncio.run(exercise())


def test_owned_pipes_publish_exit_before_drain(tmp_path):
    async def exercise():
        loop = asyncio.get_running_loop()
        exited, stop = loop.create_future(), loop.create_future()
        published, release = asyncio.Event(), asyncio.Event()
        process = await start_piped_process(
            [sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr); sys.exit(7)"],
            cwd=tmp_path, stdin=subprocess.DEVNULL, exited=exited,
        )
        received = {}

        async def emit(kind, data):
            await release.wait()
            received[kind] = received.get(kind, b"") + data

        native_facts = {"return_code": 7, "cancelled": False}

        def native_exit(code, stopped):
            assert (code, stopped) == (7, False)
            published.set()
            return native_facts

        task = asyncio.create_task(collect_piped_process(
            process, exited, stop, emit, on_exit=native_exit,
        ))
        try:
            await asyncio.wait_for(published.wait(), 5)
            assert not task.done()
            assert not received
        finally:
            release.set()
            assert await asyncio.wait_for(task, 5) is native_facts
        assert received == {"out": b"out\n", "err": b"err\n"}

    asyncio.run(exercise())


def test_repeated_interruption_waits_for_owned_process_group(tmp_path):
    async def exercise():
        loop = asyncio.get_running_loop()
        exited, stop = loop.create_future(), loop.create_future()
        ready = asyncio.Event()
        process = await start_piped_process(
            [sys.executable, "-c",
             "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); "
             "print('ready',flush=True); time.sleep(30)"],
            cwd=tmp_path, stdin=subprocess.DEVNULL, exited=exited,
        )

        async def emit(kind, data):
            ready.set()

        task = asyncio.create_task(collect_piped_process(process, exited, stop, emit))
        try:
            await asyncio.wait_for(ready.wait(), 5)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
            assert exited.done()
            assert process.returncode == -signal.SIGKILL
        finally:
            if process.returncode is None:
                await stop_process_group(process.pid, exited, timeout=0)
            await process.wait()

    asyncio.run(exercise())


def test_cancelled_piped_spawn_reaps_child_before_return(tmp_path, monkeypatch):
    async def exercise():
        loop = asyncio.get_running_loop()
        exited = loop.create_future()
        spawned, release = asyncio.Event(), asyncio.Event()
        original_spawn = loop.subprocess_exec
        processes = []

        async def hold_spawn(*args, **kwargs):
            result = await original_spawn(*args, **kwargs)
            processes.append(result[0])
            spawned.set()
            await release.wait()
            return result

        monkeypatch.setattr(loop, "subprocess_exec", hold_spawn)
        task = asyncio.create_task(start_piped_process(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            cwd=tmp_path, stdin=subprocess.DEVNULL, exited=exited,
        ))
        try:
            await asyncio.wait_for(spawned.wait(), 5)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
            transport, = processes
            assert exited.done()
            assert transport.get_returncode() is not None
            with pytest.raises(ProcessLookupError):
                os.kill(transport.get_pid(), 0)
        finally:
            release.set()
            for transport in processes:
                transport.close()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())
