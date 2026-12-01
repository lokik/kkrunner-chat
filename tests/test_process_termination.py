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
        process, exited = await start_piped_process(
            [sys.executable, "-c", leader], cwd=tmp_path, stdin=subprocess.DEVNULL,
            merge_stderr=True,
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


def test_owned_pipe_failure_stops_process_once(tmp_path, monkeypatch):
    async def exercise():
        loop = asyncio.get_running_loop()
        stop = loop.create_future()
        process, exited = await start_piped_process(
            [sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(30)"],
            cwd=tmp_path, stdin=subprocess.DEVNULL,
        )
        signals, facts = [], []
        killpg = os.killpg

        def signal_group(pid, sig):
            signals.append(sig)
            return killpg(pid, sig)

        monkeypatch.setattr(os, "killpg", signal_group)

        async def emit(kind, data):
            raise OSError("broken output")

        try:
            collecting = collect_piped_process(
                process, exited, stop, emit,
                on_exit=facts.append,
            )
            result = await asyncio.wait_for(collecting, 5)
            assert result["state"] == "failed"
            assert result["return_code"] == process.returncode
            assert len(facts) == 1
            assert result == dict(facts[0], file_error="Failed to write process output: broken output")
            assert exited.done()
            assert process.returncode is not None
            assert signals.count(signal.SIGTERM) == 1
        finally:
            if process.returncode is None:
                await stop_process_group(process.pid, exited)
            await process.wait()

    asyncio.run(exercise())


@pytest.mark.parametrize("exit_code", [0, 7])
@pytest.mark.parametrize("producer_failure", [False, True])
def test_owned_pipes_publish_exit_before_drain(tmp_path, exit_code, producer_failure):
    async def exercise():
        loop = asyncio.get_running_loop()
        stop = loop.create_future()
        published, release = asyncio.Event(), asyncio.Event()
        process, exited = await start_piped_process(
            [sys.executable, "-c", f"import sys; print('out'); print('err', file=sys.stderr); sys.exit({exit_code})"],
            cwd=tmp_path, stdin=subprocess.DEVNULL,
        )
        received = {}

        async def emit(kind, data):
            await release.wait()
            if producer_failure and kind == "out":
                raise OSError("broken producer")
            received[kind] = received.get(kind, b"") + data

        native_facts = []

        def native_exit(facts):
            assert (facts["state"], facts["return_code"]) == (
                "finished" if exit_code == 0 else "failed", exit_code,
            )
            native_facts.append(facts)
            published.set()

        task = asyncio.create_task(collect_piped_process(
            process, exited, stop, emit, on_exit=native_exit,
        ))
        try:
            await asyncio.wait_for(published.wait(), 5)
            assert not task.done()
            assert not received
        finally:
            release.set()
            result = await asyncio.wait_for(task, 5)
        if producer_failure:
            assert result == dict(native_facts[0], file_error="Failed to write process output: broken producer")
            assert received == {"err": b"err\n"}
        else:
            assert result is native_facts[0]
            assert received == {"out": b"out\n", "err": b"err\n"}

    asyncio.run(exercise())


def test_repeated_interruption_waits_for_owned_process_group(tmp_path):
    async def exercise():
        loop = asyncio.get_running_loop()
        stop = loop.create_future()
        ready = asyncio.Event()
        process, exited = await start_piped_process(
            [sys.executable, "-c",
             "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); "
             "print('ready',flush=True); time.sleep(30)"],
            cwd=tmp_path, stdin=subprocess.DEVNULL,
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


def test_repeated_interruption_waits_for_pipe_retirement(tmp_path):
    async def exercise():
        ready, retiring, release, retired = (asyncio.Event() for _ in range(4))
        process, exited = await start_piped_process(
            [sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(30)"],
            cwd=tmp_path, stdin=subprocess.DEVNULL,
        )

        async def emit(kind, data):
            ready.set()
            try:
                await asyncio.Future()
            finally:
                retiring.set()
                await release.wait()
                retired.set()

        stop = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(collect_piped_process(process, exited, stop, emit))
        try:
            await asyncio.wait_for(ready.wait(), 5)
            task.cancel()
            await asyncio.wait_for(retiring.wait(), 5)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
            assert retired.is_set()
            assert exited.done()
        finally:
            release.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            if process.returncode is None:
                await stop_process_group(process.pid, exited, timeout=0)
            await process.wait()

    asyncio.run(exercise())


def test_cancelled_piped_spawn_reaps_child_before_return(tmp_path, monkeypatch):
    async def exercise():
        loop = asyncio.get_running_loop()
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
            cwd=tmp_path, stdin=subprocess.DEVNULL,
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
