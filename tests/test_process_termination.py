"""Shared process-group SIGTERM/SIGKILL escalation."""

import asyncio
from tests._helpers import async_test, retire_task
import os
import signal
import subprocess
import sys

import pytest

from kkrunner.backends.support.process import collect_piped_process, start_piped_process, stop_process_group


@pytest.mark.parametrize("failure", ["read", "interrupted", "concurrent_stop", "repeated_retirement"])
@async_test
async def test_owned_pipe_failure_stops_and_retires_process_once(tmp_path, monkeypatch, failure):
    repeated = failure == "repeated_retirement"
    ready, retiring, release, retired = (asyncio.Event() for _ in range(4))
    program = ("import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); " if repeated
               else "import time; ") + "print('ready', flush=True); time.sleep(30)"
    process, exited = await start_piped_process(
        [sys.executable, "-c", program], cwd=tmp_path, stdin=subprocess.DEVNULL,
    )
    stop = asyncio.get_running_loop().create_future()
    signals, facts = [], []
    killpg = os.killpg

    def signal_group(pid, sig):
        signals.append(sig)
        return killpg(pid, sig)

    async def fail_read(*args):
        raise OSError("pipe read failed")

    async def emit(kind, data):
        if repeated:
            ready.set()
            try:
                await asyncio.Future()
            finally:
                retiring.set()
                await release.wait()
                retired.set()
        if failure == "concurrent_stop":
            stop.set_result(True)
        if failure == "interrupted":
            raise asyncio.CancelledError("pump cancelled")
        raise OSError("broken output")

    monkeypatch.setattr(os, "killpg", signal_group)
    if failure == "read":
        monkeypatch.setattr(process.stdout, "read", fail_read)
    task = asyncio.create_task(collect_piped_process(process, exited, stop, emit, on_exit=facts.append))
    try:
        if repeated:
            await asyncio.wait_for(ready.wait(), 5)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.wait_for(retiring.wait(), 5)
            assert exited.done() and process.returncode == -signal.SIGKILL
            assert [sig for sig in signals if sig] == [signal.SIGTERM, signal.SIGKILL]
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
            assert retired.is_set()
        else:
            result = await asyncio.wait_for(task, 5)
            assert result["state"] == "failed"
            assert result["return_code"] == process.returncode
            native, = facts
            message = {"read": "pipe read failed", "interrupted": "pump cancelled"}.get(failure, "broken output")
            assert result == dict(native, file_error=f"Failed to write process output: {message}")
            assert exited.done() and process.returncode is not None
            assert signals.count(signal.SIGTERM) == 1
            assert signal.SIGKILL not in signals
    finally:
        release.set()
        await retire_task(task)
        if process.returncode is None:
            await stop_process_group(process.pid, exited, timeout=0) if repeated else await stop_process_group(process.pid, exited)
        await process.wait()


@async_test
async def test_cancelled_piped_spawn_reaps_child_before_return(tmp_path, monkeypatch):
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
        await retire_task(task)
