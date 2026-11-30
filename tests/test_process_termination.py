"""Shared process-group SIGTERM/SIGKILL escalation."""

import asyncio
import os
import select
import signal
import subprocess
import sys

import pytest

from kkrunner.backends.support.process import start_piped_process, stop_process_group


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
