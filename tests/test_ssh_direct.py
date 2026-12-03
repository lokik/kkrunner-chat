"""Direct SSH execution without an agent; local transport exercises the wire worker."""

from tests._helpers import capture_stream


import asyncio
import sys


from kkrunner.backends import DirectBackend


def test_direct_attached_changes_subscription_without_stopping_process(tmp_path):
    from io import BytesIO

    async def check():
        commands = asyncio.Queue()
        reads = asyncio.Queue()
        received = BytesIO()

        class Control:
            async def readline(self):
                reads.put_nowait(None)
                return await commands.get()

        path = tmp_path / "out"
        request = {
            "argv": [sys.executable, "-u", "-c",
                     "import time; from pathlib import Path\n"
                     "print('first')\n"
                     "while not Path('second').exists(): time.sleep(.01)\n"
                     "print('second')\n"
                     "while not Path('third').exists(): time.sleep(.01)\n"
                     "print('third')"],
            "directory": str(tmp_path), "output_file": str(path), "detached": False,
        }
        task = asyncio.create_task(capture_stream(DirectBackend.stream,
            request, stdout=received, stderr=BytesIO(), control=Control(), output=False,
        ))

        async def await_output(expected):
            while not path.exists() or path.read_bytes() != expected:
                await asyncio.sleep(.01)

        async def subscribe(command):
            commands.put_nowait(command)
            # The next readline proves that the previous command was applied.
            await asyncio.wait_for(reads.get(), 5)

        try:
            await asyncio.wait_for(reads.get(), 5)
            await asyncio.wait_for(await_output(b"first\n"), 5)
            assert not received.getvalue()
            await subscribe(b"follow\n")
            (tmp_path / "second").touch()
            await asyncio.wait_for(await_output(b"first\nsecond\n"), 5)
            assert received.getvalue() == b"second\n"
            await subscribe(b"unfollow\n")
            (tmp_path / "third").touch()
            facts = await asyncio.wait_for(task, 5)
            assert facts["return_code"] == 0
            # Live-only delivery is finished even with no current subscriber.
            assert facts["output_drained"] is True
            assert path.read_bytes() == b"first\nsecond\nthird\n"
            assert received.getvalue() == b"second\n"
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())
