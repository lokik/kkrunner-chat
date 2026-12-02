"""Direct SSH execution without an agent; local transport exercises the wire worker."""

from tests._helpers import capture_stream

from tests._helpers import execution_configuration, configured_run

import kkrunner.client.file_session as file_session_module

import asyncio
import sys

import pytest

from kkrunner import ExecutionSpec, RunState
from kkrunner.targets import LocalTarget, SshTarget
from .transfer_helpers import LoopbackSshTransport
from kkrunner.files import FileMapping, FileSpec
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


@pytest.mark.parametrize("valid, parallel, local_execution", [
    (False, False, False), (True, True, False), (False, True, False),
    (False, False, True), (False, True, True),
])
def test_direct_ssh_validates_executable_inside_execution_stream(tmp_path, valid, parallel, local_execution):
    from kkrunner.backends.contracts import SubmissionNotStarted
    from kkrunner.backends.support.process import prepare_mpi
    from kkrunner.execution import FailurePhase

    class Target(LoopbackSshTransport):
        def call(self, operation, *args, **kwargs):
            assert operation.function is not prepare_mpi
            return super().call(operation, *args, **kwargs)

        async def call_async(self, operation, *args, **kwargs):
            assert operation.function is not prepare_mpi
            return await super().call_async(operation, *args, **kwargs)

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    previous = remote / "result.dat"
    previous.write_text("previous result")
    missing = "missing-mpi-program" if parallel else "missing-program"
    if parallel:
        argv = (sys.executable, "-c", "print('serial')")
        mpi_argv = ((sys.executable, "-c", "print('parallel')") if valid
                    else (str(remote / missing),))
        launcher = (sys.executable, "-c", "import os,sys; os.execv(sys.argv[1], sys.argv[1:])")
    else:
        argv = (str(remote / missing),)
    spec = ExecutionSpec.from_declarations(argv, directory=local,
        mapping=FileMapping(local_root=local, remote_root=remote),
        **({"output_file": "out", "mpi_argv": mpi_argv, "mpi": launcher}
           if parallel else {"output_files": ("result.dat",)}))
    if local_execution:
        from kkrunner import RunManager, MemoryRunStore
        spec = ExecutionSpec.from_declarations(argv, directory=remote,
            **({"output_file": "out", "mpi_argv": mpi_argv, "mpi": launcher}
               if parallel else {"output_files": ("result.dat",)}))
        manager = RunManager(MemoryRunStore())
        run = configured_run(execution_configuration(DirectBackend), spec, tracked=manager)
    else:
        run = configured_run(execution_configuration(DirectBackend, target=Target(isolated=True)), spec)
    if valid:
        assert run.run().return_code == 0
        assert ((remote if local_execution else local) / "out").read_text() == "parallel\n"
    else:
        with pytest.raises(SubmissionNotStarted, match=missing) as error:
            run.run()
        assert run.exception is error.value and run.backend_id is None
        if local_execution:
            assert manager.store.get(run.id) == run.record
        if not parallel:
            assert run.record.failure_phase == FailurePhase.LAUNCH
            assert missing in run.record.message
            assert previous.read_text() == "previous result"
