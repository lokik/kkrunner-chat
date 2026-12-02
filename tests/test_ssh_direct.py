"""Direct SSH execution without an agent; local transport exercises the wire worker."""

from tests._helpers import capture_stream

from ._helpers import input_versions
from tests._helpers import execution_configuration, configured_run

from ._helpers import mapped_file_session
import kkrunner.client.file_session as file_session_module

import asyncio
import sys
from threading import Event

import pytest

from kkrunner import ExecutionSpec, RunState
from kkrunner.targets import LocalTarget, SshTarget
from .transfer_helpers import LoopbackSshTransport
from kkrunner.files import FileMapping, FileSpec
from kkrunner.backends import DirectBackend
from kkrunner.targets.contracts import Operation


@pytest.mark.parametrize("remote_execution, detached, cancel, download_fails", [
    (True, False, False, False), (True, True, False, False), (False, False, False, False),
    (True, False, True, False), (True, False, False, True),
])
def test_direct_stages_runs_streams_and_collects(tmp_path, monkeypatch, remote_execution, detached, cancel, download_fails):
    from concurrent.futures import ThreadPoolExecutor
    from kkrunner import RunFileState
    from kkrunner.execution import FailurePhase
    from kkrunner.files import transport

    local = tmp_path / "local"
    remote = tmp_path / "remote" if remote_execution else local
    directory = local / "job"
    target_dir = remote / "job"
    directory.mkdir(parents=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    if remote_execution:
        for folder in (directory, target_dir):
            for name in ("stdout.txt", "stderr.txt", "answer.dat"):
                (folder / name).write_text("stale")
    (directory / "input.dat").write_text("primary input is not stdin")
    (directory / "stdin.dat").write_text("hello")
    code = (
        "from pathlib import Path; import sys, time; "
        "assert Path('input.dat').read_text() == 'primary input is not stdin'; "
        "print(sys.stdin.read(), flush=True); "
        "print('error', file=sys.stderr, flush=True); "
        + ("time.sleep(30); " if cancel else "")
        + f"Path('answer.dat').write_text('42'); raise SystemExit({17 if download_fails else 0})"
    )
    spec = ExecutionSpec.from_declarations(
        (sys.executable, "-c", code), directory=directory,
        input_file="input.dat", stdin="stdin.dat", output_file="stdout.txt",
        error_file="stderr.txt", output_files=(FileSpec("answer.dat", optional=cancel),),
        mapping=FileMapping(local, remote) if remote_execution else None,
    )
    target = LoopbackSshTransport() if remote_execution else LocalTarget()
    processed, observed = [], []

    def process(outcome):
        assert (directory / "stdout.txt").read_text() == "hello\n"
        assert (directory / "answer.dat").read_text() == "42"
        assert run.file_state == RunFileState.POSTPROCESSING and run.result is None
        processed.append(outcome)
        return outcome

    run = configured_run(execution_configuration(DirectBackend, target=target), spec,
                         tracked=False, detached=detached, process_result=process)
    ready = Event()

    def receive(data, kind):
        observed.append((kind, data))
        if kind == "out" and "hello" in data:
            ready.set()

    run.add_output_listener(receive)
    if remote_execution:
        assert (directory / "stdout.txt").read_text() == "stale"
    else:
        assert not (directory / "stdout.txt").exists()
    if download_fails:
        def fail_transfer(*args, **kwargs):
            assert (target_dir / "stdout.txt").read_text() == "hello\n"
            raise OSError("download unavailable")
        monkeypatch.setattr(transport, "get_files", fail_transfer)
        with pytest.raises(OSError, match="download unavailable"):
            run.run()
        assert (run.state, run.record.return_code, run.record.failure_phase) == (RunState.FAILED, 17, FailurePhase.EXECUTION)
        assert run.file_state == RunFileState.FAILED and run.record.file_failure_phase == FailurePhase.DOWNLOAD
        assert run.record.files.outputs.stdout.availability_state == "failed"
        assert run.record.files.outputs.stdout.availability_message == "download unavailable"
        assert not processed
        return
    if cancel:
        with ThreadPoolExecutor(max_workers=1) as pool:
            observation = pool.submit(run.run)
            try:
                assert ready.wait(8)
            finally:
                run.cancel()
            observation.result(timeout=10)
        assert run.state == RunState.CANCELLED and not processed
        assert not (target_dir / "answer.dat").exists()
    else:
        outcome = run.run()
        assert processed == [outcome] and outcome.return_code == 0
        assert run.state == RunState.FINISHED and run.file_state == RunFileState.POSTPROCESSED
        for folder in {directory, target_dir}:
            assert {name: (folder / name).read_text() for name in ("stdout.txt", "stderr.txt", "answer.dat")} == {
                "stdout.txt": "hello\n", "stderr.txt": "error\n", "answer.dat": "42"}
        assert {kind for kind, _ in observed} == {"out", "err"}
    assert run.backend_id is not None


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


def test_direct_ssh_rejects_merged_streams_before_staging(tmp_path):
    root = tmp_path / "local"
    root.mkdir()
    spec = ExecutionSpec.from_declarations(
        argv=(sys.executable, "-c", "print('never launched')"),
        directory=root,
        output_file=str(root / "combined.log"),
        error_file=str(root / "combined.log"),
        mapping=FileMapping(local_root=str(root), remote_root=str(tmp_path / "remote")),
    )
    run = configured_run(execution_configuration(DirectBackend, target=LoopbackSshTransport()), spec, tracked=False)
    with pytest.raises(Exception, match="distinct output files"):
        run.run()
    assert not (root / "combined.log").exists()


@pytest.mark.parametrize("valid, parallel", [
    (False, False), (True, True), (False, True),
])
@pytest.mark.parametrize("local_execution", [False, True])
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
