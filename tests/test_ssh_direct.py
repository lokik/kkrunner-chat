"""Direct SSH execution without an agent; local transport exercises the wire worker."""

from ._helpers import mapped_file_session
import kkrunner.client.file_session as file_session_module
from kkrunner import FilePlan
from tests._helpers import create_native_run_parts

import asyncio
import json
import sys
from threading import Event

import pytest

from kkrunner import ExecutionSpec, Run, RunState
from kkrunner.client import LocalTarget, ExecutionClient, SshTarget
from kkrunner.files import FileMapping
from kkrunner.files.queries import query_files
from kkrunner.files.transfer import send_archive, receive_and_publish_archive
from kkrunner.backends import DirectBackend
from kkrunner.targets.contracts import Operation
from kkrunner.targets.implementations.ssh.rpc import operation_command
from kkrunner.targets.rpc import operation_result

_QUERY_SOURCE = operation_command(Operation.standalone(query_files), python=(sys.executable,))[-1]
WORKER_SOURCE = operation_command(
    Operation.for_backend(DirectBackend, "stream"), python=(sys.executable,), submitting=True,
)[-1]


class LoopbackSshTransport(SshTarget):
    def __init__(self):
        super().__init__("loopback", python_command=(sys.executable,))

    def _command(self, argv, cwd=None):
        assert cwd is None
        return tuple(argv)


def test_remote_helper_sources_are_valid_python():
    target = LoopbackSshTransport()
    archives = tuple(target._stream_command(Operation.standalone(function),
                                           input_stream=function is receive_and_publish_archive)[2]
                     for function in (send_archive, receive_and_publish_archive))
    for source in (WORKER_SOURCE, *archives, _QUERY_SOURCE):
        compile(source, "<ssh direct target>", "exec")


def test_direct_remote_stages_runs_streams_and_downloads_without_agent(tmp_path):
    local = tmp_path / "local"
    remote = tmp_path / "remote"
    directory = local / "job"
    directory.mkdir(parents=True)
    remote.mkdir()
    (directory / "input.dat").write_text("hello")
    spec = ExecutionSpec(
        argv=(sys.executable, "-c",
              "from pathlib import Path; import sys; "
              "print(Path('input.dat').read_text(), flush=True); "
              "print('error', file=sys.stderr, flush=True); "
              "Path('answer.dat').write_text('42')"),
        file_plan=FilePlan(
        directory=str(directory),
        input_files=("input.dat",),
        output_file=str(directory / "stdout.txt"),
        error_file=str(directory / "stderr.txt"),
        output_files=(str(directory / "answer.dat"),),
        mapping=FileMapping(local_root=str(local), remote_root=str(remote)),
    ),
    )
    run = ExecutionClient(DirectBackend, target=LoopbackSshTransport()).create_run(spec, tracked=False)
    assert run.spec is spec
    observed = []
    run.add_output_listener(lambda data, kind: observed.append((kind, data)))
    outcome = run.run()
    assert outcome.return_code == 0
    assert run.state == RunState.FINISHED
    assert run.backend_id is not None  # live session identity, not a durable reattach token
    assert run.spec is spec
    assert run.spec.file_plan.output_file == str(directory / "stdout.txt")
    assert run.spec.file_plan.error_file == str(directory / "stderr.txt")
    assert (directory / "stdout.txt").read_text() == "hello\n"
    assert (directory / "stderr.txt").read_text() == "error\n"
    assert (directory / "answer.dat").read_text() == "42"
    assert (remote / "job" / "stdout.txt").read_text() == "hello\n"
    assert (remote / "job" / "answer.dat").read_text() == "42"
    assert {kind for kind, _ in observed} == {"out", "err"}


@pytest.mark.parametrize("target", [LocalTarget(), LoopbackSshTransport()])
@pytest.mark.parametrize("output", [False, True])
def test_direct_attached_transfers_only_subscribed_output(tmp_path, target, output):
    async def check():
        received = []
        request = {
            "argv": [sys.executable, "-c",
                     "import sys; print('out'); print('err', file=sys.stderr)"],
            "directory": str(tmp_path),
            "output_file": str(tmp_path / "out"),
            "error_file": str(tmp_path / "err"),
            "detached": False,
        }
        call = await target.open_call(
            Operation.for_backend(DirectBackend, "stream"), request,
            lambda data, kind: received.append((kind, data)), output=output,
        )
        try:
            assert (await asyncio.wait_for(call.submission(), 5))["state"] == "running"
            facts = await asyncio.wait_for(call.wait(), 5)
            assert facts["state"] == "finished"
            assert facts["return_code"] == 0
        finally:
            await call.close()
        assert (tmp_path / "out").read_bytes() == b"out\n"
        assert (tmp_path / "err").read_bytes() == b"err\n"
        assert b"".join(data for kind, data in received if kind == "out") == (b"out\n" if output else b"")
        assert b"".join(data for kind, data in received if kind == "err") == (b"err\n" if output else b"")

    asyncio.run(check())


def test_direct_attached_changes_subscription_without_stopping_process(tmp_path):
    async def check():
        commands = asyncio.Queue()
        reads = asyncio.Queue()
        received = bytearray()

        class Control:
            async def readline(self):
                reads.put_nowait(None)
                return await commands.get()

        class Sink:
            def write(self, data):
                received.extend(data)
                return len(data)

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
        task = asyncio.create_task(DirectBackend.stream(
            request, stdout=Sink(), stderr=Sink(), control=Control(), output=False,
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
            assert not received
            await subscribe(b"follow\n")
            (tmp_path / "second").touch()
            await asyncio.wait_for(await_output(b"first\nsecond\n"), 5)
            assert received == b"second\n"
            await subscribe(b"unfollow\n")
            (tmp_path / "third").touch()
            assert (await asyncio.wait_for(task, 5))["return_code"] == 0
            assert path.read_bytes() == b"first\nsecond\nthird\n"
            assert received == b"second\n"
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


def test_direct_ssh_persistence_is_separate_from_job_mechanism(tmp_path):
    spec = ExecutionSpec(argv=("true",), file_plan=FilePlan(directory=str(tmp_path)))
    backend = ExecutionClient(DirectBackend, target=LoopbackSshTransport())
    part_job, part_files = create_native_run_parts(backend, spec, submission_key="client-submission-key")
    from kkrunner.runs.run import Run
    assert type(part_job) is Run
    assert backend.backend.reattach_unavailable_reason("opaque", stream_paths=("stdout",)) is None
    assert not hasattr(backend.backend.implementation, "recover")


def test_direct_ssh_cancellation_stops_remote_process(tmp_path):
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    spec = ExecutionSpec(
        argv=(sys.executable, "-u", "-c",
              "import time; print('ready', flush=True); time.sleep(30)"),
        file_plan=FilePlan(
        directory=str(local),
        output_file=str(local / "stdout.txt"),
        mapping=FileMapping(local_root=str(local), remote_root=str(remote)),
    ),
    )
    run = ExecutionClient(DirectBackend, target=LoopbackSshTransport()).create_run(spec, tracked=False)
    ready = Event()
    run.add_output_listener(lambda data, kind: ready.set() if "ready" in data else None)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        observation = pool.submit(run.run)
        try:
            assert ready.wait(8)
        finally:
            run.cancel()
        observation.result(timeout=10)
    assert run.state == RunState.CANCELLED


def test_direct_ssh_query_source_reports_metadata(tmp_path):
    target = tmp_path / "a.txt"
    target.write_bytes(b"123")
    req = json.dumps({"paths": [str(target)], "root": None, "digest": True})
    result = LocalTarget().run((sys.executable, "-c", _QUERY_SOURCE), input=json.dumps({
        "args": [[str(target)]], "kwargs": {"root": None, "digest": True},
    }).encode())
    value = operation_result(result.stdout.decode())
    assert value[0]["status"] == "ok"
    assert value[0]["size"] == 3
    assert len(value[0]["digest"]) == 64


def test_direct_ssh_uses_same_job_type_as_local_direct(tmp_path):
    from kkrunner.client import ExecutionClient
    from kkrunner.runs.run import Run
    local = create_native_run_parts(ExecutionClient(DirectBackend), ExecutionSpec(argv=("true",), file_plan=FilePlan(directory=str(tmp_path))))[0]
    remote = create_native_run_parts(ExecutionClient(DirectBackend, target=LoopbackSshTransport()), 
        ExecutionSpec(argv=("true",), file_plan=FilePlan(directory=str(tmp_path)))
    )[0]
    assert type(local) is Run
    assert type(remote) is Run
    assert local.execution.target.is_local
    assert not remote.execution.target.is_local

def test_direct_ssh_rejects_merged_streams_before_staging(tmp_path):
    root = tmp_path / "local"
    root.mkdir()
    spec = ExecutionSpec(
        argv=(sys.executable, "-c", "print('never launched')"),
        file_plan=FilePlan(
        directory=root,
        output_file=str(root / "combined.log"),
        error_file=str(root / "combined.log"),
        mapping=FileMapping(local_root=str(root), remote_root=str(tmp_path / "remote")),
    ),
    )
    run = ExecutionClient(DirectBackend, target=LoopbackSshTransport()).create_run(spec, tracked=False)
    with pytest.raises(Exception, match="distinct output files"):
        run.run()
    assert not (root / "combined.log").exists()


def test_direct_endpoint_round_trip_and_normalized_identity():
    from kkrunner.targets import target_from_dict
    from kkrunner.targets import require_persistable_target
    from dataclasses import asdict

    transport = SshTarget("user@example.net", options=("-p", "2200"))
    client = ExecutionClient(DirectBackend, target=transport)
    configured = client.backend
    restored = ExecutionClient.from_config(asdict(transport), asdict(configured))
    assert restored.target == transport
    assert restored.backend == configured
    assert isinstance(restored.target, SshTarget)
    assert not restored.target.is_local

    python = SshTarget("user@example.net", python_command=("python3.12",))
    restored_python = ExecutionClient.from_config(asdict(python), asdict(configured))
    assert restored_python.target == python
    assert restored_python.target.python_command == ("python3.12",)


def test_remote_worker_does_not_delete_cache_matched_by_output_glob(tmp_path):
    root = tmp_path
    cache = root / "restart.pot"
    stale = root / "stale.pot"
    cache.write_text("protected")
    stale.write_text("obsolete")
    request = {
        "directory": str(root),
        "argv": [sys.executable, "-c", "print('done')"],
        "output_declarations": [[str(root / "*.pot"), "pattern"]],
        "protected_patterns": [str(root / "restart*.pot")],
    }
    async def run_worker():
        # Keep the control pipe open while the target runs: EOF means SSH
        # disconnection and must cancel a direct process.
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-u", "-c", WORKER_SOURCE, json.dumps({"args": [request], "kwargs": {}}),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(
                asyncio.gather(process.stdout.read(), process.stderr.read()),
                timeout=10,
            )
            code = await asyncio.wait_for(process.wait(), timeout=10)
            return code, out, err
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
            process.stdin.close()

    code, out, err = asyncio.run(run_worker())
    assert code == 0, err.decode()
    assert cache.read_text() == "protected"
    assert not stale.exists()


def test_direct_local_cancel_after_termination_does_not_relabel_success(tmp_path):
    run = ExecutionClient(DirectBackend).create_run(
        ExecutionSpec(
            argv=(sys.executable, "-c", "print('finished')"),
            file_plan=FilePlan(directory=str(tmp_path)),
        ), tracked=False,
    )
    assert run.run().return_code == 0
    run.cancel()
    assert run.state is RunState.FINISHED


def test_direct_ssh_preparation_preserves_spec(tmp_path):
    """Binding a direct backend to SSH never mutates the user's declaration."""
    from kkrunner.client.backend_execution import ExecutionBinding

    spec = ExecutionSpec(argv=("true",), file_plan=FilePlan(directory=tmp_path))
    client = ExecutionClient(DirectBackend, target=LoopbackSshTransport())
    part_job, part_files = create_native_run_parts(client, spec)
    assert isinstance(part_job._binding, ExecutionBinding)
    assert part_job.spec is spec
    assert not hasattr(part_files, "spec")
    assert part_job._binding.target is client.target


def test_remote_staging_keeps_literal_directory_inputs_and_cache(tmp_path):
    from kkrunner import FileSpec
    from kkrunner.files.availability import prepare_target_outputs
    from kkrunner.files.fingerprints import file_fingerprint

    local, remote = tmp_path / "local", tmp_path / "remote"
    for name in ("input[1]", "cache[1]"):
        tree = local / name
        tree.mkdir(parents=True)
        (tree / "data.dat").write_text(name)
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
        directory=local,
        input_files=(FileSpec("input[1]", kind="directory"),),
        cache_files=(FileSpec("cache[1]", kind="directory"),),
        output_files=("**/*.dat",),
        mapping=FileMapping(local_root=local, remote_root=remote),
    ),
    )
    staging_directory, session = mapped_file_session(ExecutionClient(DirectBackend, target=LoopbackSshTransport()), spec.file_plan)
    request, staged_files = file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec)
    for name in ("input[1]", "cache[1]"):
        assert (remote / name / "data.dat").read_text() == name
    assert {entry.remote_path: entry.remote_baseline for entry in staged_files.caches} == {
        str(remote / "cache[1]"): ("directory",),
        str(remote / "cache[1]" / "data.dat"): file_fingerprint(remote / "cache[1]" / "data.dat"),
    }
    stale = remote / "stale.dat"
    stale.write_text("stale")
    prepare_target_outputs(request)
    assert not stale.exists()
    assert (remote / "input[1]" / "data.dat").is_file()
    assert (remote / "cache[1]" / "data.dat").is_file()


@pytest.mark.parametrize("role", ["input_file", "output_file", "error_file"])
def test_remote_file_session_still_rejects_anonymous_named_file_roles(tmp_path, role):
    from io import BytesIO

    spec = ExecutionSpec(("true",), file_plan=FilePlan(directory=tmp_path, **{role: BytesIO()}))
    client = ExecutionClient(DirectBackend, target=LoopbackSshTransport())
    with pytest.raises(ValueError, match="Remote execution requires named files"):
        mapped_file_session(client, spec.file_plan)


@pytest.mark.parametrize("kind", ["file", "directory"])
def test_remote_cleanup_protects_missing_optional_input_declaration(tmp_path, kind):
    from kkrunner import FileSpec
    from kkrunner.files.availability import prepare_target_outputs

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    output = remote / "results"
    output.mkdir(parents=True)
    stale = output / "old.dat"
    stale.write_text("keep until preflight succeeds")
    # The concrete optional input is absent on both filesystems and therefore
    # does not participate in staging. Its declaration remains protected.
    name = "optional[1]" if kind == "directory" else "optional.dat"
    missing = output / name
    spec = ExecutionSpec(
        ("true",),
        file_plan=FilePlan(
        directory=local,
        input_files=(FileSpec("results/" + name, kind=kind, optional=True),),
        output_files=(FileSpec("results", kind="directory"),),
        mapping=FileMapping(local_root=local, remote_root=remote),
    ),
    )
    staging_directory, session = mapped_file_session(ExecutionClient(DirectBackend, target=LoopbackSshTransport()), spec.file_plan)
    request, staged_files = file_session_module.prepare_submission(session.target, session.files, staging_directory, spec=spec)
    assert not missing.exists()
    assert str(missing) in request["protected_files"]
    assert not request["protected_patterns"]
    assert not staged_files.input_versions
    with pytest.raises(ValueError, match="Directory output contains input/cache"):
        prepare_target_outputs(request)
    assert stale.read_text() == "keep until preflight succeeds"


@pytest.mark.parametrize("valid", [False, True])
def test_serial_direct_ssh_validates_without_mpi_rpc(tmp_path, valid):
    from kkrunner.backends.contracts import SubmissionNotStarted
    from kkrunner.backends.support.process import prepare_mpi
    from kkrunner.execution import FailurePhase

    class Target(LoopbackSshTransport):
        async def call_async(self, operation, *args, **kwargs):
            assert operation.resolve() is not prepare_mpi
            return await super().call_async(operation, *args, **kwargs)

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    previous = remote / "result.dat"
    previous.write_text("previous result")
    argv = ((sys.executable, "-c", "from pathlib import Path; Path('result.dat').write_text('new')")
            if valid else (str(remote / "missing-program"),))
    spec = ExecutionSpec(
        argv,
        file_plan=FilePlan(
        directory=local,
        output_files=("result.dat",),
        mapping=FileMapping(local_root=local, remote_root=remote),
    ),
    )
    run = ExecutionClient(DirectBackend, target=Target()).create_run(spec)
    if valid:
        assert run.run().return_code == 0
        assert (local / "result.dat").read_text() == "new"
        assert previous.read_text() == "new"
    else:
        with pytest.raises(SubmissionNotStarted):
            run.run()
        assert run.backend_id is None
        assert run.failure_phase == FailurePhase.LAUNCH
        assert "missing-program" in run.failure_message
        assert previous.read_text() == "previous result"


@pytest.mark.parametrize("valid", [False, True])
def test_direct_ssh_prepares_mpi_inside_execution_stream(tmp_path, valid):
    from kkrunner.backends.support.process import prepare_mpi
    from kkrunner.backends.contracts import SubmissionNotStarted

    class Target(LoopbackSshTransport):
        async def call_async(self, operation, *args, **kwargs):
            assert operation.resolve() is not prepare_mpi
            return await super().call_async(operation, *args, **kwargs)

    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    launcher = (sys.executable, "-c", "import os,sys; os.execv(sys.argv[1], sys.argv[1:])")
    spec = ExecutionSpec(
        (sys.executable, "-c", "print('serial')"),
        mpi_argv=((sys.executable, "-c", "print('parallel')") if valid
                  else (str(remote / "missing-mpi-program"),)),
        mpi=launcher,
        file_plan=FilePlan(
        directory=local,
        output_file="out",
        mapping=FileMapping(local_root=local, remote_root=remote),
    ),
    )
    run = ExecutionClient(DirectBackend, target=Target()).create_run(spec)
    if valid:
        assert run.run().return_code == 0
        assert (local / "out").read_text() == "parallel\n"
    else:
        with pytest.raises(SubmissionNotStarted, match="missing-mpi-program"):
            run.run()
        assert run.backend_id is None
