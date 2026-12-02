"""Path-valued specs work without application-owned pre-opened handles."""

from tests._helpers import capture_stream

from tests._helpers import execution_configuration, configured_run

import sys

import pytest

from kkrunner import ExecutionSpec, Run

from kkrunner.files import FileMapping
from kkrunner.backends import DirectBackend, SupervisedBackend
from kkrunner.targets import SshTarget


@pytest.mark.parametrize("backend, remote, stored, borrowed", [
    *((DirectBackend, False, roles, True) for roles in ("", "out", "err", "outerr")),
    (DirectBackend, False, "outerr", False),
    (DirectBackend, True, "outerr", False),
    (DirectBackend, True, "", False),
    (SupervisedBackend, False, "outerr", False),
    (SupervisedBackend, False, "", False),
    (SupervisedBackend, True, "outerr", False),
    (SupervisedBackend, True, "", False),
])
def test_real_run_streams_and_files_across_backends_and_targets(
    tmp_path, monkeypatch, backend, remote, stored, borrowed,
):
    from contextlib import ExitStack
    from kkrunner import RunState
    from kkrunner.targets import LocalTarget
    from .test_ssh_direct import LoopbackSshTransport

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    local = tmp_path / "local" / "job"
    target_root = tmp_path / "target" if remote else local
    local.mkdir(parents=True)
    target_root.mkdir(exist_ok=True)
    (local / "primary.txt").write_text("main input is not stdin")
    (local / "input.txt").write_text("answer")
    (local / "start.pot").write_text("potential")
    target = LoopbackSshTransport() if remote else LocalTarget()
    mapping = FileMapping(local, target_root) if remote else FileMapping()
    client = execution_configuration(backend, target=target)
    paths = {kind: local / name for kind, name in (("out", "stdout.txt"), ("err", "stderr.txt"))}
    for message in (("first", "second") if remote and stored else ("first",)):
        expected = {"out": f"{message}:answer:potential\n", "err": "diagnostic\n"}
        seen = {"out": [], "err": []}
        with ExitStack() as stack:
            handles = {kind: (stack.enter_context(path.open("wb")) if borrowed else path.name)
                       for kind, path in paths.items() if kind in stored}
            spec = ExecutionSpec.from_declarations(
                (sys.executable, "-c",
                 "import sys; from pathlib import Path; "
                 f"print({message!r} + ':' + sys.stdin.read() + ':' + Path('start.pot').read_text()); "
                 "print('diagnostic', file=sys.stderr); Path('answer.dat').write_text('42')"),
                directory=local, input_file="primary.txt", stdin="input.txt",
                input_files=("start.pot",), output_files=("answer.dat",),
                output_file=handles.get("out"), error_file=handles.get("err"), mapping=mapping,
            )
            run = configured_run(client, spec, tracked=False,
                                 output_listener=lambda text, kind: seen[kind].append(text))
            assert run.spec is spec
            if not borrowed and message == "first":
                assert not any(path.exists() for path in paths.values())
            outcome = run.run()
            assert outcome.return_code == 0 and run.state is RunState.FINISHED
            assert run.backend_id and run.spec is None
            assert run.record.execution.backend.implementation is backend
            assert {kind: "".join(parts) for kind, parts in seen.items()} == expected
            for kind, role in (("out", "stdout"), ("err", "stderr")):
                path = paths[kind]
                entry = getattr(run.record.files.outputs, role)
                assert path.exists() is (kind in stored)
                assert (entry is not None) is (kind in stored)
                if kind in stored:
                    assert entry.local_path == str(path)
                    assert path.read_text() == (target_root / path.name).read_text() == expected[kind]
                    if borrowed:
                        assert handles[kind].closed
            assert (local / "answer.dat").read_text() == (target_root / "answer.dat").read_text() == "42"
            assert (target_root / "start.pot").read_text() == "potential"
            if remote:
                assert not any(target_root.glob("stdout")) and not any(target_root.glob("stderr"))


@pytest.mark.parametrize("detached", [False, True])
@pytest.mark.parametrize("borrowed_role, merged", [(None, False), (None, True), ("out", True), ("err", True), ("out", False)])
def test_direct_named_output_replaces_only_owned_paths(tmp_path, detached, borrowed_role, merged):
    import os
    from contextlib import ExitStack

    path = tmp_path / "nested" / "out"
    path.parent.mkdir()
    path.write_bytes(b"old\n")
    alias = tmp_path / "alias"
    with ExitStack() as stack:
        previous = stack.enter_context(path.open("rb"))
        os.link(path, alias)
        handle = stack.enter_context(path.open("wb")) if borrowed_role else None
        stdout = handle if borrowed_role == "out" else path
        stderr = handle if borrowed_role == "err" else "nested/out" if merged else None
        if not merged and borrowed_role == "err":
            stdout = None
        spec = ExecutionSpec.from_declarations(
            (sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr)"),
            directory=tmp_path, output_file=stdout, error_file=stderr,
        )
        run = configured_run(execution_configuration(DirectBackend), spec, detached=detached)
        assert run.run().return_code == 0
        expected = [b"err", b"out"] if merged else [b"err" if borrowed_role == "err" else b"out"]
        assert sorted(path.read_bytes().splitlines()) == expected
        if handle is None:
            assert previous.read() == alias.read_bytes() == b"old\n"
            assert not os.path.samefile(path, alias)
        else:
            assert handle.closed
            assert os.path.samefile(path, alias)


def test_remote_live_observation_does_not_touch_local_files(tmp_path, monkeypatch):
    from threading import Event
    from kkrunner.backends import SupervisedBackend

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()

    class LoopbackSshTransport(SshTarget):
        def __init__(self):
            super().__init__("loopback", python_command=(sys.executable,))

        def _command(self, argv, cwd=None):
            assert cwd is None
            return tuple(argv)

    (local / "stdout.txt").write_text("old")
    ready = Event()
    client = execution_configuration(SupervisedBackend, target=LoopbackSshTransport())
    spec = ExecutionSpec.from_declarations(
        [sys.executable, "-c",
         "from pathlib import Path; import time; print('ready', flush=True); "
         "exec('while not Path(\"release\").exists(): time.sleep(.01)'); print('done')"],
        directory=local,
        output_file="stdout.txt",
        error_file="stderr.txt",
        mapping=FileMapping(local_root=local, remote_root=remote),
    )
    run = configured_run(client, spec, tracked=False,
                            output_listener=lambda text, kind: ready.set() if "ready" in text else None)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        observed = pool.submit(run.run)
        try:
            assert ready.wait(5)
            assert (local / "stdout.txt").read_text() == "old"
            assert not (local / "stderr.txt").exists()
            assert (remote / "stdout.txt").read_text() == "ready\n"
        finally:
            (remote / "release").touch()
        outcome = observed.result(timeout=10)
    assert outcome.return_code == 0
    assert (local / "stdout.txt").read_text() == "ready\ndone\n"
    assert (local / "stderr.txt").read_bytes() == b""


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("backend,detached,subscription", [
    (SupervisedBackend, False, "never"),
    (SupervisedBackend, False, "during"),
    (SupervisedBackend, True, "submitted"),
    (DirectBackend, True, "submitted"),
    (SupervisedBackend, True, "during"),
    (DirectBackend, True, "never"),
    (DirectBackend, True, "before"),
    (DirectBackend, True, "during"),
    (DirectBackend, True, "accepted"),
    (SupervisedBackend, True, "accepted"),
])
def test_client_requests_named_output_only_for_a_listener(tmp_path, monkeypatch, remote, backend, detached, subscription):
    from threading import Event
    import time
    from kkrunner.targets import LocalTarget

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))
    local = tmp_path / "local"
    local.mkdir()
    target_root = tmp_path / "remote" if remote else local
    target_root.mkdir(exist_ok=True)
    observed = []

    class Trace:
        async def open_call(self, operation, request, on_output, **options):
            def record(data, kind, offset=None):
                observed.append((kind, data))
                on_output(data, kind, offset)
            return await super().open_call(operation, request, record, **options)

        async def follow(self, operation, identity, on_output, **options):
            assert operation.backend is not None, "A drained subscription needs no terminal file replay"
            def record(data, kind, offset=None):
                observed.append((kind, data))
                on_output(data, kind, offset)
            return await super().follow(operation, identity, record, **options)

    class TracedLocal(Trace, LocalTarget):
        pass

    class TracedSsh(Trace, SshTarget):
        def _command(self, argv, cwd=None):
            assert cwd is None
            return tuple(argv)

    target = TracedSsh("loopback", python_command=(sys.executable,)) if remote else TracedLocal()
    spec = ExecutionSpec.from_declarations(
        (sys.executable, "-c",
         "from pathlib import Path; import time; print('ready', flush=True); "
         "exec('while not Path(\"release\").exists(): time.sleep(.01)'); print('done')"),
        directory=local,
        output_file="stdout.txt",
        mapping=FileMapping(local_root=local, remote_root=target_root) if remote else FileMapping(),
    )
    ready = Event()
    received = []

    def listener(text, kind):
        received.append(text)
        if "ready" in text:
            ready.set()

    client = execution_configuration(backend, target=target)
    from concurrent.futures import ThreadPoolExecutor

    run = configured_run(client, 
        spec, tracked=False, detached=detached,
        output_listener=listener if subscription == "before" else None,
    )
    if subscription == "submitted":
        run.submit()
        drive = run.wait
    elif subscription == "accepted":
        def drive():
            return run.run(on_submitted=lambda current: current.add_output_listener(listener))
    else:
        drive = run.run

    with ThreadPoolExecutor(max_workers=1) as pool:
        observation = pool.submit(drive)
        try:
            deadline = time.monotonic() + 5
            while not (target_root / "stdout.txt").exists() or (
                (target_root / "stdout.txt").read_bytes() != b"ready\n"
            ):
                assert time.monotonic() < deadline
                time.sleep(.01)
            if subscription not in ("before", "accepted"):
                assert observed == []
            if subscription == "during":
                run.add_output_listener(listener)
            if subscription in ("before", "during", "accepted"):
                assert ready.wait(5)
        finally:
            (target_root / "release").touch()
        outcome = observation.result(timeout=10)
    if backend is DirectBackend and subscription == "submitted":
        # Independent Direct submission discards the live invocation, even
        # locally. Reattachment observes liveness, not a native exit receipt.
        assert outcome.return_code is None
    else:
        assert outcome.return_code == 0
    assert (local / "stdout.txt").read_bytes() == b"ready\ndone\n"
    if subscription in ("before", "during", "accepted"):
        assert "".join(received) == "ready\ndone\n"
        assert b"".join(data for kind, data in observed if kind == "out") == b"ready\ndone\n"
    else:
        assert observed == []



def test_detached_direct_restarts_failed_file_reader(tmp_path, monkeypatch):
    import asyncio
    import io
    from kkrunner.support import growing_file_tail

    async def check():
        failed = asyncio.Event()
        received = asyncio.Event()
        original = growing_file_tail.read_output_chunks
        path = tmp_path / "out"
        release = tmp_path / "release"

        def read(*args, **kwargs):
            if not failed.is_set():
                failed.set()
                raise PermissionError("cannot read output")
            return original(*args, **kwargs)

        class Sink(io.BytesIO):
            def write(self, data):
                count = super().write(data)
                received.set()
                return count

        monkeypatch.setattr(growing_file_tail, "read_output_chunks", read)
        control = asyncio.StreamReader()
        out = Sink()
        task = asyncio.create_task(capture_stream(DirectBackend.stream,
            {
                "directory": str(tmp_path),
                "argv": [sys.executable, "-c",
                         "from pathlib import Path; import time; print('first', flush=True); "
                         "exec('while not Path(\\\"release\\\").exists(): time.sleep(.01)'); print('last')"],
                "detached": True,
                "output_file": str(path),
            },
            stdout=out, stderr=io.BytesIO(), control=control,
        ))
        try:
            await asyncio.wait_for(failed.wait(), 3)
            assert not task.done()
            control.feed_data(b"unfollow\nfollow\n")
            await asyncio.wait_for(received.wait(), 3)
            assert out.getvalue() == b"first\n"
            release.touch()
            facts = await asyncio.wait_for(task, 5)
            assert facts["state"] == "finished"
            assert facts["return_code"] == 0
            assert facts["output_drained"] is True
            assert facts["output_error"] == "cannot read output"
            assert out.getvalue() == path.read_bytes() == b"first\nlast\n"
        finally:
            release.touch()
            if not task.done():
                await asyncio.wait_for(task, 5)

    asyncio.run(check())


def test_shared_workspace_disables_all_file_transfers(tmp_path, monkeypatch):
    from kkrunner.backends import SupervisedBackend

    monkeypatch.setenv("KKRunner_REMOTE_STATE_DIR", str(tmp_path / "state"))

    from .test_ssh_direct import LoopbackSshTransport
    from kkrunner.files import transport

    def unexpected(*args, **kwargs):
        pytest.fail("Shared filesystem does not require file transfers")

    monkeypatch.setattr(transport, "get_files", unexpected)
    monkeypatch.setattr(transport, "put_files", unexpected)
    client = execution_configuration(SupervisedBackend, target=LoopbackSshTransport())
    spec = ExecutionSpec.from_declarations(
        [sys.executable, "-c",
         "from pathlib import Path; print('out'); Path('result.dat').write_text('result'); "
         "Path('cache.dat').write_text('cache'); Path('restart-a.dat').write_text('restart')"],
        directory=tmp_path,
        output_file="stdout.txt",
        output_files=("result.dat",),
        cache_files=("cache.dat", "restart-*.dat"),
        mapping=FileMapping(local_root=tmp_path, remote_root=tmp_path, shared_filesystem=True),
        input_sync="never",
        output_sync="never",
    )
    run = configured_run(client, spec, tracked=False)
    assert run.run().return_code == 0
    assert (tmp_path / "stdout.txt").read_text() == "out\n"
    assert (tmp_path / "result.dat").read_text() == "result"
    assert (tmp_path / "cache.dat").read_text() == "cache"
    assert (tmp_path / "restart-a.dat").read_text() == "restart"
    assert all(entry.availability_state == "available" for _, entries in run.record.files.outputs.result_groups() for entry in entries)
