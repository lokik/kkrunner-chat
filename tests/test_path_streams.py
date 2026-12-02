"""Path-valued specs work without application-owned pre-opened handles."""

from tests._helpers import capture_stream

from tests._helpers import execution_configuration, configured_run

import sys

import pytest

from kkrunner import ExecutionSpec

from kkrunner.files import FileMapping
from kkrunner.backends import DirectBackend, SupervisedBackend
from kkrunner.targets import SshTarget


@pytest.mark.parametrize("detached, borrowed_role, remote", [
    (False, None, False), (True, None, False), (False, "out", False),
    (True, "err", False), (False, None, True),
])
def test_direct_merged_named_output(tmp_path, detached, borrowed_role, remote):
    from contextlib import nullcontext

    path = tmp_path / "nested" / "out"
    path.parent.mkdir()
    path.write_bytes(b"old\n")
    alias = tmp_path / "previous"
    alias.hardlink_to(path)
    with path.open("wb") if borrowed_role else nullcontext() as handle, alias.open("rb") as previous:
        spec = ExecutionSpec.from_declarations(
            (sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr)"),
            directory=tmp_path, output_file=handle if borrowed_role == "out" else path,
            error_file=handle if borrowed_role == "err" else "nested/out")
        if remote:
            from .transfer_helpers import LoopbackSshTransport
            # The SSH backend cannot merge its two named streams.
            spec = ExecutionSpec.from_declarations(spec.argv, directory=tmp_path,
                output_file=path, error_file=path, mapping=FileMapping(tmp_path, tmp_path / "remote"))
            run = configured_run(execution_configuration(DirectBackend, target=LoopbackSshTransport()), spec)
            with pytest.raises(Exception, match="distinct output files"):
                run.run()
            assert previous.read() == path.read_bytes() == b"old\n"
            assert not (tmp_path / "remote").exists()
            return
        run = configured_run(execution_configuration(DirectBackend), spec, detached=detached)
        assert run.run().return_code == 0
        assert sorted(path.read_bytes().splitlines()) == [b"err", b"out"]
        if borrowed_role:
            assert handle.closed and path.samefile(alias)
        else:
            assert previous.read() == alias.read_bytes() == b"old\n"
            assert not path.samefile(alias)


@pytest.mark.parametrize("remote,backend,detached,subscription", [
    (False, SupervisedBackend, False, "never"),
    (True, SupervisedBackend, False, "during"),
    (True, SupervisedBackend, False, "live"),
    (False, SupervisedBackend, True, "accepted"),
    (False, SupervisedBackend, True, "replay"),
    (True, DirectBackend, True, "submitted"),
    (True, DirectBackend, True, "never"),
    (False, DirectBackend, True, "before"),
    (True, DirectBackend, True, "during"),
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
            assert operation.backend is not None, "A drained subscription needs no terminal file replay"
            def record(data, kind, offset=None):
                observed.append((kind, data))
                on_output(data, kind, offset)
            return await super().open_call(operation, request, record, **options)

    class TracedLocal(Trace, LocalTarget):
        pass

    class TracedSsh(Trace, SshTarget):
        def _command(self, argv, cwd=None):
            assert cwd is None
            return tuple(argv)

    target = TracedSsh("loopback", python_command=(sys.executable,)) if remote else TracedLocal()
    replay = subscription == "replay"
    live = subscription == "live"
    spec = ExecutionSpec.from_declarations(
        (sys.executable, "-c",
         "from pathlib import Path; import sys, time; print('ready', flush=True); "
         + ("print('live-before', file=sys.stderr, flush=True); " if replay or live else "")
         + "Path('started').touch(); "
         + "exec('while not Path(\"release\").exists(): time.sleep(.01)'); print('done'); "
         + ("print('live-after', file=sys.stderr, flush=True)" if replay or live else "pass")),
        directory=local,
        output_file=None if live else "stdout.txt",
        mapping=FileMapping(local_root=local, remote_root=target_root) if remote else FileMapping(),
    )
    ready = Event()
    received = []

    def listener(text, kind):
        received.append((text, kind))
        if kind == "out" and "ready" in "".join(text for text, channel in received if channel == "out"):
            ready.set()

    client = execution_configuration(backend, target=target)
    from concurrent.futures import ThreadPoolExecutor

    run = configured_run(client, 
        spec, tracked=False, detached=detached,
        output_listener=listener if subscription in ("before", "replay", "live") else None,
    )
    cursors = []
    if replay:
        from kkrunner import Run
        original = Run._configure_observation

        def configure(self, **kwargs):
            options = original(self, **kwargs)
            cursors.append((options["stdout_offset"], options["stderr_offset"]))
            return options

        monkeypatch.setattr(Run, "_configure_observation", configure)
    if subscription in ("submitted", "replay"):
        run.submit()
        assert not observed
        if replay:
            deadline = time.monotonic() + 5
            while not (target_root / "started").exists():
                assert time.monotonic() < deadline
                time.sleep(.01)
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
            while (not (target_root / "started").exists() if live else
                   not (target_root / "stdout.txt").exists() or
                   (target_root / "stdout.txt").read_bytes() != b"ready\n"):
                assert time.monotonic() < deadline
                time.sleep(.01)
            if subscription not in ("before", "accepted", "replay", "live"):
                assert observed == []
            if subscription == "during":
                run.add_output_listener(listener)
            if subscription in ("before", "during", "accepted", "replay", "live"):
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
    if live:
        assert not (local / "stdout.txt").exists()
        assert "".join(text for text, kind in received if kind == "err") == "live-before\nlive-after\n"
    else:
        assert (local / "stdout.txt").read_bytes() == b"ready\ndone\n"
    if subscription in ("before", "during", "accepted", "replay", "live"):
        assert "".join(text for text, kind in received if kind == "out") == "ready\ndone\n"
        assert b"".join(data for kind, data in observed if kind == "out") == b"ready\ndone\n"
    else:
        assert observed == []
    if replay:
        assert cursors == [(0, 0), (0, None)]
        assert run.spec is None
        assert "live-after\n" in "".join(text for text, kind in received if kind == "err")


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
