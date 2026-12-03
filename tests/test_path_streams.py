from tests._helpers import wait_until, released_call
"""Path-valued specs work without application-owned pre-opened handles."""

from tests._helpers import execution_configuration, configured_run

import sys

import pytest

from kkrunner import ExecutionSpec

from kkrunner.files import FileMapping
from kkrunner.backends import DirectBackend, SupervisedBackend
from kkrunner.targets import SshTarget


@pytest.mark.parametrize("detached, borrowed_role", [
    (False, None), (True, None), (False, "out"), (True, "err"), (False, "symlink"),
])
def test_direct_merged_named_output(tmp_path, monkeypatch, detached, borrowed_role):
    from contextlib import nullcontext

    path = tmp_path / "nested" / "out"
    path.parent.mkdir()
    path.write_bytes(b"old\n")
    alias = tmp_path / "previous"
    alias.hardlink_to(path)
    symlink = borrowed_role == "symlink"
    original = path
    if symlink:
        import os
        from kkrunner.files.streams import open_new_output

        path = path.with_name("link")
        path.symlink_to(original)
        def fail(*args):
            raise PermissionError("cannot publish new output")

        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", fail)
            with pytest.raises(PermissionError, match="cannot publish new output"):
                open_new_output(path)
        assert set(path.parent.iterdir()) == {original, path}
        assert original.read_bytes() == alias.read_bytes() == b"old\n"
    primary, stdin = tmp_path / "input.pot", tmp_path / "input.txt"
    primary.write_text("potential")
    stdin.write_text("out")
    with path.open("wb") if borrowed_role in ("out", "err") else nullcontext() as handle, alias.open("rb") as previous:
        spec = ExecutionSpec.from_declarations(
            (sys.executable, "-c", "import sys; from pathlib import Path; "
             "assert Path('input.pot').read_text() == 'potential'; print(sys.stdin.read()); print('err', file=sys.stderr)"),
            directory=tmp_path, input_file=primary, stdin=stdin, output_file=handle if borrowed_role == "out" else path,
            error_file=handle if borrowed_role == "err" else str(path.relative_to(tmp_path)))
        if not detached and borrowed_role is None:
            from .transfer_helpers import LoopbackSshTransport
            remote_spec = ExecutionSpec.from_declarations(spec.argv, directory=tmp_path,
                output_file=path, error_file=path, mapping=FileMapping(tmp_path, tmp_path / "remote"))
            with pytest.raises(ValueError, match="distinct output files"):
                configured_run(execution_configuration(DirectBackend, target=LoopbackSshTransport()), remote_spec).run()
            assert path.read_bytes() == b"old\n" and not (tmp_path / "remote").exists()
        run = configured_run(execution_configuration(DirectBackend), spec, detached=detached)
        assert run.run().return_code == 0
        assert sorted(path.read_bytes().splitlines()) == [b"err", b"out"]
        assert primary.read_text() == "potential" and stdin.read_text() == "out"
        if handle is not None:
            assert handle.closed and path.samefile(alias)
        else:
            assert previous.read() == alias.read_bytes() == b"old\n"
            assert not path.samefile(alias)
        if symlink:
            assert path.is_symlink() and original.read_bytes() == path.read_bytes()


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
    (False, DirectBackend, False, "receiver_failure"),
    (False, DirectBackend, True, "stop"),
    (False, DirectBackend, False, "stop"),
    (False, SupervisedBackend, False, "stop"),
    *(pytest.param(False, backend, False, mode, marks=pytest.mark.skipif(
        not sys.platform.startswith("linux"), reason="Direct status requires verifiable process identity"))
      for backend in (DirectBackend, SupervisedBackend) for mode in ("stalled", "stalled-tracked")),
])
def test_client_requests_named_output_only_for_a_listener(tmp_path, monkeypatch, remote, backend, detached, subscription, caplog):
    from threading import Event
    import time
    from kkrunner.targets import LocalTarget
    from kkrunner import RunManager, MemoryRunStore, RunStore, RunState, RunFileState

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
                if subscription == "receiver_failure":
                    ready.set()
                    raise RuntimeError("output receiver failed")
                on_output(data, kind, offset)
            return await super().open_call(operation, request, record, **options)

    class TracedLocal(Trace, LocalTarget):
        pass

    class TracedSsh(Trace, SshTarget):
        def _command(self, argv, cwd=None):
            assert cwd is None
            return tuple(argv)

    stop = subscription == "stop"
    stalled = subscription.startswith("stalled")
    manager = (RunManager(RunStore(tmp_path / "runs")) if subscription == "stalled-tracked" else
               RunManager(MemoryRunStore()) if stop and detached else False)
    target = TracedSsh("loopback", python_command=(sys.executable,)) if remote else LocalTarget() if stop or stalled else TracedLocal()
    replay = subscription == "replay"
    live = subscription == "live"
    spec = ExecutionSpec.from_declarations(
        (sys.executable, "-c",
         "from pathlib import Path; import sys, time; print('ready', flush=True); "
         + ("print('live-before', file=sys.stderr, flush=True); " if replay or live else "")
         + "Path('started').touch(); "
         + "exec('while not Path(\"release\").exists(): time.sleep(.01)'); print('done'); "
         + "Path('completed').touch(); "
         + ("print('live-after', file=sys.stderr, flush=True)" if replay or live else "raise SystemExit(7)" if stalled else "pass")),
        directory=local,
        output_file=None if live else "stdout.txt",
        mapping=FileMapping(local_root=local, remote_root=target_root) if remote else FileMapping(),
    )
    ready, resume_listener = Event(), Event()
    received = []

    def listener(text, kind):
        received.append((text, kind))
        if kind == "out" and "ready" in "".join(text for text, channel in received if channel == "out"):
            ready.set()
            if stalled:
                assert resume_listener.wait(10), "Listener was not released"

    client = execution_configuration(backend, target=target)
    from concurrent.futures import ThreadPoolExecutor

    run = configured_run(client, 
        spec, tracked=manager, detached=detached,
        output_listener=listener if stop or stalled or subscription in ("before", "replay", "live", "receiver_failure") else None,
    )
    cursors = []
    if replay:
        from kkrunner.runs import run as run_module
        original = run_module.output_options

        def configure(*args, **kwargs):
            options = original(*args, **kwargs)
            cursors.append((options["stdout_offset"], options["stderr_offset"]))
            return options

        monkeypatch.setattr(run_module, "output_options", configure)
    if subscription in ("submitted", "replay"):
        run.submit()
        assert not observed
        if replay:
            wait_until((target_root / "started").exists)
        drive = run.wait
    elif subscription == "accepted":
        def drive():
            return run.run(on_submitted=lambda current: current.add_output_listener(listener))
    else:
        drive = run.run

    def release():
        (target_root / "release").touch()
        resume_listener.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with released_call(pool, release, drive) as observation:
            wait_until(lambda: (target_root / "started").exists() if live else
                       (target_root / "stdout.txt").exists() and
                       (target_root / "stdout.txt").read_bytes() == b"ready\n")
            if not stop and subscription not in ("before", "accepted", "replay", "live", "receiver_failure"):
                assert observed == []
            if subscription == "during":
                run.add_output_listener(listener)
            if stop or stalled or subscription in ("before", "during", "accepted", "replay", "live", "receiver_failure"):
                assert ready.wait(5)
            if stalled:
                assert run.refresh() == RunState.RUNNING
                (target_root / "release").touch()
                wait_until(lambda: run.refresh().is_terminal, message="Native exit was not observable")
                assert run.state.is_terminal and run.record.is_active
                assert run.file_state in (RunFileState.WAITING, RunFileState.FINALIZING)
                assert not observation.done()
                if manager:
                    assert manager.store.get(run.id).state.is_terminal
            if stop:
                run.stop_observation()
                run.stop_observation()
                if detached:
                    assert observation.result(timeout=5).return_code is None and run.state == RunState.UNKNOWN
                    saved = manager.store.get(run.id)
                    assert saved.execution.backend_id
                    run.close()
                    assert manager.store.get(run.id) == saved
                    assert not (local / "completed").exists()
        outcome = observation.result(timeout=10)
    if stalled:
        assert outcome.return_code == 7 and run.state == run.refresh() == RunState.FAILED
        return
    if stop:
        assert outcome.return_code == (None if detached else 0)
        assert run.state == (RunState.UNKNOWN if detached else RunState.FINISHED)
        assert "done" not in "".join(text for text, _ in received)
        wait_until(lambda: (local / "completed").exists() and (local / "stdout.txt").read_bytes() == b"ready\ndone\n")
        return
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
    elif subscription == "receiver_failure":
        assert "output receiver failed" in caplog.text
        assert observed and not received
    else:
        assert observed == []
    if replay:
        assert cursors == [(0, 0), (0, None)]
        assert run.spec is None
        assert "live-after\n" in "".join(text for text, kind in received if kind == "err")
