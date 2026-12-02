"""Native Slurm submission, batch status, recovery and observation."""

from kkrunner.runs.records import RunRecord
from tests._helpers import reserve_submitting
import asyncio
import io
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from kkrunner import ExecutionSpec, RunState, SlurmBackend
from kkrunner.backends.contracts import SubmissionNotStarted
from kkrunner.backends.config import BackendConfig
from kkrunner.runs import ExecutionMetadata, WorkingDirectory
from kkrunner.backends.implementations.slurm import scheduler as slurm
from kkrunner.backends.support.messages import status_reply
from kkrunner.client import slurm as waits
from kkrunner.client.backend_execution import follow_native
from kkrunner.client.output import OutputObservers
from kkrunner.execution import ExecutionStatus, FailurePhase, MpiSpec
from kkrunner.remote.handles import encode_handle
from kkrunner.backends.implementations.slurm.backend import decode_slurm_handle
from kkrunner.support.client_loop import run_on_client_loop_sync
from kkrunner.targets import LocalTarget
from tests._helpers import local_execution_request


def name(native_id="123"):
    return slurm.submission_marker("run-" + native_id)


def handle(native_id="123", cluster=None, *, job_name=None):
    return encode_handle("slurm", {"native_id": native_id, "cluster": cluster,
                          "name": job_name or name(native_id)})


def request_at(tmp_path, **kwargs):
    return local_execution_request(ExecutionSpec.from_declarations(
        ("program", "argument with spaces", "'quoted'"),directory=str(tmp_path), **kwargs))


def test_native_submit_passes_script_on_stdin_without_auxiliary_files(monkeypatch, tmp_path):
    request = request_at(tmp_path, output_file="run%output", error_file="run.err")
    request["submission_key"] = "run-123"
    request["backend_options"] = {"cluster": "test"}
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(stdout="123;test\n")

    monkeypatch.setattr(subprocess, "run", run)
    reply = SlurmBackend.submit(request)
    argv, kwargs = calls[0]
    assert argv[:3] == ("sbatch", "-M", "test")
    assert "--parsable" in argv
    assert "--ntasks=1" in argv
    assert "--open-mode=append" in argv
    assert "--job-name=" + name() in argv
    assert "--output=" + str(tmp_path / "run%%output") in argv
    assert "--error=" + str(tmp_path / "run.err") in argv
    assert shlex.split(kwargs["input"].splitlines()[1]) == [
        "exec", "program", "argument with spaces", "'quoted'",
    ]
    assert decode_slurm_handle(reply["remote_id"]) == ("test", ("123", name()))
    assert reply["state"] == "queued"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run%output", "run.err"]


def test_slurm_script_propagates_application_exit_code(monkeypatch, tmp_path):
    from kkrunner.backends.implementations.slurm.backend import _submission

    request = local_execution_request(ExecutionSpec.from_declarations(
        (sys.executable, "-c", "import sys; sys.exit(7)"),directory=tmp_path))
    _, script = _submission(request, {"cluster": None}, "kkrunner:test")
    assert subprocess.run(["/bin/sh"], input=script, text=True).returncode == 7


def test_batch_status_uses_one_queue_and_one_accounting_query(monkeypatch):
    calls = []
    def output(argv):
        calls.append(argv)
        if argv[0] == "squeue":
            return f"1|{name('1')}|RUNNING\n2|{name('2')}|PENDING\n"
        if argv[0] == "scontrol":
            return ""
        assert argv[0] == "sacct"
        assert argv[argv.index("-j") + 1] == "3,4,5"
        return (f"3|{name('3')}|COMPLETED|0:0|2026-10-13T08:00:00\n"
                f"4|{name('4')}|FAILED|7:0|2026-10-13T08:00:00\n"
                f"5|{name('5')}|CANCELLED by 1000|0:15|2026-10-13T08:00:00\n")
    monkeypatch.setattr(slurm, "_scheduler_output", output)
    replies = SlurmBackend.status([handle(str(i)) for i in [3, 1, 2, 4, 5, 1]])
    assert [r["state"] for r in replies] == ["finished", "running", "queued", "failed", "cancelled", "running"]
    assert [r["return_code"] for r in replies] == [0, None, None, 7, -15, None]
    assert [args[0] for args in calls] == ["squeue", "scontrol", "sacct"]


@pytest.mark.parametrize("exit_code, state, code", [
    ("", "finished", None), ("0:0", "finished", 0), ("7:0", "failed", 7),
    ("0:9", "failed", -9), ("invalid", "finished", None),
])
def test_slurm_exit_code_is_never_invented(monkeypatch, exit_code, state, code):
    monkeypatch.setattr(slurm, "_scheduler_output", lambda argv:
                        f"123|{name()}|COMPLETED|{exit_code}|2026-10-13T08:00:00\n" if argv[0] == "sacct" else "")
    facts = SlurmBackend.status([handle()])[0]
    assert (facts["state"], facts["return_code"]) == (state, code)


def test_queue_outage_is_not_a_terminal_job_or_per_job_fallback(monkeypatch):
    calls = []
    def output(argv):
        calls.append(argv[0])
        raise subprocess.CalledProcessError(1, argv)
    monkeypatch.setattr(slurm, "_scheduler_output", output)
    assert all(r["state"] == "unknown" for r in SlurmBackend.status([handle("1"), handle("2")]))
    assert calls == ["squeue"]


@pytest.mark.parametrize("recycled", [False, True])
def test_cancel_acceptance_preserves_observed_native_identity_and_state(monkeypatch, recycled):
    calls = []
    marker = "other-job" if recycled else name()

    def output(argv):
        calls.append(argv)
        if argv[0] == "scancel":
            assert argv == ("scancel", "--ctld", "--job-name=" + name(), "123")
            return ""
        if argv[0] == "squeue":
            return f"123|{marker}|RUNNING\n"
        assert recycled
        if argv[0] == "scontrol":
            return "JobId=123 JobName=other-job JobState=RUNNING ExitCode=0:0"
        assert argv[0] == "sacct"
        return "123|other-job|COMPLETED|0:0|2026-10-13T08:00:00\n"

    monkeypatch.setattr(slurm, "_scheduler_output", output)
    expected = "unknown" if recycled else "running"
    assert SlurmBackend.status([handle()])[0]["state"] == expected
    assert SlurmBackend.cancel(handle())["state"] == expected
    assert sum(argv[0] == "scancel" for argv in calls) == 1


def test_controller_fallback_is_batched_and_precedes_stale_accounting(monkeypatch):
    calls = []

    def output(argv):
        calls.append(argv[0])
        if argv[0] == "squeue":
            return ""
        assert argv[0] == "scontrol"
        return (f"JobId=1 JobName={name('1')} JobState=RUNNING ExitCode=0:0\n"
                f"JobId=2 JobName={name('2')} JobState=COMPLETED ExitCode=7:0\n")

    monkeypatch.setattr(slurm, "_scheduler_output", output)
    facts = SlurmBackend.status([handle("1"), handle("2")])
    assert [(f["state"], f["return_code"]) for f in facts] == [("running", None), ("failed", 7)]
    assert calls == ["squeue", "scontrol"]


def test_waiters_across_threads_share_one_scheduler_batch(monkeypatch):
    calls = []
    barrier = threading.Barrier(2)
    monkeypatch.setattr(waits, "_INITIAL_BATCH_DELAY", 0.2)
    monkeypatch.setattr(waits, "_POLL_INTERVAL", 0.02)

    async def call(self, operation, ids):
        calls.append(set(ids))
        return [status_reply(RunState.FINISHED, 0) for _ in ids]

    monkeypatch.setattr(LocalTarget, "call_async", call)
    def wait(identity):
        barrier.wait(timeout=2)
        return run_on_client_loop_sync(asyncio.wait_for, waits.follow_slurm(LocalTarget(), identity, lambda *_: None), 3)

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = [pool.submit(wait, handle(str(i))) for i in (1, 2)]
        assert a.result(timeout=4)[0].return_code == b.result(timeout=4)[0].return_code == 0
    assert calls == [{handle("1"), handle("2")}]


@pytest.mark.parametrize("transport_error", [None, OSError, subprocess.SubprocessError])
def test_unknown_wait_is_bounded_and_does_not_invent_completion(monkeypatch, transport_error):
    calls = []
    monkeypatch.setattr(waits, "_POLL_INTERVAL", 0.01)
    monkeypatch.setattr(waits, "_INITIAL_BATCH_DELAY", 0)
    async def call(self, operation, ids):
        calls.append(ids)
        if transport_error is not None:
            raise transport_error("transport unavailable")
        return [status_reply(RunState.UNKNOWN) for _ in ids]
    monkeypatch.setattr(LocalTarget, "call_async", call)
    status, delivery = run_on_client_loop_sync(asyncio.wait_for, waits.follow_slurm(LocalTarget(), handle(), lambda *_: None), 2)
    assert status.state == RunState.UNKNOWN and not delivery
    assert len(calls) == 2
    if transport_error is not None:
        assert "transport unavailable" in status.message


@pytest.mark.parametrize("queue_state, expected, commands", [
    ("RUNNING", RunState.RUNNING, ["squeue"]),
    ("PENDING", RunState.QUEUED, ["squeue"]),
    ("COMPLETED", RunState.FINISHED, ["squeue", "squeue", "scontrol"]),
])
def test_refresh_reuses_live_slurm_recovery_status(tmp_path, monkeypatch, queue_state, expected, commands):
    from kkrunner import RunStore
    from kkrunner.backends.config import BackendConfig
    from kkrunner.runs.manager import RunManager

    manager = RunManager(RunStore(tmp_path / "runs"))
    record = reserve_submitting(manager, RunRecord.new(store=manager.store,
        directory=tmp_path, backend=BackendConfig("slurm"), submission_key="recover-live",
    ))
    marker = slurm.submission_marker("recover-live")
    calls = []

    def output(argv):
        calls.append(argv[0])
        if argv[0] == "squeue":
            return f"123|{marker}|{queue_state}\n"
        assert argv[0] == "scontrol"
        assert manager.store.get(record.id).execution.backend_id is not None
        return f"JobId=123 JobName={marker} JobState=COMPLETED ExitCode=0:0"

    monkeypatch.setattr(slurm, "_scheduler_output", output)
    recovered, = manager.refresh((record,))
    assert recovered.state == expected
    assert decode_slurm_handle(recovered.execution.backend_id)[1][0] == "123"
    assert recovered.return_code == (0 if expected.is_terminal else None)
    assert calls == commands


@pytest.mark.parametrize("accounting", [False, True])
def test_status_matches_padded_native_identity_and_rejects_malformed_rows(monkeypatch, accounting):
    marker = name()
    calls = []

    def output(argv):
        calls.append(argv[0])
        if argv[0] == "squeue":
            if accounting:
                return ""
            return (f" 123 | {marker} | RUNNING \n"
                    f"123|{marker}|COMPLETED|extra\n"
                    f"123_1|{marker}|FAILED\n"
                    "123|other-job|FAILED\n")
        if argv[0] == "scontrol":
            return ""
        assert argv[0] == "sacct"
        return (f" 123 | {marker} | COMPLETED |0:0|2026-10-13T08:00:00\n"
                f"123|{marker}|FAILED|7:0|2026-10-14T08:00:00|extra\n"
                f"123_1|{marker}|FAILED|7:0|2026-10-14T08:00:00\n"
                "123|other-job|FAILED|7:0|2026-10-14T08:00:00\n")

    monkeypatch.setattr(slurm, "_scheduler_output", output)
    facts = SlurmBackend.status([handle()])[0]
    assert (facts["state"], facts["return_code"]) == (
        ("finished", 0) if accounting else ("running", None)
    )
    assert calls == (["squeue", "scontrol", "sacct"] if accounting else ["squeue"])


def test_cancelled_slurm_waiter_does_not_cancel_other_waiter(monkeypatch):
    target = LocalTarget()
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(waits, "_INITIAL_BATCH_DELAY", 0.05)

    async def call(self, operation, ids):
        entered.set()
        assert await asyncio.to_thread(release.wait, 5)
        return [status_reply(RunState.FINISHED, 0) for _ in ids]

    monkeypatch.setattr(LocalTarget, "call_async", call)

    async def scenario():
        first = asyncio.create_task(waits.follow_slurm(target, handle("1"), lambda *_: None))
        second = asyncio.create_task(waits.follow_slurm(target, handle("2"), lambda *_: None))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(first, 5)
            assert not second.done()
        finally:
            release.set()
        assert (await asyncio.wait_for(second, 5))[0].state == RunState.FINISHED

    run_on_client_loop_sync(scenario)
    assert target not in waits._groups


@pytest.mark.parametrize("states, expected", [
    (("RUNNING", "RUNNING"), "running"),
    (("RUNNING", "PENDING"), "unknown"),
    (("PENDING", "RUNNING", "RUNNING"), "unknown"),
    (("COMPLETED", "RUNNING"), "unknown"),
    (("RUNNING", "COMPLETED"), "unknown"),
])
def test_queue_status_and_recovery_share_conflict_policy(monkeypatch, states, expected):
    marker = name()
    calls = []

    def output(argv):
        calls.append(argv[0])
        assert argv[0] == "squeue"
        return "".join(f"123|{marker}|{state}\n" for state in states)

    monkeypatch.setattr(slurm, "_scheduler_output", output)
    status = SlurmBackend.status([handle()])[0]
    assert status["state"] == expected
    assert status["return_code"] is None
    if expected == "unknown":
        assert status["error"] == "Ambiguous Slurm queue states"
    identity, recovered = slurm.recover("run-123")
    assert identity == ("123", marker)
    if expected == "unknown":
        assert recovered is None
    else:
        assert recovered == status
    assert calls == ["squeue", "squeue"]


def test_accounting_status_and_recovery_share_native_query_contract(monkeypatch):
    marker = name()
    queries = []
    submitted = "2026-10-13T08:00:00"

    def output(argv):
        if argv[0] in ("squeue", "scontrol"):
            return ""
        queries.append(argv)
        if "-j" in argv:
            return f"123|{marker}|COMPLETED|0:0|{submitted}\n"
        return f"123|{marker}\n"

    monkeypatch.setattr(slurm, "_scheduler_output", output)
    assert SlurmBackend.status([handle(cluster="test")])[0]["return_code"] == 0
    assert slurm.recover("run-123", submitted_at=submitted, cluster="test") == (("123", marker), None)
    common = ("sacct", "-M", "test", "--local", "-X", "--duplicates", "-n", "-P")
    assert queries == [
        (*common, "-j", "123", "--format=JobIDRaw,JobName%64,State%32,ExitCode,Submit"),
        (*common, "--starttime=" + submitted, "--format=JobIDRaw,JobName%64"),
    ]


@pytest.mark.parametrize("cancel_error, state, raises", [
    (False, RunState.RUNNING, False),
    (True, RunState.RUNNING, True),
    (True, RunState.FINISHED, False),
    (True, RunState.UNKNOWN, True),
])
def test_cancel_reuses_validated_identity_and_native_status(monkeypatch, cancel_error, state, raises):
    from kkrunner.backends.implementations.slurm import backend

    identity = handle(cluster="test")
    decoded = []
    queries = []
    native_reply = status_reply(state)
    original_decode = backend.decode_slurm_handle
    failure = subprocess.CalledProcessError(1, ["scancel"])

    def decode(value, **kwargs):
        decoded.append(value)
        return original_decode(value, **kwargs)

    def output(argv):
        assert argv == ("scancel", "-M", "test", "--ctld", "--job-name=" + name(), "123")
        if cancel_error:
            raise failure
        return ""

    def statuses(ids, cluster):
        queries.append((ids, cluster))
        return {("123", name()): native_reply}

    monkeypatch.setattr(backend, "decode_slurm_handle", decode)
    monkeypatch.setattr(slurm, "_scheduler_output", output)
    monkeypatch.setattr(slurm, "statuses", statuses)
    if raises:
        with pytest.raises(subprocess.CalledProcessError) as caught:
            SlurmBackend.cancel(identity)
        assert caught.value is failure
    else:
        assert SlurmBackend.cancel(identity) is native_reply
    assert decoded == [identity]
    assert queries == [({("123", name())}, "test")]


@pytest.mark.parametrize("invalid", ["cardinality", "state", "missing", "not_dict"])
def test_slurm_waiter_rejects_invalid_batch_as_one_observation(monkeypatch, invalid):
    monkeypatch.setattr(waits, "_INITIAL_BATCH_DELAY", 0.05)
    monkeypatch.setattr(waits, "_POLL_INTERVAL", 0.01)
    calls = []

    async def call(self, operation, ids):
        calls.append(set(ids))
        if invalid == "cardinality":
            return [status_reply(RunState.FINISHED, 0)]
        bad = {"state": "not-a-state"} if invalid == "state" else {} if invalid == "missing" else None
        return [status_reply(RunState.FINISHED, 0), bad]

    monkeypatch.setattr(LocalTarget, "call_async", call)

    async def run():
        target = LocalTarget()
        return await asyncio.gather(
            waits.follow_slurm(target, handle("1"), lambda *_: None),
            waits.follow_slurm(target, handle("2"), lambda *_: None),
            return_exceptions=True,
        )

    errors = run_on_client_loop_sync(asyncio.wait_for, run(), 3)
    assert calls == [{handle("1"), handle("2")}]
    diagnostic = {"cardinality": "cardinality mismatch", "state": "not-a-state",
                  "missing": "Invalid backend status reply", "not_dict": "Invalid backend status reply"}[invalid]
    assert all(isinstance(exc, ValueError) and diagnostic in str(exc) for exc in errors)


def test_failed_slurm_poll_task_does_not_stop_shared_loop(monkeypatch):
    monkeypatch.setattr(waits, "_INITIAL_BATCH_DELAY", 0)

    class Target:
        def __init__(self, fails):
            self.fails = fails

        async def call_async(self, operation, ids):
            if self.fails:
                raise SystemExit(42)
            return [status_reply(RunState.FINISHED, 0) for _ in ids]

    async def scenario():
        with pytest.raises(SystemExit) as caught:
            await waits.follow_slurm(Target(True), handle(), lambda *_: None)
        assert caught.value.code == 42
        assert (await waits.follow_slurm(Target(False), handle(), lambda *_: None))[0].state == RunState.FINISHED

    run_on_client_loop_sync(asyncio.wait_for, scenario(), 5)


def test_stopped_slurm_poll_worker_releases_waiters(monkeypatch):
    monkeypatch.setattr(waits, "_INITIAL_BATCH_DELAY", 0)

    async def scenario():
        entered = asyncio.Event()

        class Target:
            async def call_async(self, operation, ids):
                entered.set()
                await asyncio.Future()

        target = Target()
        waiter = asyncio.create_task(waits.follow_slurm(target, handle(), lambda *_: None))
        await entered.wait()
        explicit = asyncio.create_task(waits.status_slurm(target, [handle()]))
        await asyncio.sleep(0)
        worker = waits._groups[target].task
        worker.cancel()
        status, = await explicit
        assert status.state == RunState.UNKNOWN
        assert "worker stopped" in status.message
        followed, delivery = await waiter
        assert followed is status and not delivery
        with pytest.raises(asyncio.CancelledError):
            await worker
        assert target not in waits._groups

    run_on_client_loop_sync(asyncio.wait_for, scenario(), 5)


def test_slurm_different_targets_poll_on_one_internal_loop(monkeypatch):
    monkeypatch.setattr(waits, "_INITIAL_BATCH_DELAY", 0)
    loops = []

    class Target:
        async def call_async(self, operation, ids):
            assert len(waits._groups[self].pending) == 1
            loops.append(asyncio.get_running_loop())
            return [status_reply(RunState.FINISHED, 0) for _ in ids]

    first, second = Target(), Target()

    async def scenario():
        facts = await asyncio.gather(
            waits.follow_slurm(first, handle("1"), lambda *_: None),
            waits.follow_slurm(second, handle("2"), lambda *_: None),
        )
        assert all(status.state == RunState.FINISHED for status, _ in facts)
        assert len(loops) == 2
        assert loops[0] is loops[1]
        assert loops[0] is asyncio.get_running_loop()

    run_on_client_loop_sync(asyncio.wait_for, scenario(), 5)
    assert first not in waits._groups
    assert second not in waits._groups


@pytest.mark.parametrize("with_files", [False, True])
def test_slurm_observation_rejects_invalid_handle_before_target_io(monkeypatch, with_files):
    async def unexpected(*args, **kwargs):
        pytest.fail("Invalid identity must not start observation")
    monkeypatch.setattr(LocalTarget, "call_async", unexpected)
    monkeypatch.setattr(LocalTarget, "follow", unexpected)
    with pytest.raises(ValueError, match="Invalid remote execution id"):
        run_on_client_loop_sync(follow_native,
            ExecutionMetadata(LocalTarget(), WorkingDirectory("."), "invalid", backend=BackendConfig("slurm")),
            lambda *_: None, subscription=None, follow_options=dict(
                stdout_path="out" if with_files else None, stderr_path=None,
                stdout_offset=0 if with_files else None, stderr_offset=None,
            ),
        )


@pytest.mark.parametrize("controller_failure, accounting_failure", [
    (False, False), (True, False), (True, True),
])
def test_terminal_queue_facts_are_fallback_until_more_precise_observation(monkeypatch, controller_failure, accounting_failure):
    calls = []

    def output(argv):
        calls.append(argv[0])
        if argv[0] == "squeue":
            return (f"1|{name('1')}|RUNNING\n"
                    f"2|{name('2')}|COMPLETED\n"
                    f"3|{name('3')}|COMPLETED\n"
                    f"4|{name('4')}|CANCELLED\n")
        if argv[0] == "scontrol":
            if controller_failure:
                raise subprocess.CalledProcessError(1, argv)
            return f"JobId=2 JobName={name('2')} JobState=COMPLETED ExitCode=7:0"
        assert argv[0] == "sacct"
        assert argv[argv.index("-j") + 1] == ("2,3,4,5" if controller_failure else "3,4,5")
        if accounting_failure:
            raise subprocess.CalledProcessError(1, argv)
        return (f"3|{name('3')}|COMPLETED|0:0|2026-10-13T08:00:00\n"
                f"2|{name('2')}|COMPLETED|0:0|2026-10-13T08:00:00\n")

    monkeypatch.setattr(slurm, "_scheduler_output", output)
    facts = SlurmBackend.status([handle(str(i)) for i in range(1, 6)])
    assert [f["state"] for f in facts] == [
        "running", "finished" if controller_failure else "failed",
        "finished", "cancelled", "unknown",
    ]
    assert [f["return_code"] for f in facts] == [
        None, (None if accounting_failure else 0) if controller_failure else 7,
        None if accounting_failure else 0, None, None,
    ]
    assert calls == ["squeue", "scontrol", "sacct"]


def test_explicit_slurm_status_returns_first_unknown_without_waiting(monkeypatch):
    monkeypatch.setattr(waits, "_INITIAL_BATCH_DELAY", 0.05)
    monkeypatch.setattr(waits, "_POLL_INTERVAL", 0.01)
    calls = []
    target = LocalTarget()
    identity = handle()

    async def call(self, operation, ids):
        calls.append(ids)
        state = RunState.UNKNOWN if len(calls) == 1 else RunState.FINISHED
        return [status_reply(state) for _ in ids]

    monkeypatch.setattr(LocalTarget, "call_async", call)

    async def exercise():
        waiter = asyncio.create_task(waits.follow_slurm(target, identity, lambda *_: None))
        explicit = await waits.status_slurm(target, [identity, identity])
        assert [reply.state for reply in explicit] == [RunState.UNKNOWN, RunState.UNKNOWN]
        assert explicit[0] is explicit[1]
        assert (await waiter)[0].state == RunState.FINISHED

    run_on_client_loop_sync(asyncio.wait_for, exercise(), 3)
    assert calls == [[identity], [identity]]
    assert target not in waits._groups


def test_explicit_status_wakes_backoff_without_using_cached_facts(monkeypatch):
    monkeypatch.setattr(waits, "_INITIAL_BATCH_DELAY", 0)
    monkeypatch.setattr(waits, "_POLL_INTERVAL", 60)
    target = LocalTarget()
    identity = handle()
    calls = []

    async def call(self, operation, ids):
        calls.append(ids)
        return [status_reply(RunState.QUEUED if len(calls) == 1 else RunState.FINISHED) for _ in ids]

    monkeypatch.setattr(LocalTarget, "call_async", call)

    paused = threading.Event()
    original_pause = waits._Waiters._pause

    async def pause(self, delay):
        paused.set()
        await original_pause(self, delay)

    monkeypatch.setattr(waits._Waiters, "_pause", pause)

    async def exercise():
        waiter = asyncio.create_task(waits.follow_slurm(target, identity, lambda *_: None))
        try:
            assert await asyncio.to_thread(paused.wait, 2)
            replies = await waits.status_slurm(target, [identity])
            assert replies[0].state == RunState.FINISHED
            assert (await waiter)[0] is replies[0]
        finally:
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)

    run_on_client_loop_sync(asyncio.wait_for, exercise(), 3)
    assert calls == [[identity], [identity]]
    assert target not in waits._groups


def test_explicit_slurm_status_joins_inflight_poll_and_cancellation_is_independent(monkeypatch):
    monkeypatch.setattr(waits, "_INITIAL_BATCH_DELAY", 0)
    target = LocalTarget()
    identity = handle()
    entered, release = threading.Event(), threading.Event()
    calls = []

    async def call(self, operation, ids):
        calls.append(ids)
        entered.set()
        assert await asyncio.to_thread(release.wait, 5)
        return [status_reply(RunState.FINISHED, 0) for _ in ids]

    monkeypatch.setattr(LocalTarget, "call_async", call)

    async def all_registered():
        while len(waits._groups[target].pending) != 3:
            await asyncio.sleep(0.001)

    async def exercise():
        waiter = asyncio.create_task(waits.follow_slurm(target, identity, lambda *_: None))
        requests = []
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            requests = [asyncio.create_task(waits.status_slurm(target, [identity])) for _ in range(2)]
            await all_registered()
            with pytest.raises(ValueError, match="Invalid remote execution id"):
                await waits.status_slurm(target, ["corrupt-handle"])
            with pytest.raises(ValueError, match="Invalid remote execution id"):
                await asyncio.wait_for(waits.follow_slurm(target, "corrupt-handle", lambda *_: None), 1)
            assert len(waits._groups[target].pending) == 3
            requests[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await requests[0]
            assert not waiter.done() and not requests[1].done()
            release.set()
            assert (await waiter)[0].state == RunState.FINISHED
            assert (await requests[1])[0].state == RunState.FINISHED
        finally:
            release.set()
            for task in [waiter, *requests]:
                task.cancel()
            await asyncio.gather(waiter, *requests, return_exceptions=True)

    run_on_client_loop_sync(asyncio.wait_for, exercise(), 5)
    assert calls == [[identity]]
    assert target not in waits._groups


@pytest.mark.parametrize("inflight", [False, True])
def test_new_slurm_waiter_gets_initial_status_without_poll_interval(monkeypatch, inflight):
    monkeypatch.setattr(waits, "_INITIAL_BATCH_DELAY", 0)
    monkeypatch.setattr(waits, "_POLL_INTERVAL", 60)
    target = LocalTarget()
    first, second = handle("1"), handle("2")
    calls = []

    async def exercise():
        entered, release = asyncio.Event(), asyncio.Event()

        async def call(self, operation, ids):
            calls.append(set(ids))
            if len(calls) == 1:
                entered.set()
                if inflight:
                    await release.wait()
                return [status_reply(RunState.QUEUED) for _ in ids]
            return [status_reply(RunState.FINISHED, 0) for _ in ids]

        monkeypatch.setattr(LocalTarget, "call_async", call)
        original = asyncio.create_task(waits.follow_slurm(target, first, lambda *_: None))
        newcomer = None
        try:
            await entered.wait()
            newcomer = asyncio.create_task(waits.follow_slurm(target, second, lambda *_: None))
            await asyncio.sleep(0)
            release.set()
            replies = await asyncio.gather(original, newcomer)
            assert all(status.state == RunState.FINISHED for status, _ in replies)
        finally:
            release.set()
            tasks = [original] if newcomer is None else [original, newcomer]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    run_on_client_loop_sync(asyncio.wait_for, exercise(), 3)
    assert calls == [{first}, {first, second}]
    assert target not in waits._groups


def test_slurm_status_groups_clusters_and_validates_entire_batch_before_query(monkeypatch):
    queries = []

    def statuses(identities, cluster):
        queries.append((identities, cluster))
        return {identity: status_reply(RunState.RUNNING if cluster == "a" else RunState.QUEUED)
                for identity in identities}

    monkeypatch.setattr(slurm, "statuses", statuses)
    first, second = handle("1", cluster="a"), handle("1", cluster="b")
    third = handle("2", cluster="a")
    with pytest.raises(ValueError, match="Invalid remote execution id"):
        SlurmBackend.status([first, second, "invalid"])
    assert not queries
    replies = SlurmBackend.status([first, second, third, first])
    assert [reply["state"] for reply in replies] == ["running", "queued", "running", "running"]
    assert queries == [
        ({("1", name("1")), ("2", name("2"))}, "a"),
        ({("1", name("1"))}, "b"),
    ]


@pytest.mark.parametrize("changes", [
    {"native_id": "42_1"}, {"native_id": 42}, {"native_id": "-1"},
    {"name": "another-job"}, {"cluster": "a,b"}, {"cluster": 42},
])
def test_invalid_slurm_payload_is_rejected_before_scheduler_io(monkeypatch, changes):
    payload = {"native_id": "42", "name": name("42"), "cluster": None}
    payload.update(changes)
    identity = encode_handle("slurm", payload)
    monkeypatch.setattr(slurm, "_scheduler_output", lambda *_: pytest.fail("No scheduler I/O"))
    with pytest.raises(ValueError, match="Invalid remote execution id"):
        SlurmBackend.status([identity])
    with pytest.raises(ValueError, match="Invalid remote execution id"):
        SlurmBackend.cancel(identity)


@pytest.mark.parametrize("missing", [False, True])
def test_slurm_submission_certainty_changes_at_sbatch_boundary(monkeypatch, tmp_path, missing):
    calls = []
    def submit(*args, **kwargs):
        calls.append(args)
        if missing:
            raise FileNotFoundError("sbatch")
        return SimpleNamespace(stdout="")
    monkeypatch.setattr(subprocess, "run", submit)
    with pytest.raises(SubmissionNotStarted if missing else RuntimeError) as caught:
        SlurmBackend.submit(request_at(tmp_path))
    assert isinstance(caught.value, SubmissionNotStarted) is missing
    assert len(calls) == 1
    if not missing:
        assert "Invalid sbatch" in str(caught.value)


@pytest.mark.parametrize("other", [False, True])
def test_queued_batch_backoff_survives_completed_waiter(monkeypatch, other):
    calls = []
    interval = 0.03
    monkeypatch.setattr(waits, "_POLL_INTERVAL", interval)
    monkeypatch.setattr(waits, "_INITIAL_BATCH_DELAY", 0.05)
    queued, completed = handle("1"), handle("2")
    states = [RunState.QUEUED] * 4 + [RunState.RUNNING, RunState.FINISHED]

    async def call(self, operation, ids):
        state = states[len(calls)]
        calls.append((set(ids), time.monotonic()))
        return [status_reply(RunState.FINISHED, 0) if identity == completed
                else status_reply(state) for identity in ids]

    monkeypatch.setattr(LocalTarget, "call_async", call)

    async def run():
        target = LocalTarget()
        first = waits.follow_slurm(target, queued, lambda *_: None)
        if other:
            return await asyncio.gather(first, waits.follow_slurm(target, completed, lambda *_: None))
        return [await first]

    facts = run_on_client_loop_sync(asyncio.wait_for, run(), 3)
    assert all(status.state == RunState.FINISHED for status, _ in facts)
    assert [ids for ids, _ in calls] == [{queued, completed} if other else {queued}] + [{queued}] * 5
    for (_, earlier), (_, later), multiple in zip(calls, calls[1:], [1, 2, 4, 5, 1]):
        assert later - earlier >= multiple * interval


@pytest.mark.parametrize("failure", ["before_exit", "after_exit", "cancelled"])
def test_slurm_native_wait_is_independent_of_reader_failure(failure):
    class Target:
        async def call_async(self, operation, ids):
            return [status_reply(RunState.FAILED, 7) for _ in ids]

        async def follow(self, operation, identity, on_output, *, subscription, completion, **options):
            if failure != "before_exit":
                await asyncio.wait((completion,))
            if failure == "cancelled":
                raise asyncio.CancelledError()
            raise OSError("cannot observe output")

    status, delivery = asyncio.run(waits.follow_slurm(Target(), handle(), lambda *_: None, stdout_path="out"))
    error = delivery["output_error"]
    assert status == ExecutionStatus(RunState.FAILED, 7)
    if failure != "cancelled":
        assert error == "cannot observe output"


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("output", [False, True, None])
def test_slurm_follow_reads_only_subscribed_files(monkeypatch, tmp_path, remote, output):
    from kkrunner.targets import SshTarget

    path = tmp_path / "stdout"
    path.write_bytes(b"hello\n")
    if remote:
        monkeypatch.setattr(SshTarget, "_command", lambda self, argv, cwd=None: tuple(argv))
        target = SshTarget("loopback", python_command=(sys.executable, "-I", "-S"))
    else:
        target = LocalTarget()
    observed = []

    async def status(actual_target, operation, ids):
        assert actual_target == target
        observed.extend(ids)
        return [status_reply(RunState.FINISHED, 0) for _ in ids]

    monkeypatch.setattr(type(target), "call_async", status)
    data = []
    status, delivery = run_on_client_loop_sync(asyncio.wait_for, follow_native(
        ExecutionMetadata(target, WorkingDirectory(str(tmp_path), str(tmp_path) if remote else None),
                          handle(), backend=BackendConfig("slurm")),
        lambda chunk, kind: data.append((kind, chunk)),
        subscription=None if output is None else OutputObservers((lambda *_: None) if output else None),
        follow_options=dict(stdout_path=str(path), stderr_path=None, stdout_offset=0, stderr_offset=None),
    ), 5)
    assert observed == [handle()]
    assert status.state == RunState.FINISHED and status.return_code == 0
    assert all(kind == "out" for kind, _ in data)
    assert b"".join(chunk for _, chunk in data) == (b"hello\n" if output is not False else b"")
    assert delivery["output_drained"] is (output is not False)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("latest_conflict", [False, True])
def test_accounting_uses_latest_matching_attempt_and_reports_conflict(monkeypatch, reverse, latest_conflict):
    marker = name()
    rows = [
        f"123|{marker}|COMPLETED|0:0|2026-10-13T09:00:00",
        f"123|{marker}|FAILED|7:0|2026-10-13T09:00:00",
        f"123|{marker}|COMPLETED|0:0|2026-10-13T10:00:00",
        "123|other-job|RUNNING|0:0|2026-10-14T10:00:00",
    ]
    if latest_conflict:
        rows.extend([f"123|{marker}|FAILED|7:0|2026-10-13T10:00:00",
                     f"123|{marker}|COMPLETED|0:0|2026-10-13T10:00:00"])
    if reverse:
        rows.reverse()

    def output(argv):
        if argv[0] == "squeue":
            return f"123|{marker}|CANCELLED"
        if argv[0] == "scontrol":
            return ""
        assert argv[0] == "sacct" and "--duplicates" in argv
        return "\n".join(rows)

    monkeypatch.setattr(slurm, "_scheduler_output", output)
    facts = SlurmBackend.status([handle()])[0]
    if latest_conflict:
        assert (facts["state"], facts["return_code"], facts["error"]) == (
            "unknown", None, "Ambiguous Slurm accounting attempts")
    else:
        assert (facts["state"], facts["return_code"]) == ("finished", 0)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("states, expected, code", [
    (("COMPLETED",), "finished", 0),
    (("RUNNING", "RUNNING"), "running", None),
    (("RUNNING", "COMPLETED", "RUNNING"), "unknown", None),
    (("COMPLETED", "RUNNING"), "unknown", None),
])
def test_controller_matches_identity_and_rejects_conflicting_records(monkeypatch, reverse, states, expected, code):
    rows = ["JobId=123 JobName=another-job JobState=FAILED ExitCode=7:0"]
    rows += [f"JobId=123 JobName={name()} JobState={state} ExitCode=0:0 "
             "WorkDir=/scratch/ JobState=FAILED ExitCode=7:0" for state in states]
    if reverse:
        rows.reverse()

    def output(argv):
        if argv[0] == "squeue":
            return ""
        assert argv[0] == "scontrol"
        return "\n".join(rows)

    monkeypatch.setattr(slurm, "_scheduler_output", output)
    facts = SlurmBackend.status([handle()])[0]
    assert (facts["state"], facts["return_code"]) == (expected, code)
    if expected == "unknown":
        assert facts["error"] == "Ambiguous Slurm controller states"


@pytest.mark.parametrize("source, scenario", [
    ("queue", "valid"), ("accounting", "valid"), ("queue", "ambiguous"),
    ("accounting", "ambiguous"), ("accounting", "delayed"), ("accounting", "error"),
])
def test_slurm_recovery_checks_identity_and_remains_retryable(monkeypatch, source, scenario):
    from datetime import datetime
    marker = slurm.submission_marker("run")
    since = "2026-10-13T08:00:00+02:00"
    starttime = datetime.fromisoformat(since).astimezone().strftime("%Y-%m-%dT%H:%M:%S")
    calls = []
    ready = scenario != "delayed"

    def output(argv):
        calls.append(argv[0])
        if argv[0] == "squeue":
            if source == "accounting":
                return "123|wrong-marker|RUNNING\n"
            suffix = "|PENDING"
        else:
            assert argv[0] == "sacct"
            assert "--duplicates" in argv and "--format=JobIDRaw,JobName%64" in argv
            assert f"--starttime={starttime}" in argv
            if scenario == "error":
                raise subprocess.CalledProcessError(1, argv)
            suffix = ""
        if not ready:
            return ""
        rows = [f" 456 | {marker} {suffix}", f"456|{marker}{suffix}",
                f"0|{marker}{suffix}", f"789_1|{marker}{suffix}",
                f"999|wrong-marker{suffix}", f"123|{marker}{suffix}|extra"]
        if scenario == "ambiguous":
            rows.append(f"457|{marker}{suffix}")
        return "\n".join(rows)

    monkeypatch.setattr(slurm, "_scheduler_output", output)
    def recover():
        return SlurmBackend.recover("run", {"cluster": "test"}, submitted_at=since)

    if scenario == "ambiguous":
        with pytest.raises(RuntimeError, match="Multiple Slurm jobs"):
            recover()
    elif scenario == "error":
        with pytest.raises(subprocess.CalledProcessError):
            recover()
    else:
        if scenario == "delayed":
            assert recover() is None
            ready = True
        receipt = recover()
        assert decode_slurm_handle(receipt["remote_id"]) == ("test", ("456", marker))
        if source == "accounting":
            assert set(receipt) == {"remote_id"}
        else:
            assert receipt["status"] == status_reply(RunState.QUEUED)
    assert calls == (["squeue"] if source == "queue" else ["squeue", "sacct"]) * (2 if scenario == "delayed" else 1)


def test_recovery_rejects_unknown_backend_options_before_scheduler_query(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid configuration must not query the scheduler")

    monkeypatch.setattr(slurm, "recover", unexpected)
    with pytest.raises(ValueError):
        SlurmBackend.recover("run-key", {"unknown": "option"})


@pytest.mark.parametrize("mixed", [False, True])
def test_recent_output_defers_shared_batch_with_bounded_delay(monkeypatch, mixed):
    calls, active = [], []
    interval = 0.03
    monkeypatch.setattr(waits, "_POLL_INTERVAL", interval)
    monkeypatch.setattr(waits, "_INITIAL_BATCH_DELAY", 0.05)

    def recent():
        active.append(True)
        return True

    async def call(self, operation, ids):
        calls.append((set(ids), time.monotonic()))
        state = RunState.RUNNING if len(calls) == 1 else RunState.FINISHED
        return [status_reply(state) for _ in ids]

    monkeypatch.setattr(LocalTarget, "call_async", call)

    async def run():
        target = LocalTarget()
        with waits._observe_slurm(target, [handle("1")], 0, recent) as (native,):
            if mixed:
                status, (followed, _) = await asyncio.gather(native, waits.follow_slurm(target, handle("2"), lambda *_: None))
                return status, followed
            return (await native,)

    statuses = run_on_client_loop_sync(asyncio.wait_for, run(), 3)
    expected = {handle("1"), handle("2")} if mixed else {handle("1")}
    assert all(status.state == RunState.FINISHED for status in statuses)
    assert [ids for ids, _ in calls] == [expected] * 2
    assert active
    assert calls[1][1] - calls[0][1] >= (interval if mixed else 5 * interval)
