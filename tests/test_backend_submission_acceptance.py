"""Native submission confirmation follows the certainty of the reply."""

from kkrunner.targets import Target as TransportTarget

import pytest

from kkrunner.backends import configured_backend
from kkrunner.backends.contracts import ObservationUnavailable, SubmissionNotStarted, decode_job_status
from tests._helpers import native_call_run


@pytest.mark.parametrize("accepted", [False, True])
def test_warning_promoted_to_exception_preserves_submission_certainty(accepted):
    import warnings
    from kkrunner.backends.contracts import confirm_submission
    from kkrunner.execution import MpiNotFoundWarning

    facts = ({"state": "running", "remote_id": "accepted"} if accepted
             else {"state": "failed", "failure_phase": "launch", "error": "cannot launch"})
    facts["mpi_warning"] = "without MPI"
    with warnings.catch_warnings():
        warnings.simplefilter("error", MpiNotFoundWarning)
        with pytest.raises(ObservationUnavailable if accepted else SubmissionNotStarted) as error:
            confirm_submission(facts)
    if accepted:
        assert error.value.backend_id == "accepted"
        assert isinstance(error.value.__cause__, MpiNotFoundWarning)
    else:
        assert str(error.value) == "cannot launch"


@pytest.mark.parametrize("backend, stage", [("direct", "open"), ("kkrunner", "acceptance")])
def test_live_submission_transport_errors_do_not_prove_rejection(backend, stage):
    failure = OSError("connection lost")

    class Call:
        async def wait(self, *, acceptance=False):
            assert acceptance
            raise failure

    call = Call()

    class Target(TransportTarget):
        async def open_call(self, operation, request, on_output, **options):
            if stage == "open":
                raise failure
            return call

    def exercise():
        binding = native_call_run(configured_backend(backend), Target(), detached=True)
        options = dict(stdout_offset=0, stderr_offset=0, stdout_path=None, stderr_path=None)
        with pytest.raises(OSError) as error:
            binding._submit_native(binding.record, {}, follow_options=options)
        assert error.value is failure
        assert binding._call is (call if stage == "acceptance" else None)

    exercise()


def test_interrupted_live_wait_preserves_accepted_native_reply(monkeypatch):
    from kkrunner.runs import run as run_module

    interrupt = KeyboardInterrupt("submission waiter interrupted")
    original_wait = run_module.wait_on_client_loop

    def wait(*args, **kwargs):
        facts, error, deferred = original_wait(*args, **kwargs)
        assert error is None
        assert deferred is None
        return facts, error, interrupt

    class Call:
        async def wait(self, *, acceptance=False):
            assert acceptance
            return {"remote_id": "accepted", "state": "running"}, None

    class Target(TransportTarget):
        async def open_call(self, *args, **kwargs):
            return Call()

    monkeypatch.setattr(run_module, "wait_on_client_loop", wait)
    binding = native_call_run(configured_backend("direct"), Target(), detached=True)
    identity, status, deferred = binding._submit_native(
        binding.record, {},
        follow_options=dict(stdout_offset=0, stderr_offset=0, stdout_path=None, stderr_path=None),
    )
    assert identity == "accepted"
    assert status == decode_job_status({"state": "running"})
    assert deferred is interrupt


@pytest.mark.parametrize("facts, certainty", [
    ({"state": "running", "remote_id": "accepted"}, "accepted"),
    *[({"state": "failed", "remote_id": "accepted", "failure_phase": phase}, "accepted")
      for phase in ("execution", "launch", "submission")],
    ({"state": "failed", "failure_phase": "submission", "error": "rejected"}, "rejected"),
    *[({"state": "failed", "failure_phase": phase}, "rejected") for phase in ("submission", "launch")],
    *[({"state": "failed", "failure_phase": phase}, "unknown") for phase in ("execution", "output")],
    ({"state": "failed"}, "unknown"), ({"state": "unknown"}, "unknown"),
    *[({"state": "failed", "failure_phase": "launch", "remote_id": invalid}, "unknown")
      for invalid in (True, 42, "", [])],
    ([], "unknown"), ("invalid", "unknown"),
    ({"remote_id": "accepted"}, "invalid_status"),
])
def test_submission_confirmation_preserves_identity_and_certainty(facts, certainty):
    from kkrunner.backends.contracts import confirm_submission

    if certainty == "accepted":
        identity, status = confirm_submission(facts)
        assert identity == "accepted" and status == decode_job_status(facts)
    elif certainty == "rejected":
        with pytest.raises(SubmissionNotStarted) as exc:
            confirm_submission(facts)
        assert exc.value.status == decode_job_status(facts)
        assert str(exc.value) == facts.get("error", "Backend rejected submission")
    else:
        with pytest.raises(ObservationUnavailable) as exc:
            confirm_submission(facts)
        assert exc.value.backend_id == ("accepted" if certainty == "invalid_status" else None)
        if certainty == "invalid_status":
            assert isinstance(exc.value.__cause__, ValueError)


@pytest.mark.parametrize("backend, submit_only, operation, certainty", [
    ("direct", False, "stream", "accepted"), ("direct", True, "stream", "rejected"),
    ("kkrunner", False, "stream", "unknown"), ("kkrunner", True, "submit", "accepted"),
    ("psij", False, "submit", "rejected"), ("slurm", True, "submit", "unknown"),
])
def test_submission_dispatch_preserves_confirmation_and_request_ownership(backend, submit_only, operation, certainty):
    from threading import get_ident

    facts = {
        "accepted": {"state": "failed", "remote_id": "accepted", "failure_phase": "launch"},
        "rejected": {"state": "failed", "failure_phase": "submission", "error": "rejected"},
        "unknown": {"state": "failed", "failure_phase": "execution"},
    }[certainty]
    caller, calls = get_ident(), []
    config = configured_backend(backend, options={"executor_name": "pbs"} if backend == "psij" else None)

    class Call:
        async def wait(self, *, acceptance=False):
            assert acceptance
            return facts, None

        async def close(self):
            pass

    prepared = {"directory": "/work", "submission_key": "id",
                "backend_options": dict(config.options), "detached": True}

    def verify(op, request):
        assert op.backend is config.implementation
        assert request is prepared
        calls.append(op.method)

    class Target(TransportTarget):
        async def open_call(self, op, request, on_output, **options):
            assert get_ident() != caller and op.method == "stream"
            assert options["output"] is (not submit_only)
            assert not {"files", "stdin"} & options.keys()
            verify(op, request)
            return Call()

        def call(self, op, request):
            assert get_ident() == caller and op.method == "submit"
            verify(op, request)
            return facts

        async def call_async(self, *args, **kwargs):
            pytest.fail("Standalone submission must not enter asynchronous transport")

    run = native_call_run(config, Target(), detached=True, submission_key="id")
    run.add_output_listener(lambda *_: None)
    options = dict(stdout_offset=0, stderr_offset=None, stdout_path=None, stderr_path=None)
    def submit():
        return run._submit_native(run.record, prepared,
                                  submit_only=submit_only, follow_options=options)

    try:
        if certainty == "accepted":
            identity, status, interrupted = submit()
            assert identity == "accepted" and status == decode_job_status(facts)
            assert interrupted is None
        else:
            with pytest.raises(SubmissionNotStarted if certainty == "rejected" else ObservationUnavailable):
                submit()
        assert calls == [operation]
        assert run.backend_id is None
    finally:
        assert run._close_call() == (None, None)


@pytest.mark.parametrize("backend, detached, write_fails, observe", [
    ("kkrunner", False, False, True), ("direct", False, False, True),
    ("direct", True, False, True), ("direct", True, True, True), ("direct", True, True, False),
])
def test_backend_controls_cancellation_and_retirement(backend, detached, write_fails, observe, monkeypatch):
    import asyncio
    from kkrunner.execution import RunState
    from kkrunner.targets.calls import Call

    async def exercise():
        entered = asyncio.Event()
        terminal = asyncio.get_running_loop().create_future()
        controls, requests, retired = [], [], []
        facts = {"state": "finished" if write_fails else "cancelled",
                 "return_code": 0 if write_fails else -15, "output_drained": True, "output_pending": True}

        async def send(command):
            controls.append(command)
            entered.set()
            if write_fails:
                raise OSError("control closed")

        async def retire(task):
            retired.append(task.done())

        class Target(TransportTarget):
            def call(self, operation, identity):
                requests.append((operation.method, identity))
                return facts

        run = native_call_run(configured_backend(backend), Target(), backend_id="accepted", detached=detached)
        async def invoke(emit):
            await emit("terminal", await terminal)

        call = Call(invoke, send, retire=retire)
        run._call = call
        published, record_native = [], run._record_native

        def publish(status, **kwargs):
            published.append(status)
            return record_native(status, **kwargs)

        monkeypatch.setattr(run, "_record_native", publish)
        cancel = asyncio.create_task(asyncio.to_thread(run._cancel_native, run.record))
        try:
            if backend == "kkrunner":
                status, error, interrupted = await asyncio.wait_for(cancel, 5)
                assert requests == [("cancel", "accepted")] and not controls
            else:
                await asyncio.wait_for(entered.wait(), 5)
                assert controls == [b"cancel"] and not requests
                if detached:
                    assert not cancel.done()
                    terminal.set_result(facts)
                status, error, interrupted = await asyncio.wait_for(cancel, 5)
            assert error is interrupted is None
            if detached or backend == "kkrunner":
                assert status.state == RunState(facts["state"])
                assert status.return_code == facts["return_code"]
            else:
                assert status is None
            assert not retired
            if not terminal.done():
                terminal.set_result(facts)
            if not observe:
                await call.wait()
                run.stop_observation()
            await asyncio.to_thread(run._execute_native)
            assert run.state == RunState(facts["state"])
            assert run.record.return_code == facts["return_code"]
            assert published == [decode_job_status(facts)]
        finally:
            if not terminal.done():
                terminal.set_result(facts)
            await asyncio.gather(cancel, return_exceptions=True)
            assert await asyncio.to_thread(run._close_call) == (None, None)
        assert retired == [True]

    from kkrunner.support.client_loop import run_on_client_loop_sync
    run_on_client_loop_sync(exercise)
