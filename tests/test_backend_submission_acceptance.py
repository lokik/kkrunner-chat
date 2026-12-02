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


@pytest.mark.parametrize("backend, detached, write_fails, observe", [
    ("kkrunner", False, False, True), ("direct", False, False, True),
    ("direct", True, False, True), ("direct", True, True, True), ("direct", True, True, False),
])
def test_backend_controls_cancellation_and_retirement(backend, detached, write_fails, observe, monkeypatch):
    import asyncio
    from unittest.mock import Mock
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
        publish = Mock(wraps=run._record_native)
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
                assert status == decode_job_status(facts)
            else:
                assert status is None
            assert not retired
            if not terminal.done():
                terminal.set_result(facts)
            if not observe:
                await call.wait()
                run.stop_observation()
            await asyncio.to_thread(run._execute_native)
            assert (run.state.value, run.record.return_code) == (facts["state"], facts["return_code"])
            assert publish.call_count == 1 and publish.call_args.args == (decode_job_status(facts),)
        finally:
            if not terminal.done():
                terminal.set_result(facts)
            await asyncio.gather(cancel, return_exceptions=True)
            assert await asyncio.to_thread(run._close_call) == (None, None, None)
        assert retired == [True]

    from kkrunner.support.client_loop import run_on_client_loop_sync
    run_on_client_loop_sync(exercise)
