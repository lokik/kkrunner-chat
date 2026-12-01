"""Native submission confirmation follows the certainty of the reply."""

from kkrunner.targets import Target as TransportTarget

import pytest

from kkrunner.backends import configured_backend
from kkrunner.backends.contracts import ObservationUnavailable, SubmissionNotStarted, decode_job_status
from tests._helpers import native_call_run


@pytest.mark.parametrize("facts", [
    {"state": "running", "remote_id": "accepted"},
    {"state": "failed", "remote_id": "accepted", "failure_phase": "execution"},
    {"state": "failed", "failure_phase": "submission", "error": "rejected"},
    {"state": "failed", "failure_phase": "submission"},
    {"state": "failed", "failure_phase": "launch"},
    {"state": "failed", "failure_phase": "execution"},
    {"state": "failed", "failure_phase": "output"},
    {"state": "failed"},
    {"state": "failed", "remote_id": "accepted", "failure_phase": "launch"},
    {"state": "failed", "remote_id": "accepted", "failure_phase": "submission"},
    {"state": "unknown"},
])
def test_submission_confirmation_preserves_identity_and_certainty(facts):
    from kkrunner.client.backend_execution import confirm_submission

    if "remote_id" in facts:
        identity, status = confirm_submission(facts)
        assert identity == "accepted"
        assert status == decode_job_status(facts)
    elif facts.get("failure_phase") in ("launch", "submission"):
        with pytest.raises(SubmissionNotStarted) as exc:
            confirm_submission(facts)
        assert exc.value.status == decode_job_status(facts)
        assert str(exc.value) == facts.get("error", "Backend rejected submission")
    else:
        with pytest.raises(ObservationUnavailable) as exc:
            confirm_submission(facts)
        assert exc.value.backend_id is None


@pytest.mark.parametrize("backend, submit_only", [
    ("direct", True), ("kkrunner", True), ("kkrunner", False), ("psij", True), ("slurm", True),
])
@pytest.mark.parametrize("certainty", ["accepted", "rejected", "unknown"])
def test_submission_dispatch_preserves_confirmation(backend, submit_only, certainty):
    facts = {
        "accepted": {"state": "failed", "remote_id": "accepted", "failure_phase": "launch"},
        "rejected": {"state": "failed", "failure_phase": "submission", "error": "rejected"},
        "unknown": {"state": "failed", "failure_phase": "execution"},
    }[certainty]
    calls = []

    class Call:
        async def wait(self, *, acceptance=False):
            assert acceptance
            return facts

    class Target(TransportTarget):
        async def open_call(self, operation, *args, **kwargs):
            calls.append(operation.method)
            return Call()

        def call(self, operation, *args, **kwargs):
            calls.append(operation.method)
            return facts

    run = native_call_run(configured_backend(backend), Target(), detached=True)
    options = dict(stdout_offset=None, stderr_offset=None, stdout_path=None, stderr_path=None)
    if certainty == "accepted":
        identity, status, interrupted = run._submit_native(run.record, {}, submit_only=submit_only, follow_options=options)
        assert identity == "accepted"
        assert status == decode_job_status(facts)
        assert interrupted is None
    else:
        expected = SubmissionNotStarted if certainty == "rejected" else ObservationUnavailable
        with pytest.raises(expected):
            run._submit_native(run.record, {}, submit_only=submit_only, follow_options=options)
    assert calls == ["stream" if backend == "direct" or not submit_only else "submit"]
    assert run.backend_id is None


@pytest.mark.parametrize("accepted", [False, True])
def test_warning_promoted_to_exception_preserves_submission_certainty(accepted):
    import warnings
    from kkrunner.execution import MpiNotFoundWarning

    class Call:
        async def wait(self, *, acceptance=False):
            assert acceptance
            if accepted:
                return {"state": "running", "remote_id": "accepted", "mpi_warning": "without MPI"}
            return {"state": "failed", "failure_phase": "launch", "error": "cannot launch",
                    "mpi_warning": "without MPI"}

    class Target(TransportTarget):
        async def open_call(self, *args, **kwargs):
            return Call()

    def exercise():
        binding = native_call_run(configured_backend("direct"), Target())
        options = dict(stdout_offset=0, stderr_offset=0, stdout_path=None, stderr_path=None)
        with warnings.catch_warnings():
            warnings.simplefilter("error", MpiNotFoundWarning)
            expected = ObservationUnavailable if accepted else SubmissionNotStarted
            with pytest.raises(expected) as error:
                binding._submit_native(binding.record, {}, follow_options=options)
        if accepted:
            assert error.value.backend_id == "accepted"
            assert isinstance(error.value.__cause__, MpiNotFoundWarning)
        else:
            assert str(error.value) == "cannot launch"

    exercise()


@pytest.mark.parametrize("backend", ["direct", "kkrunner"])
@pytest.mark.parametrize("stage", ["open", "acceptance"])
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


@pytest.mark.parametrize("valid", [False, True])
def test_direct_validates_borrowed_streams_before_opening_invocation(valid, tmp_path):
    from io import BytesIO
    from kkrunner import ExecutionSpec, FilePlan
    from kkrunner.targets import LocalTarget

    calls = []

    class Call:
        async def wait(self, *, acceptance=False):
            assert acceptance
            return {"remote_id": "accepted", "state": "running"}

    class Target(LocalTarget):
        async def open_call(self, operation, request, on_output, **options):
            assert options["local_io"] == ({"out": stream}, None)
            calls.append("open")
            return Call()

    with ((tmp_path / "output").open("wb") if valid else BytesIO()) as stream:
        spec = ExecutionSpec(("true",), file_plan=FilePlan(output_file=stream))
        run = native_call_run(configured_backend("direct"), Target(), spec=spec, detached=True)
        options = dict(stdout_offset=0, stderr_offset=None, stdout_path=None, stderr_path=None)
        if valid:
            identity, _, interrupted = run._submit_native(
                run.record, {}, follow_options=options,
            )
            assert identity == "accepted"
            assert interrupted is None
            assert calls == ["open"]
        else:
            with pytest.raises(SubmissionNotStarted) as error:
                run._submit_native(run.record, {}, follow_options=options)
            assert isinstance(error.value.__cause__, ValueError)
            assert error.value.status.failure_phase.value == "launch"
            assert calls == []
        assert not stream.closed


@pytest.mark.parametrize("backend", ["direct", "kkrunner"])
def test_interrupted_live_wait_preserves_accepted_native_reply(backend, monkeypatch):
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
            return {"remote_id": "accepted", "state": "running"}

    class Target(TransportTarget):
        async def open_call(self, *args, **kwargs):
            return Call()

    monkeypatch.setattr(run_module, "wait_on_client_loop", wait)
    binding = native_call_run(configured_backend(backend), Target(), detached=True)
    identity, status, deferred = binding._submit_native(
        binding.record, {},
        follow_options=dict(stdout_offset=0, stderr_offset=0, stdout_path=None, stderr_path=None),
    )
    assert identity == "accepted"
    assert status == decode_job_status({"state": "running"})
    assert deferred is interrupt


@pytest.mark.parametrize("reply", [[], "invalid", {"remote_id": True}, {"remote_id": 42},
                                  {"remote_id": ""}, {"remote_id": []}])
def test_malformed_native_identity_does_not_confirm_or_reject_submission(reply):
    from kkrunner.client.backend_execution import confirm_submission

    if isinstance(reply, dict):
        reply = dict(reply, state="failed", failure_phase="launch")
    with pytest.raises(ObservationUnavailable) as caught:
        confirm_submission(reply)
    assert caught.value.backend_id is None


def test_valid_native_identity_survives_invalid_status():
    from kkrunner.client.backend_execution import confirm_submission

    with pytest.raises(ObservationUnavailable) as caught:
        confirm_submission({"remote_id": "accepted"})
    assert caught.value.backend_id == "accepted"
    assert isinstance(caught.value.__cause__, ValueError)


@pytest.mark.parametrize("outcome", ["accepted", "rejected", "pending"])
def test_interruption_preserves_only_already_received_submission_facts(outcome):
    import asyncio
    from kkrunner.targets.calls import Call

    async def exercise():
        release = asyncio.Event()
        facts = ({"state": "running", "remote_id": "accepted"} if outcome == "accepted"
                 else {"state": "failed", "failure_phase": "launch"})

        async def invoke(started, receive):
            await release.wait()
            if outcome == "accepted":
                started(facts)
            waiter.cancel()
            if outcome == "rejected":
                return facts
            await asyncio.Future()

        call = Call(invoke, None)
        waiter = asyncio.create_task(call.wait(acceptance=True))
        try:
            await asyncio.sleep(0)
            release.set()
            if outcome == "pending":
                with pytest.raises(asyncio.CancelledError):
                    await waiter
            else:
                assert await waiter == facts
        finally:
            await call.close()

    asyncio.run(exercise())
