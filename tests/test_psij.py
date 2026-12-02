"""Native PSI/J submission, state, follow and recovery contract tests.

from tests._helpers import capture_stream

The backend implements static target operations. Client sessions, persistence
and file transfers are covered by their own suites; none of those mechanisms
requires a legacy PSI/J executor wrapper.
"""

import asyncio
import io
from types import SimpleNamespace

import pytest

from kkrunner import ExecutionSpec, RunState
from kkrunner.backends import PsijBackend
from kkrunner.backends.contracts import SubmissionNotStarted
from kkrunner.execution import FailurePhase
from kkrunner.backends.support.messages import status_reply
from kkrunner.backends.implementations.psij import backend as operations
from kkrunner.backends.support.scheduler import prepare_outputs
from kkrunner.backends.implementations.psij.backend import psij_status
from tests._helpers import local_execution_request
from kkrunner.execution import MpiSpec
from kkrunner.remote.handles import encode_handle
from kkrunner.backends.implementations.psij.backend import decode_psij_handle


class NativeStatus:
    def __init__(self, name="NEW", exit_code=None, message=None):
        self.state = SimpleNamespace(name=name)
        self.exit_code = exit_code
        self.message = message


class NativeJobSpec:
    def __init__(self, **values):
        self.__dict__.update(values)


class NativeJobAttributes:
    def __init__(self, **values):
        self.__dict__.update(values)


class NativeResources:
    def __init__(self, **values):
        self.__dict__.update(values)


class NativeJob:
    def __init__(self, spec=None):
        self.spec = spec
        self.native_id = None
        self.status = NativeStatus()
        self.callback = None

    def set_job_status_callback(self, callback):
        self.callback = callback

    def update(self, state, code=None, message=None):
        self.status = NativeStatus(state, code, message)
        if self.callback is not None:
            self.callback(self, self.status)

    def cancel(self):
        self.update("CANCELED", 1)


PSIJ = SimpleNamespace(
    Job=NativeJob, JobSpec=NativeJobSpec,
    JobAttributes=NativeJobAttributes, ResourceSpecV1=NativeResources,
)


class NativeExecutor:
    def __init__(self, *, error=None):
        self.error = error
        self.submitted = []
        self.attached = []

    def submit(self, job):
        self.submitted.append(job)
        if self.error is not None:
            raise self.error
        job.native_id = "123"
        job.update("QUEUED")

    def attach(self, job, native_id):
        self.attached.append((job, native_id))
        job.native_id = native_id
        job.update("ACTIVE")


def request_at(tmp_path, *, spec=None):
    if spec is None:
        spec = ExecutionSpec.from_declarations(
            ("program",),directory=str(tmp_path), output_file=str(tmp_path / "run.out"))
    return local_execution_request(spec)


def submit_native(monkeypatch, request):
    executor = NativeExecutor()
    monkeypatch.setattr(operations, "_create_executor", lambda options: (PSIJ, executor))
    PsijBackend.submit(request)
    job, = executor.submitted
    return job


def handle(native_id="123", executor_name="slurm", url=None):
    return encode_handle("psij", {
        "native_id": native_id,
        "executor_name": executor_name, "url": url,
    })


@pytest.mark.parametrize(
    "native, code, expected",
    [
        ("COMPLETED", 7, RunState.FAILED),
        ("COMPLETED", 0, RunState.FINISHED),
        ("COMPLETED", None, RunState.FINISHED),
        ("FAILED", 0, RunState.FAILED),
        ("CANCELED", 1, RunState.CANCELLED),
        ("NEW", None, RunState.UNKNOWN),
        ("FUTURE_STATE", 7, RunState.UNKNOWN),
        ("ACTIVE", None, RunState.RUNNING),
        (None, None, RunState.UNKNOWN),
    ],
)
def test_native_status_normalization(native, code, expected):
    native_status = None if native is None else NativeStatus(native, code, "native message")
    assert psij_status(native_status) == status_reply(
        expected, return_code=code,
        failure_phase=FailurePhase.EXECUTION if expected == RunState.FAILED else None,
        error=None if native is None else "native message",
    )


@pytest.mark.parametrize("code", [True, 1.5, "7"])
def test_native_status_rejects_non_integer_exit_code(code):
    with pytest.raises(TypeError, match="return_code must be an integer"):
        psij_status(NativeStatus("COMPLETED", code))


@pytest.mark.parametrize("executor_name, state, code, message, expected", [
    ("pbs", "COMPLETED", 9, "native failure", RunState.FAILED),
    ("slurm", "COMPLETED", 9, "native failure", RunState.FAILED),
    ("pbs", "NEW", None, None, RunState.UNKNOWN),
])
def test_status_uses_native_attach_for_every_psij_executor(monkeypatch, executor_name, state, code, message, expected):
    native = NativeJob()
    native.update(state, code, message)
    calls = []

    def attach(ref):
        calls.append(decode_psij_handle(ref))
        return native

    monkeypatch.setattr(operations, "_attach_job", attach)
    facts = PsijBackend.status([handle("123", executor_name)])[0]
    assert calls == [{
        "native_id": "123",
        "executor_name": executor_name, "url": None,
    }]
    assert facts == status_reply(
        expected, code, error=message,
        failure_phase=FailurePhase.EXECUTION if expected == RunState.FAILED else None,
    )


def test_psij_output_preparation_preserves_cache_and_cleans_stale_results(tmp_path):
    cache = tmp_path / "restart.pot"
    stale = tmp_path / "old.pot"
    stdout = tmp_path / "run.out"
    stderr = tmp_path / "run.err"
    for file in (cache, stale, stdout, stderr):
        file.write_text("previous")
    request = request_at(tmp_path, spec=ExecutionSpec.from_declarations(
        ("program",),
        directory=str(tmp_path),
        output_file=str(stdout),
        error_file=str(stderr),
        output_files=("*.pot",),
        cache_files=("restart.pot",),
    ))
    prepare_outputs(request)
    assert cache.read_text() == "previous"
    assert not stale.exists()
    assert stdout.read_bytes() == b""
    assert stderr.read_bytes() == b""


@pytest.mark.parametrize("immediate", [False, True])
def test_cancel_observes_existing_native_job(monkeypatch, immediate):

    native = NativeJob()
    native.update("ACTIVE")
    cancelled = []
    attachments = []

    def cancel():
        cancelled.append(True)
        if immediate:
            native.update("CANCELED", 1)

    def attach(identity):
        attachments.append(decode_psij_handle(identity)["native_id"])
        return native

    monkeypatch.setattr(native, "cancel", cancel)
    monkeypatch.setattr(operations, "_attach_job", attach)
    facts = PsijBackend.cancel(handle("pbs-1", "pbs"))
    assert cancelled == [True]
    assert attachments == ["pbs-1"]
    assert facts["state"] == ("cancelled" if immediate else "running")
    assert facts["return_code"] == (1 if immediate else None)


@pytest.mark.parametrize("scenario, controlled", [
    ("disabled", True), ("enabled", True), ("failure", True), ("failure", False),
])
def test_psij_follow_keeps_native_outcome_independent_of_output(monkeypatch, tmp_path, scenario, controlled):
    path = tmp_path / "stdout.txt"
    path.write_bytes(b"hello\n")
    native = NativeJob()
    failed = scenario == "failure"
    native.update("COMPLETED", 7 if failed else 0, "native failure" if failed else None)
    attachments = []

    def attach(identity):
        attachments.append(identity)
        return native

    monkeypatch.setattr(operations, "_attach_job", attach)
    if scenario == "disabled":
        monkeypatch.setattr("kkrunner.support.growing_file_tail.follow_growing_files",
                            lambda *a, **k: pytest.fail("A status-only wait must not open a file tail"))

    class Sink(io.BytesIO):
        def write(self, data):
            if failed:
                raise OSError("receiver unavailable")
            return super().write(data)

    out, err = Sink(), io.BytesIO()
    identity = handle(executor_name="pbs")

    async def observe():
        return await asyncio.wait_for(capture_stream(
            PsijBackend.follow, identity, out, err, stdout_path=str(path), stderr_path=None,
            output=scenario != "disabled", control=asyncio.StreamReader() if controlled else None,
        ), 3)

    expected = status_reply(RunState.FAILED if failed else RunState.FINISHED, 7 if failed else 0,
                            failure_phase=FailurePhase.EXECUTION if failed else None,
                            error="native failure" if failed else None)
    if failed:
        expected["output_error"] = "receiver unavailable"
    if controlled:
        expected["output_drained"] = scenario == "enabled"
    assert asyncio.run(observe()) == expected
    assert out.getvalue() == (b"hello\n" if scenario == "enabled" else b"")
    assert err.getvalue() == b"" and attachments == [identity]


@pytest.mark.parametrize("first_read_fails", [False, True])
def test_psij_subscription_changes_keep_native_attachment(monkeypatch, tmp_path, first_read_fails):
    from kkrunner.support.growing_file_tail import follow_growing_files

    async def exercise():
        native = NativeJob()
        native.update("ACTIVE")
        attachments, attempts = [], []
        attached, stopped, received = (asyncio.Event() for _ in range(3))
        path = tmp_path / "stdout"
        path.write_bytes(b"first\n")
        control = asyncio.StreamReader()

        def attach(identity):
            attachments.append(identity)
            attached.set()
            return native

        async def tail(*args, **kwargs):
            attempts.append(True)
            try:
                if first_read_fails and len(attempts) == 1:
                    raise PermissionError("cannot read output")
                return await follow_growing_files(*args, **kwargs)
            finally:
                stopped.set()

        class Sink(io.BytesIO):
            def write(self, data):
                count = super().write(data)
                received.set()
                return count

        monkeypatch.setattr(operations, "_attach_job", attach)
        monkeypatch.setattr("kkrunner.support.growing_file_tail.follow_growing_files", tail)
        out = Sink()
        task = asyncio.create_task(capture_stream(PsijBackend.follow,
            handle(executor_name="pbs"), out, io.BytesIO(), stdout_path=str(path),
            output=first_read_fails, control=control,
        ))
        try:
            await asyncio.wait_for(attached.wait(), 2)
            assert out.getvalue() == b""
            if first_read_fails:
                await asyncio.wait_for(stopped.wait(), 2)
                assert not task.done()
                control.feed_data(b"unfollow\nfollow\n")
                await asyncio.wait_for(received.wait(), 2)
            else:
                control.feed_data(b"follow\n")
                await asyncio.wait_for(received.wait(), 2)
                control.feed_data(b"unfollow\n")
                await asyncio.wait_for(stopped.wait(), 2)
                path.write_bytes(b"first\nsecond\n")
            native.update("COMPLETED", 0)
            facts = await asyncio.wait_for(task, 2)
            assert facts["state"] == "finished" and facts["return_code"] == 0
            assert facts["output_drained"] is first_read_fails
            if first_read_fails:
                assert facts["output_error"] == "cannot read output"
            assert out.getvalue() == b"first\n"
            assert len(attachments) == 1
            assert len(attempts) == (2 if first_read_fails else 1)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())


@pytest.mark.parametrize("executor_name, url", [("pbs", None), ("slurm", None), ("slurm", "remote")])
def test_psij_follow_interprets_native_terminal_callback_without_worker_thread(monkeypatch, executor_name, url):
    async def observe():
        native = NativeJob()
        native.update("COMPLETED", 7, "native failure")
        monkeypatch.setattr(operations, "_attach_job", lambda identity: native)

        def unexpected(*args, **kwargs):
            pytest.fail("Native terminal callback already supplies authoritative status")

        monkeypatch.setattr(operations.asyncio, "to_thread", unexpected)
        return await capture_stream(PsijBackend.follow,
            handle(executor_name=executor_name, url=url), io.BytesIO(), io.BytesIO(),
            output=False,
        )

    assert asyncio.run(observe()) == {
        "state": "failed", "return_code": 7,
        "failure_phase": "execution", "error": "native failure",
    }



@pytest.mark.parametrize("mpi, parallel, count, launcher, use_stdin, expected_parallel", [
    (True, False, None, None, False, False),
    ("auto", False, None, None, False, False),
    (True, False, None, "mpirun", False, False),
    (False, True, None, None, False, False),
    ("auto", True, None, None, True, True),
    (True, True, 4, None, False, True),
    (True, True, None, None, False, True),
    (True, True, 16, None, True, True),
    (True, True, 16, None, False, True),
    (True, True, None, "mpirun", False, True),
    (True, True, 4, "mpirun", False, True),
    (True, True, 4, "srun", False, True),
    (True, True, None, "custom-mpi", False, True),
])
def test_schedulers_agree_on_payload_resources_and_stdin(
    tmp_path, mpi, parallel, count, launcher, use_stdin, expected_parallel, monkeypatch,
):
    import shlex
    from kkrunner.backends.implementations.slurm.backend import _submission

    binary = "/compute-only/programMPI"
    command = (f"/compute-only/{launcher}",) if launcher else ()
    mpi_spec = (MpiSpec(required=True, launcher=command, process_count=count) if launcher
                else MpiSpec.from_value(mpi, process_count=count))
    spec = ExecutionSpec.from_declarations(
        ("serial",), mpi_argv=(binary, "input.inp") if parallel else None,
        mpi=mpi_spec, mpi_uses_stdin=use_stdin, stdin="input", directory=tmp_path)
    request = request_at(tmp_path, spec=spec)
    native = submit_native(monkeypatch, request).spec
    args, script = _submission(request, {"cluster": None}, "kkrunner:test")
    actual = [native.executable, *native.arguments]
    shell = shlex.split(script.splitlines()[1])
    stdin = str(tmp_path / "input") if not expected_parallel or use_stdin else None
    assert native.stdin_path == stdin
    assert "--input=" + (stdin or "/dev/null") in args
    if not expected_parallel:
        assert actual == ["serial"] and shell == ["exec", "serial"]
        assert native.launcher is None and native.resources is None
        assert "--ntasks=1" in args
    else:
        flags = [] if count is None else ["-np" if launcher == "mpirun" else "-n", str(count)]
        assert shell == ["exec", *(command or ("srun",)), *flags, binary, "input.inp"]
        if launcher:
            assert actual == [*command, *flags, binary, "input.inp"]
        else:
            assert actual == [binary, "input.inp"] and native.launcher == "mpirun"
            assert (native.resources is None) is (count is None)
            if count is not None:
                assert native.resources.process_count == count
        if count is not None:
            assert f"--ntasks={count}" in args


def test_psij_first_terminal_callback_wins_across_threads(monkeypatch):

    async def exercise():
        registered = asyncio.Event()

        class Job(NativeJob):
            def set_job_status_callback(self, callback):
                super().set_job_status_callback(callback)
                registered.set()

        native = Job()
        native.update("ACTIVE")
        monkeypatch.setattr(operations, "_attach_job", lambda _: native)
        task = asyncio.create_task(capture_stream(PsijBackend.follow,
            handle(), io.BytesIO(), io.BytesIO(), output=False,
        ))
        try:
            await asyncio.wait_for(registered.wait(), 2)
            callback = native.callback

            def deliver():
                callback(native, NativeStatus("ACTIVE"))
                callback(native, NativeStatus("COMPLETED", 7, "first"))
                callback(native, NativeStatus("CANCELED", 1, "second"))

            await asyncio.to_thread(deliver)
            assert await asyncio.wait_for(task, 2) == {
                "state": "failed", "return_code": 7,
                "failure_phase": "execution", "error": "first",
            }
            assert native.callback is not callback
            # A callback already captured by the native thread may arrive
            # even after deregistration; it must not replace the outcome.
            await asyncio.to_thread(callback, native, NativeStatus("COMPLETED", 0))
            await asyncio.sleep(0)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())


@pytest.mark.parametrize("psij_state, slurm_state, code, expected", [
    ("COMPLETED", "COMPLETED", None, RunState.FINISHED),
    ("COMPLETED", "COMPLETED", 0, RunState.FINISHED),
    ("COMPLETED", "COMPLETED", 7, RunState.FAILED),
    ("COMPLETED", "COMPLETED", -9, RunState.FAILED),
    ("FAILED", "FAILED", 0, RunState.FAILED),
    ("CANCELED", "CANCELLED", 7, RunState.CANCELLED),
])
def test_schedulers_share_terminal_outcome_policy(psij_state, slurm_state, code, expected):
    from kkrunner.backends.implementations.slurm import scheduler

    raw = None if code is None else f"{max(code, 0)}:{max(-code, 0)}"
    facts = status_reply(
        expected, code, failure_phase=FailurePhase.EXECUTION if expected == RunState.FAILED else None,
    )
    assert psij_status(NativeStatus(psij_state, code)) == facts
    assert scheduler._facts(slurm_state, raw) == facts


@pytest.mark.parametrize("operation", ["status", "cancel", "follow"])
def test_psij_operations_share_validated_native_attachment(monkeypatch, operation):
    executor = NativeExecutor()
    calls = []

    def create(options):
        calls.append(options)
        return PSIJ, executor

    monkeypatch.setattr(operations, "_create_executor", create)
    original_attach = executor.attach

    def attach(job, native_id):
        original_attach(job, native_id)
        job.update("COMPLETED", 0)

    monkeypatch.setattr(executor, "attach", attach)

    def invoke(identity):
        if operation == "follow":
            return asyncio.run(capture_stream(PsijBackend.follow, identity, io.BytesIO(), io.BytesIO(), output=False))
        if operation == "status":
            return PsijBackend.status([identity])[0]
        return PsijBackend.cancel(identity)

    with pytest.raises(ValueError):
        invoke("not-a-valid-handle")
    assert calls == []
    facts = invoke(handle("pbs-123", "pbs", "remote"))
    assert calls == [{"kind": "psij", "native_id": "pbs-123", "executor_name": "pbs", "url": "remote"}]
    assert len(executor.attached) == 1
    assert executor.attached[0][1] == "pbs-123"
    assert facts["state"] == ("cancelled" if operation == "cancel" else "finished")


@pytest.mark.parametrize("initial", [False, True])
def test_psij_invalid_native_observation_reaches_waiting_client(monkeypatch, initial):
    async def exercise():
        registered = asyncio.Event()

        class Job(NativeJob):
            def set_job_status_callback(self, callback):
                super().set_job_status_callback(callback)
                registered.set()

        native = Job()
        if initial:
            native.update("COMPLETED", "7")
        else:
            native.update("ACTIVE")
        monkeypatch.setattr(operations, "_attach_job", lambda identity: native)
        task = asyncio.create_task(capture_stream(PsijBackend.follow,
            handle(), io.BytesIO(), io.BytesIO(), output=False,
        ))
        try:
            await asyncio.wait_for(registered.wait(), 2)
            callback = native.callback
            if not initial:
                await asyncio.to_thread(callback, native, NativeStatus("COMPLETED", "7"))
            with pytest.raises(TypeError, match="return_code must be an integer"):
                await asyncio.wait_for(task, 2)
            assert native.callback is not callback
            # A late callback must not re-decode or replace the failed observation.
            await asyncio.to_thread(callback, native, NativeStatus("COMPLETED", "8"))
            await asyncio.sleep(0)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())


@pytest.mark.parametrize("initial, code, message, expected, diagnostic", [
    ("NEW", None, None, RunState.UNKNOWN, None),
    ("QUEUED", None, None, RunState.QUEUED, None),
    ("FAILED", 7, "native failure", RunState.FAILED, None),
    ("FAILED", "7", "native failure", RunState.UNKNOWN, "return_code must be an integer"),
    ("FAILED", 7, object(), RunState.UNKNOWN, "message must be a string"),
])
def test_submit_preserves_native_identity_and_initial_status(monkeypatch, tmp_path, initial, code, message, expected, diagnostic):
    from kkrunner.client.backend_execution import confirm_submission

    class Executor(NativeExecutor):
        def submit(self, job):
            super().submit(job)
            job.update(initial, code, message)

    executor = Executor()
    monkeypatch.setattr(operations, "_create_executor", lambda options: (PSIJ, executor))
    identity, status = confirm_submission(PsijBackend.submit(request_at(tmp_path)))
    native, = executor.submitted
    assert decode_psij_handle(identity)["native_id"] == "123"
    assert native.callback is None
    assert native.spec.directory == str(tmp_path)
    assert native.spec.stdout_path == str(tmp_path / "run.out")
    assert not hasattr(native.spec, "environment") and not hasattr(native.spec, "attributes")
    assert (tmp_path / "run.out").read_bytes() == b""
    assert status.state == expected
    assert status.return_code == (code if diagnostic is None else None)
    assert status.failure_phase == (FailurePhase.EXECUTION if expected == RunState.FAILED else None)
    if diagnostic:
        assert diagnostic in status.message
    else:
        assert status.message == message


@pytest.mark.parametrize("stage", ["prepare", "submit"])
def test_psij_submission_certainty_changes_at_native_boundary(monkeypatch, tmp_path, stage):
    error = OSError("scheduler reply lost" if stage == "submit" else "cannot prepare output")
    executor = NativeExecutor(error=error if stage == "submit" else None)
    monkeypatch.setattr(operations, "_create_executor", lambda options: (PSIJ, executor))
    if stage == "prepare":
        def fail(request):
            raise error
        monkeypatch.setattr(operations, "prepare_outputs", fail)
    with pytest.raises(SubmissionNotStarted if stage == "prepare" else OSError, match=str(error)) as caught:
        PsijBackend.submit(request_at(tmp_path))
    assert isinstance(caught.value, SubmissionNotStarted) is (stage == "prepare")
    assert len(executor.submitted) == int(stage == "submit")

